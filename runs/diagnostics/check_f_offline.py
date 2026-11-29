"""Check a rigid-grasp reference-overlap screen on executed B/E actions offline."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from probe_lateral_priority import (
    E_PARAMETERS, GEOMETRY_TOL, digest, load_geometry, read, recorded_run,
    require, rows, save,
)

# Hub-to-seat transform and normalized action gains from the audited task.
SEAT_IN_HUB_WXYZ = [0.67249851, -0.67249851, 0.21850801, 0.21850801]
TRANSLATION_GAIN_M = 0.025
ROTATION_GAIN_RAD = -0.05
OVERLAP = "reference_total_wheel_hub_overlap_mm3"
TASK_SOURCES = (
    "kinova_wheel/envs/wheel_mount_gripper.py",
    "kinova_wheel/robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85.py",
)


def rotation(pose):
    return Rotation.from_quat(np.asarray(pose)[3:7], scalar_first=True)


def predict(pre, action, fractions):
    """Interpolate the requested TCP motion, carrying the current rigid grasp."""
    wheel = np.asarray(pre["wheel_pose_p_qwxyz"], dtype=float)
    tcp = np.asarray(pre["tcp_pose_p_qwxyz"], dtype=float)
    hub = pre["hub_pose_p_qwxyz"]
    world_from_seat = rotation(hub) * Rotation.from_quat(SEAT_IN_HUB_WXYZ, scalar_first=True)
    world_from_root = rotation(pre["robot_pose_p_qwxyz"])
    root_from_seat = world_from_root.inv() * world_from_seat
    delta_xyz_root = 0.1 * np.clip(root_from_seat.apply(0.25 * action[:3]), -1.0, 1.0)
    delta_rot_root = root_from_seat.apply(action[3:6])
    delta_rot_root /= max(1., 0.5 * np.linalg.norm(delta_rot_root))
    delta_rot_root *= ROTATION_GAIN_RAD
    scaled_rot = Rotation.from_euler("XYZ", fractions[:, None] * delta_rot_root)
    world_delta = world_from_root * scaled_rot * world_from_root.inv()
    prediction = np.empty((len(fractions), 7))
    prediction[:, :3] = (tcp[:3] + fractions[:, None] * world_from_root.apply(delta_xyz_root)
                         + world_delta.apply(wheel[:3] - tcp[:3]))
    prediction[:, 3:] = (world_delta * rotation(wheel)).as_quat(scalar_first=True)
    return prediction, world_from_seat


def volume(geometry, model, wheel, hub):
    result = geometry.measure_reference_frame(model, wheel, hub)
    return float(result[OVERLAP]) if result["geometry_valid"] else None


def classify(volumes):
    if any(v is not None and v > GEOMETRY_TOL for v in volumes):
        return "overlap"
    return "unknown" if any(v is None for v in volumes) else "clear"


def known_peak(volumes):
    return max((v for v in volumes if v is not None), default=None)


def load_actions(path, label, frames):
    observer = rows(path / "measurements/evaluation/controls.jsonl")
    require(len(observer) == 100, f"{label}: expected 100 observed actions")
    filtered = rows(path / "filter_actions.jsonl") if label == "E" else None
    if filtered is not None:
        require([r["control"] for r in filtered] == list(range(1, 101)),
                "E: filter action IDs do not match")
    actions = []
    for k, item in enumerate(observer, 1):
        raw = np.asarray(item["action_at_wrapper"], dtype=float)
        require(raw.shape in ((7,), (1, 7)) and np.isfinite(raw).all()
                and np.max(np.abs(raw)) <= 1.000002, f"{label}: invalid action {k}")
        action = raw.reshape(7)
        require(item["control_id"] == k and item["status"] == "complete"
                and item["episode_ids"] == [0] and item["episode_steps"] == [k]
                and item["physics_batch_start"] == (k-1)*10+1 and item["physics_batch_end"] == k*10
                and item["physics_substeps"] == 10 and frames[k]["source_physics_step"] == k*10,
                f"{label}: control/sample alignment failed at {k}")
        expected = frames[k]["action"] if filtered is None else filtered[k-1]["executed_action"]
        require(np.array_equal(action, expected), f"{label}: executed action mismatch at {k}")
        if filtered is not None:
            require(np.array_equal(frames[k]["action"], filtered[k-1]["ppo_proposal"]),
                    f"E: PPO proposal mismatch at {k}")
        actions.append((action, "ppo" if filtered is None else filtered[k-1]["phase"]))
    return actions


def check_actions(label, run, actions, geometry, model):
    _, frames, samples, reset = run
    actual = [volume(geometry, model, pose[:7], pose[7:14])
              for pose in np.vstack((reset, samples[:, :21]))]
    fractions = np.arange(1, 11) / 10
    result = []
    for k, (action, phase) in enumerate(actions, 1):
        start = (k-1)*10
        pre, after = frames[k-1], frames[k]
        wheel = np.asarray(pre["wheel_pose_p_qwxyz"], dtype=float)
        endpoint = np.asarray(after["wheel_pose_p_qwxyz"], dtype=float)
        predicted, seat = predict(pre, action, fractions)
        guessed = [volume(geometry, model, pose, pre["hub_pose_p_qwxyz"]) for pose in predicted]
        measured = actual[start+1:start+11]
        current = classify([actual[start]])
        predicted_path = classify(guessed)
        actual_interval = classify(measured)
        risk = classify([actual[start], *guessed])
        inward_mm = -1000. * seat.inv().apply(endpoint[:3] - wheel[:3])[2]
        result.append(dict(
            case=label, control=k, phase=phase, first_physics_sample=start+1,
            last_physics_sample=start+10, pre_state_overlap_mm3=actual[start],
            actual_peak_overlap_mm3=known_peak(measured),
            predicted_peak_overlap_mm3=known_peak(guessed),
            actual_interval=actual_interval, predicted_path=predicted_path,
            decision={"overlap": "flag", "clear": "pass", "unknown": "unknown"}[risk],
            actual_unknown_substeps=measured.count(None), predicted_unknown_samples=guessed.count(None),
            new_measured_overlap=current == "clear" and actual_interval == "overlap",
            actual_endpoint_overlap_mm3=measured[-1], predicted_endpoint_overlap_mm3=guessed[-1],
            actual_inward_mm=float(inward_mm),
            predicted_endpoint_error_mm=float(1000. * np.linalg.norm(predicted[-1, :3] - endpoint[:3])),
            no_motion_endpoint_error_mm=float(1000. * np.linalg.norm(wheel[:3] - endpoint[:3])),
            predicted_orientation_error_deg=float(np.degrees(
                (rotation(predicted[-1]).inv() * rotation(endpoint)).magnitude())),
            no_motion_orientation_error_deg=float(np.degrees(
                (rotation(wheel).inv() * rotation(endpoint)).magnitude())),
        ))
    return result, actual


def summary(case_rows, volumes, label):
    onsets = [r["control"] for r in case_rows if r["new_measured_overlap"]]
    flagged = [r["control"] for r in case_rows if r["decision"] == "flag"]
    first_sample = next((k for k, v in enumerate(volumes) if v is not None and v > GEOMETRY_TOL), None)
    first_control = None if first_sample is None else (first_sample + 9)//10
    advance = [r for r in case_rows if r["phase"] == "advance"]
    productive = [r for r in advance if r["actual_inward_mm"] > 0.0]
    error_rows = productive if label == "E" else [
        r for r in case_rows if first_control is None or r["control"] <= first_control
    ]
    error_keys = (
        "predicted_endpoint_error_mm", "no_motion_endpoint_error_mm",
        "predicted_orientation_error_deg", "no_motion_orientation_error_deg",
    )
    return dict(
        first_measured_overlap_sample=first_sample, first_measured_overlap_control=first_control,
        measured_above_tolerance_frames=sum(v is not None and v > GEOMETRY_TOL for v in volumes),
        measured_unknown_frames=volumes.count(None),
        first_flag_control=flagged[0] if flagged else None,
        flags_before_first_measured_overlap=[k for k in flagged if first_control is not None and k < first_control],
        first_measured_overlap_control_decision=None if not first_control else case_rows[first_control-1]["decision"],
        new_overlap_controls=onsets,
        new_overlap_controls_flagged=[k for k in onsets if case_rows[k-1]["decision"] == "flag"],
        new_overlap_controls_missed=[k for k in onsets if case_rows[k-1]["decision"] == "pass"],
        new_overlap_controls_unknown=[k for k in onsets if case_rows[k-1]["decision"] == "unknown"],
        clear_interval_controls_flagged=[r["control"] for r in case_rows
                                         if r["actual_interval"] == "clear" and r["decision"] == "flag"],
        flagged_controls=len(flagged),
        unknown_decisions=sum(r["decision"] == "unknown" for r in case_rows),
        advance_controls=len(advance), productive_advance_controls=len(productive),
        productive_advance_passed=sum(r["decision"] == "pass" for r in productive),
        productive_advance_flagged=sum(r["decision"] == "flag" for r in productive),
        productive_advance_unknown=sum(r["decision"] == "unknown" for r in productive),
        endpoint_error_subset="productive E advance" if label == "E" else "B through first overlap",
        endpoint_error_subset_count=len(error_rows),
        median_endpoint_errors={key: float(np.median([r[key] for r in error_rows]))
                                if error_rows else None for key in error_keys},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-dir", "b-run", "e-run", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    project, b_path, e_path, output = (
        p.resolve() for p in (args.project_dir, args.b_run, args.e_run, args.output_dir)
    )
    diagnostics = project / "runs/diagnostics"
    require(diagnostics in output.parents and all(diagnostics in p.parents for p in (b_path, e_path))
            and b_path != e_path and not output.exists()
            and all(p != output and p not in output.parents and output not in p.parents for p in (b_path, e_path)),
            "Use a fresh, separate output folder under project runs/diagnostics")
    b, e = recorded_run(b_path), recorded_run(e_path)
    require(b[0].get("filter_parameters") is None and e[0].get("filter_parameters") == E_PARAMETERS,
            "Expected B without a guard and E with lateral priority")
    for key in ("checkpoint_sha256", "source_run_config_sha256", "effective_env_kwargs",
                "reset_override_options", "shared_worker_source_sha256"):
        require(b[0][key] == e[0][key], f"B/E protocol mismatch: {key}")
    require(b[0]["effective_env_kwargs"]["control_mode"] == "pd_ee_delta_pose"
            and np.allclose(b[3], e[3], rtol=0, atol=2e-6), "Unexpected mode or mismatched reset")

    for path, run in ((b_path, b), (e_path, e)):
        cfg = path / "source_run_config.json"
        require(digest(cfg) == run[0]["source_run_config_sha256"], f"Changed source config: {cfg}")
        hashes = read(cfg)["source"]["file_sha256"]
        for name in TASK_SOURCES:
            require(digest(project / name) == hashes[name], f"Changed task/controller source: {name}")
    geometry = load_geometry(project)
    model = geometry.build_reference_model(project)
    output.mkdir()
    result = dict(
        protocol="Offline check of a candidate geometric screen on one matched nominal B/E pair",
        baseline=str(b_path), recovery=str(e_path), checkpoint_sha256=b[0]["checkpoint_sha256"],
        script_sha256=digest(Path(__file__)), reference_overlap_tolerance_mm3=GEOMETRY_TOL,
        predictor="Full commanded TCP delta with a rigid grasp and fixed hub, sampled at 10 fractions",
        translation_gain_m=TRANSLATION_GAIN_M, rotation_gain_rad=ROTATION_GAIN_RAD,
        decision="Flag current or predicted overlap above tolerance. Unknown if unresolved without a known overlap.",
        cases={},
    )
    all_rows = []
    for label, path, run in (("B", b_path, b), ("E", e_path, e)):
        print(f"CHECKING {label}: 100 controls and 1001 measured geometry states", flush=True)
        actions = load_actions(path, label, run[1])
        diagnostics_rows, volumes = check_actions(label, run, actions, geometry, model)
        info = summary(diagnostics_rows, volumes, label)
        expected = 382 if label == "B" else 0
        require(info["measured_unknown_frames"] == 0 and info["measured_above_tolerance_frames"] == expected,
                f"{label}: observed geometry differs from the saved B/E evidence")
        result["cases"][label] = info
        all_rows.extend(diagnostics_rows)
    with (output / "per_control.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    save(output / "summary.json", result)
    print("F_OFFLINE " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

"""Score unexecuted half PPO commands on saved guarded-release states."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from check_f_offline import SEAT_IN_HUB_WXYZ, TASK_SOURCES, rotation, volume
from run_f_guarded_release import (
    ALIGN_CONTROLS, ALIGN_MM, ORIENTATION_DEG, digest, load_geometry,
    predicted_alignment, read, recorded_run, require, save, screen, verified_actions,
)

GUARDED_SOURCE_SHA = "36b9916a43a1e54e1ee7d025c4285f4bcdab1ceaa2b2ab601a8233a3e06ac09f"
# Offset of the wheel mating frame relative to the hub actor in the audited task.
SEAT_ORIGIN_IN_HUB_M = [0.077, 0.033, 0.125]
MIN_INWARD_MM = 0.5


def seat_pose(pre):
    hub = np.asarray(pre["hub_pose_p_qwxyz"], dtype=float)
    hub_rotation = rotation(hub)
    seat_rotation = hub_rotation * Rotation.from_quat(SEAT_IN_HUB_WXYZ, scalar_first=True)
    origin = hub[:3] + hub_rotation.apply(SEAT_ORIGIN_IN_HUB_M)
    return np.r_[origin, seat_rotation.as_quat(scalar_first=True)]


def evaluate(frames, decisions, geometry, model):
    result = []
    checked = [r for r in decisions if r["ppo_release_check"] is not None]
    near = [r for r in checked if r["near_hub"]]
    require(len(checked) == 56 and all(not r["ppo_release_check"]["passed"] for r in checked)
            and [r["control"] for r in near] == list(range(42, 94)),
            "Guarded-release checks differ from the recorded experiment")

    for row in near:
        k = row["control"]
        pre = frames[k-1]
        full = row["ppo_release_check"]
        require(row["decision"] == "e_recovery" and row["recovery_phase"] == "advance"
                and row["alignment_streak"] >= ALIGN_CONTROLS and pre["is_grasped"]
                and not pre["native_success"] and row["checks"]["full"]["status"] == "clear"
                and full["max_lateral_mm"] > ALIGN_MM
                and full["max_orientation_deg"] <= ORIENTATION_DEG and full["net_inward_mm"] > 0.,
                f"Unexpected release state or full-action result at control {k}")
        pose = seat_pose(pre)
        proposal = np.asarray(row["ppo_proposal"], dtype=float)
        require(proposal.shape == (7,) and bool(np.isfinite(proposal).all()), f"Invalid proposal at {k}")
        reproduced = predicted_alignment(pre, proposal, pose)
        for key in ("max_lateral_mm", "max_orientation_deg", "net_inward_mm"):
            require(np.isclose(reproduced[key], full[key], rtol=0., atol=.003),
                    f"Logged full-action projection does not reproduce at control {k}: {key}")
        half = proposal.copy()
        half[:6] *= .5
        projection = predicted_alignment(pre, half, pose)
        current = volume(geometry, model, pre["wheel_pose_p_qwxyz"], pre["hub_pose_p_qwxyz"])
        geometry_result = screen(pre, half, current, geometry, model)
        pass_gate = projection["passed"] and geometry_result["status"] == "clear"
        result.append({
            "control": k,
            "pre_control_wheel_z_mm": row["wheel_z_mm"],
            "full_max_lateral_mm": full["max_lateral_mm"],
            "full_net_inward_mm": full["net_inward_mm"],
            "half_max_lateral_mm": projection["max_lateral_mm"],
            "half_max_orientation_deg": projection["max_orientation_deg"],
            "half_net_inward_mm": projection["net_inward_mm"],
            "half_geometry": geometry_result["status"],
            "half_predicted_peak_overlap_mm3": geometry_result["predicted_peak_mm3"],
            "half_passes_original_gates": pass_gate,
            "half_passes_with_min_inward": pass_gate and projection["net_inward_mm"] >= MIN_INWARD_MM,
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-dir", "guarded-run", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    project, run, output = (p.resolve() for p in (args.project_dir, args.guarded_run, args.output_dir))
    diagnostics = project / "runs/diagnostics"
    require(diagnostics in run.parents and diagnostics in output.parents
            and not output.exists() and output.parent.is_dir()
            and run not in output.parents and output not in run.parents,
            "Use a fresh sibling analysis directory in runs/diagnostics")
    require(digest(Path(__file__).with_name("run_f_guarded_release.py")) == GUARDED_SOURCE_SHA,
            "Guarded-release helper differs from the evaluated version")
    recording = recorded_run(run)
    config, frames = recording[:2]
    require(config["filter_source_sha256"] == GUARDED_SOURCE_SHA and frames[-1]["native_success"],
            "Expected the successful guarded-release recording")
    source_config = run / "source_run_config.json"
    require(digest(source_config) == config["source_run_config_sha256"], "Changed source config")
    hashes = read(source_config)["source"]["file_sha256"]
    for name in TASK_SOURCES:
        require(digest(project / name) == hashes[name], f"Changed task/controller source: {name}")
    decisions = verified_actions(run, recording)
    geometry = load_geometry(project)
    model = geometry.build_reference_model(project)
    print("CHECKING c42–93: half PPO at 52 recorded pre-action states", flush=True)
    result = evaluate(frames, decisions, geometry, model)
    output.mkdir()
    with (output / "per_control.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    summary = dict(
        source_run=str(run), output=str(output), candidates=len(result),
        full_projection_reproduced=len(result),
        half_cleared_geometry=sum(r["half_geometry"] == "clear" for r in result),
        half_geometry_unknown=sum(r["half_geometry"] == "unknown" for r in result),
        half_passed_controls=[r["control"] for r in result if r["half_passes_original_gates"]],
        screening_min_predicted_inward_mm=MIN_INWARD_MM,
        half_productive_passed_controls=[r["control"] for r in result if r["half_passes_with_min_inward"]],
        interpretation="Predicted counterfactuals. No candidate was executed.",
    )
    save(output / "summary.json", summary)
    print("F_HALF_OFFLINE " + json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

"""Reproduce the archived nominal seed-0 B and F-seating-reserve pair on Omega."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys


CHECKPOINT_SHA = "cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf"
SOURCE_HASHES = {
    "probe_wheel_pose_observation.py": "9936f15e504520a3f034cf927866a3dd939f7089711b811544712e5ede6e155f",
    "run_f_seating_reserve.py": "576c275db929fba234afc37fbb911e638f2b9a70734751a819268a4eeb498d73",
    "run_f_guarded_half.py": "ea0a1d7e0a1edda6922ba09d26108fe9d8caec1045f03dcb30f4a25eea0047b7",
    "run_f_guarded_release.py": "36b9916a43a1e54e1ee7d025c4285f4bcdab1ceaa2b2ab601a8233a3e06ac09f",
    "run_f_early_entry.py": "4c54a90a020fd76d06ce62ac11a8a3318846f542b13df14647e6f1b9976bf356",
    "run_f_handoff_test.py": "90c28973968f0003c924996ece365e63c8d4ecc6f71e5554033e52d59728ec81",
    "check_f_half_action.py": "bd2a9ba6f2dc5af31f030111e3f4460eadb9625b43c1760cfebfed5d483d2be3",
    "check_f_offline.py": "b39ab35d90bdd353654dc2facf21781cbd2a01bfa96b38508471c7e0ffff791e",
    "probe_lateral_priority.py": "5d7659f2a1bd793e0ee56ecdc15ab93fed0d0cdbeaa872af33e93dc5967aef1e",
}
NUMERIC_ATOL = 2e-6
FORCE_ATOL_N = 1e-3
POSE_KEYS = tuple(f"{name}_pose_p_qwxyz" for name in ("wheel", "hub", "leg", "robot", "tcp"))
FRAME_KEYS = (*POSE_KEYS, "joint_positions", "observation", "worst_depth_mm",
              "worst_align_dist_mm", "native_success", "native_truncated", "is_grasped", "penetrating")
LABEL_B, LABEL_F = "B", "F-seating-reserve"


def verify_sources(directory):
    for name, expected in SOURCE_HASHES.items():
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen source SHA-256 mismatch: {path}")


def close_values(left, right, atol=NUMERIC_ATOL):
    import numpy as np

    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    return (left.shape == right.shape and bool(np.isfinite(left).all() and np.isfinite(right).all())
            and bool(np.allclose(left, right, atol=atol, rtol=0)))


def matches_reset(left, right):
    from probe_lateral_priority import read

    a, b = (read(folder / "evaluation_summary.json")["episodes"][0] for folder in (left, right))
    return (
        close_values(a["reset_observation"], b["reset_observation"])
        and all(close_values(a["reset_robot_state"][key], b["reset_robot_state"][key])
                for key in ("qpos", "qvel", *POSE_KEYS[3:]))
        and all(close_values(a["reset_actor_states"][key], b["reset_actor_states"][key])
                for key in (*POSE_KEYS[:3], "wheel_linear_velocity_m_s", "wheel_angular_velocity_rad_s"))
    )


def validate_protocol(config, nominal, reference):
    from probe_lateral_priority import require

    keys = ("checkpoint_sha256", "source_run_config_sha256", "reference_config_sha256",
            "shared_worker_source_sha256", "asset_sha256",
            "actor_input_mode", "effective_env_kwargs", "live_semantics", "reset_override_options",
            "control_horizon", "seeds", "reset_mode", "sim_freq", "control_freq")
    require(config["checkpoint_sha256"] == CHECKPOINT_SHA, "Unexpected PPO checkpoint")
    require(Path(config["reference_evaluation"]).resolve() == reference, "Unexpected nominal reference")
    mismatches = [key for key in keys if config[key] != nominal[key]]
    require(not mismatches, f"Run protocol differs in: {', '.join(mismatches)}")


def load_case(folder, label):
    from check_f_offline import load_actions
    from probe_lateral_priority import digest, recorded_run, require, rows
    from run_f_handoff_test import verified_actions

    run = recorded_run(folder)
    trace = rows(folder / "action_state_trace.jsonl")
    require([row["control_id"] for row in trace] == list(range(1, 101)), f"Invalid trace: {folder}")
    if label == LABEL_B:
        source = "probe_wheel_pose_observation.py"
        require(run[0]["controller"] == "frozen_ppo_wheel-pose", f"Expected unfiltered B: {folder}")
        applied = load_actions(folder, "B", run[1])
        inputs = rows(folder / "actor_inputs.jsonl")
        require([row["control"] for row in inputs] == list(range(1, 101)), f"Invalid actor inputs: {folder}")
        actions = [dict(actor_input=row["actor_input"], executed_action=action, decision="ppo_full")
                   for row, (action, _) in zip(inputs, applied)]
    else:
        source = "run_f_seating_reserve.py"
        require(run[0]["filter_source_sha256"] == SOURCE_HASHES[source]
                and run[0]["half_release_seating_depth_mm"] == 35.0, f"Expected frozen seating reserve: {folder}")
        actions = verified_actions(folder, run)
    require(digest(folder / "sources" / source) == SOURCE_HASHES[source], f"Source snapshot differs: {folder}")
    require(all(t["action"] == frame["action"] for t, frame in zip(trace, run[1][1:])),
            f"Actor proposal differs between trace and rollout: {folder}")
    return run, trace, actions


def compare_case(original, new, original_dir, new_dir, label):
    old_run, old_trace, old_actions = original
    new_run, new_trace, new_actions = new
    flags = ("decision",) if label == LABEL_B else (
        "decision", "recovery_phase", "recovery_entered", "entry_reason",
        "released_to_ppo", "near_hub", "seating_reserved",
    )
    return {
        "reset_matches_original": matches_reset(original_dir, new_dir)
        and close_values(old_run[3], new_run[3]),
        "control_states_match_original": all(
            close_values([row[key] for row in old_run[1]], [row[key] for row in new_run[1]])
            for key in FRAME_KEYS),
        "actor_and_action_trace_match_original": all(
            close_values([row[key] for row in old], [row[key] for row in latest])
            for old, latest, keys in ((old_trace, new_trace, ("raw_action", "action", "native_reward")),
                                      (old_actions, new_actions, ("actor_input", "executed_action")))
            for key in keys),
        "filter_decisions_match_original": all(a[key] == b[key]
                                               for a, b in zip(old_actions, new_actions) for key in flags),
        "physics_poses_match_original": close_values(old_run[2][:, :21], new_run[2][:, :21]),
        "physics_forces_match_original": close_values(old_run[2][:, 21:], new_run[2][:, 21:], FORCE_ATOL_N),
    }


def evaluate_pair(args):
    import numpy as np
    from probe_lateral_priority import GEOMETRY_TOL, describe, load_geometry, read, require, save

    project, reference, output = args.project_dir, args.reference_evaluation, args.output_dir
    saved = {LABEL_B: args.b_reference, LABEL_F: args.f_reference}
    original = {label: load_case(folder, label) for label, folder in saved.items()}
    nominal = original[LABEL_B][0][0]
    for label in saved:
        validate_protocol(original[label][0][0], nominal, reference)
    require(matches_reset(saved[LABEL_B], saved[LABEL_F]), "Archived B and F initial states differ")
    require(nominal["reset_override_options"] == read(reference / "run_config.json")["reset_override_options"],
            "Archived reset options differ from the nominal layout")
    geometry = load_geometry(project)
    model = geometry.build_reference_model(project)

    output.mkdir(exist_ok=False)
    save(output / "pair_protocol.json", dict(
        seed=args.seed, reset=args.reset, reset_options=nominal["reset_override_options"],
        checkpoint_sha256=CHECKPOINT_SHA, actor_input_mode="wheel-pose",
        controls=100, physics_hz=200, control_hz=20, references={k: str(v) for k, v in saved.items()},
        code_sha256=SOURCE_HASHES, runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reference_geometry_sha256=hashlib.sha256(Path(geometry.__file__).read_bytes()).hexdigest(),
    ))
    common = ["--project-dir", str(project), "--reference-evaluation", str(reference)]
    python = [sys.executable, "-u", "-B"]
    print("PAIR_PROGRESS running B (100 controls)", flush=True)
    subprocess.run([*python, str(Path(__file__).with_name("probe_wheel_pose_observation.py")),
                    *common, "--output-dir", str(output / LABEL_B), "--mode", "wheel-pose"], check=True)
    fresh_b = load_case(output / LABEL_B, LABEL_B)
    validate_protocol(fresh_b[0][0], nominal, reference)
    require(matches_reset(saved[LABEL_B], output / LABEL_B), "Fresh B reset differs from its archive")
    print("PAIR_PROGRESS running F-seating-reserve (100 controls)", flush=True)
    subprocess.run([*python, str(Path(__file__)), *common, "--output-dir", str(output),
                    "--reset", args.reset, "--seed", str(args.seed),
                    "--b-reference", str(saved[LABEL_B]), "--f-reference", str(saved[LABEL_F]),
                    "--worker-f"], check=True)
    fresh = {LABEL_B: fresh_b, LABEL_F: load_case(output / LABEL_F, LABEL_F)}
    validate_protocol(fresh[LABEL_F][0][0], nominal, reference)
    match = matches_reset(output / LABEL_B, output / LABEL_F) and close_values(
        fresh[LABEL_B][0][3], fresh[LABEL_F][0][3])
    # These controls were unfiltered in both archived runs.
    prefix = 23
    matched_prefix = close_values(fresh[LABEL_B][0][2][:prefix * 10, :21],
                                  fresh[LABEL_F][0][2][:prefix * 10, :21])
    matched_prefix = matched_prefix and close_values(fresh[LABEL_B][0][2][:prefix * 10, 21:],
                                                     fresh[LABEL_F][0][2][:prefix * 10, 21:], FORCE_ATOL_N)
    matched_prefix = matched_prefix and all(
        close_values([row[key] for row in fresh[LABEL_B][2][:prefix]],
                     [row[key] for row in fresh[LABEL_F][2][:prefix]])
        for key in ("actor_input", "executed_action")
    )

    axis = np.asarray(read(output / LABEL_F / "guard_geometry.json")["seated_axis_world"])
    axis_original = read(saved[LABEL_F] / "guard_geometry.json")["seated_axis_world"]
    require(axis.shape == (3,) and abs(np.linalg.norm(axis) - 1.) < 1e-5
            and close_values(axis, axis_original), "Seat axis differs from the archive")
    parity, metrics = {}, {}
    categories = ("native_success_at_end", "first_native_success_control", "late_stall_flag",
                  "first_nonzero_hub_force_sample", "reference_overlap_above_tol_frames",
                  "valid_geometry_frames", "unknown_geometry_frames")
    with (output / "reference_geometry.jsonl").open("x") as log:
        for label in saved:
            before, after = original[label], fresh[label]
            parity[label] = compare_case(before, after, saved[label], output / label, label)
            print(f"PAIR_PROGRESS geometry: {label}, archive and fresh (1001 frames each)", flush=True)
            old_metrics = describe(f"{label}_archive", before[0], geometry, model, axis, log)
            new_metrics = describe(label, after[0], geometry, model, axis, log)
            parity[label]["task_and_geometry_counts_match_original"] = all(
                old_metrics[key] == new_metrics[key] for key in categories)
            parity[label]["peak_reference_overlap_matches_original"] = close_values(
                old_metrics["peak_reference_overlap_mm3"], new_metrics["peak_reference_overlap_mm3"],
                GEOMETRY_TOL)
            metrics[label] = {**new_metrics, "controls": 100, "physics_samples": 1000,
                              "decisions": dict(Counter(row["decision"] for row in after[2]))}
    b, f = metrics[LABEL_B], metrics[LABEL_F]
    decisions = fresh[LABEL_F][2]
    f["first_intervention_control"] = next((row["control"] for row in decisions
                                          if row["ppo_proposal"] != row["executed_action"]), None)
    f["guarded_half_controls"] = [row["control"] for row in decisions if row["decision"] == "ppo_guarded_half"]
    outcomes_match = (
        not b["native_success_at_end"] and b["reference_overlap_above_tol_frames"] == 382
        and np.isclose(b["peak_hub_net_force_N"], 19918.66, atol=0.01, rtol=0)
        and f["native_success_at_end"] and f["first_native_success_control"] == 98
        and f["reference_overlap_above_tol_frames"] == 0
        and f["peak_hub_net_force_N"] == f["peak_leg_net_force_N"] == 0.0
        and not f["late_stall_flag"] and f["first_intervention_control"] == 24
        and f["guarded_half_controls"] == [50, 56, 62, 67, 71, 75]
        and all(case["valid_geometry_frames"] == 1001 for case in metrics.values())
    )
    passed = bool(match and matched_prefix and outcomes_match
                  and all(all(checks.values()) for checks in parity.values()))
    result = dict(status="complete", reproduction_passed=passed, pair_initial_state_matches=match,
                  pre_intervention_prefix_controls=prefix, pair_prefix_matches=matched_prefix,
                  expected_nominal_outcomes_match=bool(outcomes_match), archive_parity=parity,
                  numeric_atol=NUMERIC_ATOL, force_component_atol_N=FORCE_ATOL_N,
                  reference_overlap_tolerance_mm3=GEOMETRY_TOL, cases=metrics, output=str(output))
    save(output / "pair_summary.json", result)
    print("NOMINAL_FILTER_PAIR " + json.dumps(result, allow_nan=False), flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-dir", "reference-evaluation", "b-reference", "f-reference", "output-dir"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--reset", choices=("nominal",), required=True)
    parser.add_argument("--seed", type=int, choices=(0,), required=True)
    parser.add_argument("--worker-f", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    diagnostics = args.project_dir / "runs/diagnostics"
    if (any(diagnostics not in p.parents for p in (args.b_reference, args.f_reference, args.output_dir))
            or any(p in args.output_dir.parents or args.output_dir in p.parents or args.output_dir == p
                   for p in (args.b_reference, args.f_reference, args.reference_evaluation))
            or args.reference_evaluation.parent != args.project_dir / "runs"):
        parser.error("Use project reference directories and a separate output under runs/diagnostics")
    if args.worker_f:
        if not (args.output_dir / "pair_protocol.json").is_file():
            parser.error("F worker requires a prepared pair")
    elif args.output_dir.exists() or not args.output_dir.parent.is_dir():
        parser.error("Provide a fresh output directory with an existing parent")
    verify_sources(Path(__file__).resolve().parent)
    if not args.worker_f:
        return evaluate_pair(args)

    from probe_lateral_priority import load_geometry, recorded_run
    from run_f_seating_reserve import run_filter

    geometry = load_geometry(args.project_dir)
    model = geometry.build_reference_model(args.project_dir)
    _, frames, _, _ = recorded_run(args.output_dir / LABEL_B)
    run_filter(args.project_dir, args.reference_evaluation, args.output_dir / LABEL_F, frames[0], geometry, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

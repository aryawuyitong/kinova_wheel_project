#!/usr/bin/env python3
"""Two exposed-case development rollouts for one classical-first advance repair."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from repair_common import (SOURCE_SHA, SOURCE_INDEX, OUTPUT_INDEX, digest, read,
    require, verify_source, verify_snapshot, write_json, write_csv, jsonl,
    load_raw, load_frames, freeze_output)
from classical_first_advance import build_controller_class

VERSION = "classical_first_advance_development_v1"
CLOSEOUT_SHA = "00eb7fb6a5cf898c694ef3aeb3371e014bcc53e5ca42aaa659b5c1193bac27a4"
CLOSEOUT_INDEX = "offline_exception_closeout_files.sha256"
CASE = "fresh_combined_1"
METHODS = ("CFM_learned_filter", "PPO_learned_filter")
PREFIX = 43


def verify_package(package):
    manifest = read(package / "package_manifest.json")
    for name, expected in manifest["files_sha256"].items():
        require(Path(name).name == name and digest(package / name) == expected
                and (package / name).read_bytes().isascii(), "Changed repair tool: " + name)
    return manifest


def stage(command, log):
    with Path(log).open("x", buffering=1) as stream:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, start_new_session=True)
        try:
            for line in process.stdout:
                stream.write(line)
                print(line, end="", flush=True)
            code = process.wait()
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()
    require(code == 0, "Repair rollout failed; inspect " + str(log))


def copy_inputs(source, output, verified):
    mapping, hashes = {}, {}
    for origin, target in (("sources", "frozen_runner"),
                           ("source_development", "source_development"),
                           ("frozen_method", "source_frozen_method"),
                           *[(f"cases/{CASE}/rollouts/{method}", f"source_reference/{method}")
                             for method in METHODS]):
        shutil.copytree(source / origin, output / target)
        for path in (output / target).rglob("*"):
            if not path.is_file():
                continue
            original = (Path(origin) / path.relative_to(output / target)).as_posix()
            require(original in verified["files_sha256"]
                    and digest(path) == verified["files_sha256"][original], "Staged source differs")
            mapping[original] = path.relative_to(output).as_posix()
            hashes[original] = verified["files_sha256"][original]
    for origin, target in (("action_target_final_comparison.json", "source_final_comparison.json"),
                           ("protocol.json", "source_final_protocol.json")):
        shutil.copy2(source / origin, output / target)
        mapping[origin] = target
        hashes[origin] = verified["files_sha256"][origin]
    shutil.copy2(source / SOURCE_INDEX, output / "source_final_files.sha256")
    write_json(output / "source_selection.json", {
        "source_final_snapshot_sha256": SOURCE_SHA, "files_sha256": hashes,
        "copied_relative_paths": mapping, "source_original_directory": str(source)})


def verify_staged_inputs(output):
    selection = read(output / "source_selection.json")
    for original, expected in selection["files_sha256"].items():
        path = output / selection["copied_relative_paths"][original]
        require(path.is_file() and not path.is_symlink() and digest(path) == expected,
                "Staged frozen input changed: " + original)


def prefix_check(old, new):
    before, after = load_frames(old), load_frames(new)
    original, actions = jsonl(old / "filter_actions.jsonl"), jsonl(new / "filter_actions.jsonl")
    _, oldraw = load_raw(old)
    _, newraw = load_raw(new)
    errors = []
    def same(a, b, label, atol=2e-6):
        x, y = np.asarray(a), np.asarray(b)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.allclose(x, y, atol=atol, rtol=0):
            errors.append(label)
    fields = ("observation", "joint_positions", "robot_pose_p_qwxyz", "tcp_pose_p_qwxyz",
              "wheel_pose_p_qwxyz", "hub_pose_p_qwxyz", "leg_pose_p_qwxyz",
              "worst_depth_mm", "worst_align_dist_mm")
    for k in range(PREFIX + 1):
        for key in fields:
            same(before[k][key], after[k][key], f"control{k}.{key}")
        for key in ("native_success", "is_grasped"):
            if before[k][key] is not after[k][key]:
                errors.append(f"control{k}.{key}")
    for k in range(PREFIX):
        for key in ("decision", "phase"):
            if original[k][key] != actions[k][key]:
                errors.append(f"action{k+1}.{key}")
        for key in ("ppo_proposal", "executed_action", "runtime_features_90", "learned_residual_arm"):
            same(original[k][key], actions[k][key], f"action{k+1}.{key}")
    same(oldraw[:PREFIX*10, :21], newraw[:PREFIX*10, :21], "prefix object poses")
    same(oldraw[:PREFIX*10, 21:], newraw[:PREFIX*10, 21:], "prefix force components", .001)
    decision_differences = [k+1 for k, (a, b) in enumerate(zip(original, actions)) if a["decision"] != b["decision"]]
    action_differences = [k+1 for k, (a, b) in enumerate(zip(original, actions))
                          if np.max(np.abs(np.asarray(a["executed_action"])-b["executed_action"])) > 2e-6]
    differences = sorted(set(decision_differences + action_differences))
    return dict(checked_controls=PREFIX, checked_control_states=PREFIX+1,
                checked_physics_samples=PREFIX*10, matched=not errors, mismatches=errors,
                first_decision_or_action_difference=differences[0] if differences else None,
                first_decision_difference=decision_differences[0] if decision_differences else None,
                first_action_difference=action_differences[0] if action_differences else None,
                component_atol=2e-6, force_component_atol_N=.001)


def repair_counts(actions):
    annotated = [a for a in actions if isinstance(a.get("repair_arbitration"), dict)]
    records = [a["repair_arbitration"] for a in annotated]
    return dict(decision_counts=dict(Counter(a["decision"] for a in actions)),
        phase_counts=dict(Counter(a["phase"] for a in actions)),
        executed_learned_controls=[a["control"] for a in actions if a["decision"] == "learned_candidate"],
        executed_learned_approach_alignment_controls=[a["control"] for a in actions
            if a["decision"] == "learned_candidate" and a["phase"] in ("ppo", "align")],
        priority_override_controls=[a["control"] for a in actions if a["decision"] == "classical_advance_priority"],
        repair_annotated_controls=len(annotated),
        scope="Counts refer to actually executed choices, not neural evaluation counts")


def describe_new_run(project, output, method):
    from run_final_job import load_saved
    from run_runtime_baseline import GeometryLog
    from probe_lateral_priority import load_geometry
    from horizon_metrics import describe_horizon
    from run_horizon_job import grip
    from verify_action_target_final import metric_acceptance
    geometry = load_geometry(project)
    model = geometry.build_reference_model(project)
    run = output / "cases" / CASE / "rollouts" / method
    recording, actions = load_saved(run)
    config, frames, raw, _ = recording
    fixture = config["runtime_fixture_world_p_qwxyz"]
    axis = Rotation.from_quat(fixture[3:], scalar_first=True).apply([0., 0., 1.])
    log = GeometryLog(run / "reference_geometry.jsonl", CASE + "/" + method)
    try:
        metric = describe_horizon(method, recording, geometry, model, axis, log)
    finally:
        log.close()
    require(log.count == 1101, "Incomplete new geometry measurements")
    metric.update(read(run / "runtime_bridge_summary.json"))
    metric.update(grip(frames))
    metric.update(control_horizon=110, physics_sample_period_s=.005, force_damage_limit_N=None,
                  force_metrics_are_evaluation_only=True,
                  task_failure_at_budget=not metric["native_success_at_end"],
                  changed_arm_controls=int(sum(np.max(np.abs(np.asarray(a["executed_action"][:6])-a["ppo_proposal"][:6])) > 2e-6 for a in actions)))
    accepted, zero, strict, sampled = metric_acceptance(metric)
    metric.update(task_acceptance_passed=accepted, zero_measured_contact_force=zero,
                  insertion_with_retained_grip_and_zero_measured_contact=strict,
                  native_success_without_sampled_overlap=sampled,
                  unchanged_proposer_controls=110-metric["changed_arm_controls"])
    terminal = [a for a in actions if isinstance(a.get("terminal_hold_state"), dict)
                and a["terminal_hold_state"]["active"]]
    metric.update(phase_counts=dict(Counter(a["phase"] for a in actions)),
                  retreat_controls=sum(a["phase"] == "retreat" for a in actions),
                  terminal_entry_control=terminal[0]["control"] if terminal else None,
                  terminal_hold_controls=len(terminal))
    return metric, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--final-job", type=lambda p: Path(p).resolve())
    parser.add_argument("--closeout-job", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    project = args.project_dir
    diag = project / "runs/diagnostics"
    source = args.final_job or diag / "action-target-final.e4uee511"
    closeout = args.closeout_job or diag / "offline-exception-closeout.j0xk6pn0"
    require(source.is_relative_to(diag) and closeout.is_relative_to(diag), "Use the verified project sources")
    package = Path(__file__).resolve().parent
    manifest = verify_package(package)
    print("ADVANCE_REPAIR_SOURCE_VERIFICATION_STARTED", flush=True)
    verified = verify_source(source)
    frozen_record = read(source / "frozen_method/method_freeze.json")
    require(digest(project / "runs/gripper-ppo-order2-baseline-1048576-20261102T173918.353732Z/final_ckpt.pt")
            == frozen_record["PPO_checkpoint_sha256"], "External PPO checkpoint changed")
    verify_snapshot(closeout, CLOSEOUT_INDEX, CLOSEOUT_SHA, 133)
    close_summary = read(closeout / "closeout_summary.json")
    require(close_summary["ppo_geometry"]["classification"] == "independently_clear",
            "PPO saved-pose closeout is not independently clear")
    for item in close_summary["cfm_contact"]["recorded_physics"]["source_snippets"]:
        require(digest(project / item["relative_project_path"]) == item["sha256"],
                "Environment source changed since the contact diagnosis")
    output = Path(tempfile.mkdtemp(prefix="classical-first-advance.", dir=diag))
    status = dict(status="preparing", planned_rollouts=2, completed_rollouts=0,
                  evaluation_role="development_repair", held_out_test=False,
                  created_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "job_status.json", status)
    (output / "logs").mkdir()
    print("CLASSICAL_FIRST_ADVANCE_DIRECTORY: " + str(output), flush=True)
    try:
        (output / "sources").mkdir()
        for name in [*manifest["files_sha256"], "package_manifest.json"]:
            shutil.copy2(package / name, output / "sources" / name)
        copy_inputs(source, output, verified)
        shutil.copy2(closeout / CLOSEOUT_INDEX, output / "source_closeout_files.sha256")
        shutil.copy2(closeout / "closeout_summary.json", output / "source_closeout_summary.json")
        root_case = output / "cases" / CASE
        (root_case / "rollouts/PPO_only").mkdir(parents=True)
        for relative in ("case_fixture.json", "rollouts/PPO_only/reset_snapshot.json"):
            shutil.copy2(source / "cases" / CASE / relative, root_case / relative)
        protocol = read(source / "protocol.json")
        fields = ("controller_config", "calibration_sha256", "training_mean_calibration_sha256",
                  "terminal_hold_spec", "progress_guard_spec", "feature_contract_sha256",
                  "ppo_checkpoint_sha256", "action_target_checkpoint_sha256",
                  "action_target_dataset_sha256", "action_target_adapter_spec")
        declaration = {name: protocol[name] for name in fields}
        spec = read(package / "repair_spec.json")
        freeze = output / "repair_freeze"
        freeze.mkdir()
        for name in ("classical_first_advance.py", "repair_spec.json", "run_advance_repair_case.py"):
            shutil.copy2(package / name, freeze / name)
        write_json(freeze / "frozen_declarations.json", declaration)
        contract = read(source / "frozen_method/runtime_contract.json")
        contract.update(evaluation_role="development_repair", held_out_test=False,
            method_version=VERSION, repair_spec=spec,
            candidate_priority="Original order outside advance; in nonterminal advance prefer the existing known-clear classical feedback candidate, otherwise retain the original selected decision",
            learning_role="Actual learned execution is retained in approach/alignment; neural evaluations alone are not execution",
            full_uncertainty_coverage_established=False)
        write_json(freeze / "runtime_contract.json", contract)
        freeze_sha = freeze_output(freeze, "repair_freeze_files.sha256")
        declaration.update(final_evaluation_version=VERSION, final_method_version=VERSION,
            conditions={CASE: protocol["conditions"][CASE]}, fixtures={CASE: read(root_case / "case_fixture.json")["fixture_world_p_qwxyz"]},
            freeze_snapshot_sha256=freeze_sha, control_horizon=110, evaluation_role="development_repair",
            held_out_test=False, source_final_snapshot_sha256=SOURCE_SHA,
            source_closeout_snapshot_sha256=CLOSEOUT_SHA, repair_spec=spec,
            planned_rollouts=2, current_condition_is_exposed_R2_test_case=True,
            models_changed=False, physics_changed=False, new_training_runs=0)
        write_json(output / "protocol.json", declaration)
        sys.path.insert(0, str(output / "frozen_runner"))
        from run_runtime_baseline import load_project
        load_project(project)
        from run_validation_job import gpu_preflight
        write_json(output / "gpu_preflight.json", gpu_preflight())
        result = {}
        status["status"] = "running"
        write_json(output / "job_status.json", status)
        original_metrics = read(source / "action_target_final_comparison.json")["cases"][CASE]["methods"]
        for method in METHODS:
            stage([sys.executable, "-u", "-B", str(output / "sources/run_advance_repair_case.py"),
                   "--project-dir", str(project), "--job-dir", str(output), "--method", method],
                  output / "logs" / (method + ".txt"))
            metric, actions = describe_new_run(project, output, method)
            run = output / "cases" / CASE / "rollouts" / method
            prefix = prefix_check(output / "source_reference" / method, run)
            result[method] = dict(reference=original_metrics[method], repair=metric,
                                 prefix=prefix, repair_counts=repair_counts(actions))
            write_json(output / (method + "_comparison.json"), result[method])
            status["completed_rollouts"] += 1
            write_json(output / "job_status.json", status)
        from heldout_session import compare_resets
        paired = compare_resets(*[read(output / "cases" / CASE / "rollouts" / method / "reset_snapshot.json")
                                  for method in METHODS])
        verify_source(source)
        verify_snapshot(closeout, CLOSEOUT_INDEX, CLOSEOUT_SHA, 133)
        verify_staged_inputs(output)
        verify_package(package)
        prefixes_ok = all(item["prefix"]["matched"] for item in result.values())
        strict = prefixes_ok and paired["passed"] and all(item["repair"]["insertion_with_retained_grip_and_zero_measured_contact"] for item in result.values())
        summary = dict(status="complete", evaluation_role="development_repair", held_out_test=False,
            source_final_snapshot_sha256=SOURCE_SHA, source_closeout_snapshot_sha256=CLOSEOUT_SHA,
            method_version=VERSION, repair_spec=spec, case=CASE, control_horizon=110,
            methods=result, completed_rollouts=2, planned_rollouts=2,
            all_prefixes_matched=prefixes_ok, strict_development_target_passed=bool(strict),
            matched_reset=bool(paired["passed"]), reset_comparison=paired,
            source_unchanged=True, models_changed=False, physics_changed=False, new_training_runs=0,
            independent_test_claim=False, new_held_out_test_rollouts=0, video_generated=False,
            scope="One advance-only selection-priority repair on one exposed R2 start, with PPO regression; no independent generalization claim")
        write_json(output / "advance_repair_comparison.json", summary)
        fields = ("native_success_at_end", "first_native_success_control", "worst_depth_at_end_mm",
                  "worst_lateral_at_end_mm", "reference_overlap_above_tol_frames", "unknown_geometry_frames",
                  "peak_reference_overlap_mm3", "peak_hub_net_force_N", "hub_force_magnitude_integral_Ns", "late_stall_flag")
        write_csv(output / "paired_metrics.csv", [dict(method=method, condition=kind,
            **{key: item[kind][key] for key in fields}) for method, item in result.items() for kind in ("reference", "repair")])
        from export_advance_repair_plots import export_plots
        export_plots(output, output / "report_assets")
        status.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(output / "job_status.json", status)
        index_sha = freeze_output(output)
        (diag / "LATEST_CLASSICAL_FIRST_ADVANCE_JOB.txt").write_text(str(output) + "\n", encoding="ascii")
        brief = {method: {"reference": {key: data["reference"][key] for key in fields},
            "repair": {key: data["repair"][key] for key in fields}, "prefix": data["prefix"],
            "repair_counts": data["repair_counts"]} for method, data in result.items()}
        print("CLASSICAL_FIRST_ADVANCE_COMPARISON " + json.dumps(dict(
            status="complete", output=str(output), methods=brief, all_prefixes_matched=prefixes_ok,
            strict_development_target_passed=bool(strict), evaluation_role="development_repair",
            independent_test_claim=False, snapshot_sha256=index_sha), allow_nan=False), flush=True)
    except BaseException as error:
        status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "error",
                      error=f"{type(error).__name__}: {error}")
        write_json(output / "job_status.json", status)
        print("CLASSICAL_FIRST_ADVANCE_INCOMPLETE_PRESERVED: " + str(output), flush=True)
        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Freeze an accepted hybrid filter and execute twelve predeclared final trials."""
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

from final_common import (SOURCE_SHA, SOURCE_INDEX, OUTPUT_INDEX, digest, read, require,
    verify_source, verify_snapshot, write_json, write_csv, jsonl, freeze_output)
from final_plan import validate_plan

VERSION = "classical_first_advance_final_v1"
REPAIR_SHA = "c70ced7dc1489dc426a4c70294de34a3f51eb3b873accab5fecaf88aa55b3b48"
REPAIR_INDEX = "classical_first_advance_files.sha256"
PLAN_SHA = "121adb15602fc4801749ee020def299cb2f46814fca97b1edcf30ed5bae53d8d"
METHODS = ("PPO_only", "PPO_classical_filter", "PPO_learned_filter",
           "CFM_only", "CFM_classical_filter", "CFM_learned_filter")


def verify_package(root):
    manifest = read(root / "package_manifest.json")
    for name, expected in manifest["files_sha256"].items():
        require(Path(name).name == name and digest(root/name) == expected
                and (root/name).read_bytes().isascii(), "Changed final tool: " + name)
    require(digest(root/"final_test_plan.json") == PLAN_SHA, "Predeclared final plan changed")
    return manifest


def stage(command, path):
    with Path(path).open("x", buffering=1) as stream:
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
    require(code == 0, "Final trial failed; preserve log " + str(path))


def copy_repair_inputs(repair, output, verified):
    mapping, hashes = {}, {}
    for origin, target in (("source_development", "source_development"),
            ("frozen_runner", "frozen_runner"), ("source_frozen_method", "source_frozen_method"),
            ("repair_freeze", "accepted_repair_freeze"), ("sources", "accepted_tool_sources")):
        shutil.copytree(repair/origin, output/target)
        for p in (output/target).rglob("*"):
            if p.is_file():
                relative = (Path(origin)/p.relative_to(output/target)).as_posix()
                expected = verified["files_sha256"][relative]
                require(digest(p) == expected, "Staged accepted input differs")
                hashes[relative], mapping[relative] = expected, p.relative_to(output).as_posix()
    relative = "advance_repair_comparison.json"
    shutil.copy2(repair/relative, output/"accepted_repair_comparison.json")
    hashes[relative], mapping[relative] = verified["files_sha256"][relative], "accepted_repair_comparison.json"
    write_json(output/"source_selection.json", dict(source_final_snapshot_sha256=SOURCE_SHA,
        source_repair_snapshot_sha256=REPAIR_SHA, files_sha256=hashes, copied_relative_paths=mapping))
    shutil.copy2(repair/REPAIR_INDEX, output/"source_accepted_repair_files.sha256")


def copy_historical_resets(source, output, verified):
    mapping, hashes = {}, {}
    for case in read(source/"protocol.json")["conditions"]:
        original = f"cases/{case}/rollouts/PPO_only/reset_snapshot.json"
        copied = f"historical_initial_states/{case}.json"
        path = output/copied
        path.parent.mkdir(exist_ok=True)
        shutil.copy2(source/original, path)
        hashes[original], mapping[original] = verified["files_sha256"][original], copied
    for original, copied in (("final_test_plan.json", "source_R2_test_plan.json"),
                              ("protocol.json", "source_R2_protocol.json")):
        shutil.copy2(source/original, output/copied)
        hashes[original], mapping[original] = verified["files_sha256"][original], copied
    write_json(output/"source_R2_selection.json", dict(source_final_snapshot_sha256=SOURCE_SHA,
        files_sha256=hashes, copied_relative_paths=mapping))
    shutil.copy2(source/SOURCE_INDEX, output/"source_final_files.sha256")


def verify_staged(output, name):
    declaration = read(output/name)
    for original, expected in declaration["files_sha256"].items():
        require(digest(output/declaration["copied_relative_paths"][original]) == expected,
                "Immutable staged source changed: " + original)


def freeze_method(project, source, output, package, protocol):
    frozen = output/"frozen_method"
    frozen.mkdir()
    for sub in ("models", "calibration", "normalization", "sources"):
        shutil.copytree(output/"source_frozen_method"/sub, frozen/sub)
    original = read(source/"frozen_method/method_freeze.json")
    for name, key in (("PPO.pt", "PPO_checkpoint_sha256"), ("CFM.pt", "CFM_checkpoint_sha256"),
                      ("action_target.pt", "action_target_checkpoint_sha256")):
        require(digest(frozen/"models"/name) == original[key], "Frozen model changed")
    require(digest(project/"runs/gripper-ppo-order2-baseline-1048576-20261102T173918.353732Z/final_ckpt.pt")
            == original["PPO_checkpoint_sha256"], "External native PPO checkpoint changed")
    for name in ("run_frozen_final_case.py", "run_frozen_final_job.py", "classical_first_advance.py",
                 "final_plan.py", "final_test_plan.json", "repair_spec.json"):
        shutil.copy2(package/name, frozen/"sources"/name)
    shutil.copy2(package/"final_test_plan.json", frozen/"final_test_plan.json")
    write_json(frozen/"protocol_template.json", protocol)
    contract = read(output/"source_frozen_method/runtime_contract.json")
    contract.update(method_version=VERSION, candidate_priority="Same accepted classical-first advance arbitration in both filtered variants; original order outside advance",
        learning_ablation="Classical correction target absent; learned correction target present; same runtime packet, calibration, final checks and arbitration",
        learned_target_evaluations_per_run=dict(unfiltered=0, classical=0, learned=110),
        new_initial_condition_families=2, full_uncertainty_coverage_established=False,
        minimal_intervention_guarantee=False)
    write_json(frozen/"runtime_contract.json", contract)
    write_json(frozen/"method_freeze.json", dict(method_version=VERSION, source_final_snapshot_sha256=SOURCE_SHA,
        accepted_repair_snapshot_sha256=REPAIR_SHA, plan_sha256=PLAN_SHA, planned_rollouts=12,
        planned_initial_condition_families=2, frozen_before_final_rollouts=True,
        new_outcomes_observed=False, models_changed=False, new_training_runs=0,
        shared_filtered_arbitration=True, created_utc=datetime.now(timezone.utc).isoformat()))
    return freeze_output(frozen, "freeze_files.sha256")


def describe_run(project, output, case, method):
    from run_final_job import load_saved
    from run_runtime_baseline import GeometryLog
    from probe_lateral_priority import load_geometry
    from horizon_metrics import describe_horizon
    from run_horizon_job import grip
    from verify_action_target_final import metric_acceptance
    run = output/"cases"/case/"rollouts"/method
    recording, actions = load_saved(run)
    config, frames, raw, _ = recording
    geometry = load_geometry(project)
    model = geometry.build_reference_model(project)
    fixture = config["runtime_fixture_world_p_qwxyz"]
    axis = Rotation.from_quat(fixture[3:], scalar_first=True).apply([0., 0., 1.])
    log = GeometryLog(run/"reference_geometry.jsonl", case+"/"+method)
    try:
        metric = describe_horizon(method, recording, geometry, model, axis, log)
    finally:
        log.close()
    require(log.count == 1101, "Incomplete final geometry coverage")
    metric.update(read(run/"runtime_bridge_summary.json"))
    metric.update(grip(frames))
    changed = int(sum(np.max(np.abs(np.asarray(a["executed_action"][:6])-a["ppo_proposal"][:6])) > 2e-6 for a in actions))
    metric.update(control_horizon=110, physics_sample_period_s=.005, changed_arm_controls=changed,
        unchanged_proposer_controls=110-changed, force_damage_limit_N=None, force_metrics_are_evaluation_only=True,
        task_failure_at_budget=not metric["native_success_at_end"],
        phase_counts=dict(Counter(a["phase"] for a in actions)),
        retreat_controls=sum(a["phase"] == "retreat" for a in actions),
        executed_learned_controls=[a["control"] for a in actions if a["decision"] == "learned_candidate"],
        executed_classical_priority_controls=[a["control"] for a in actions if a["decision"] == "classical_advance_priority"])
    terminal = [a for a in actions if isinstance(a.get("terminal_hold_state"), dict) and a["terminal_hold_state"]["active"]]
    metric.update(terminal_entry_control=terminal[0]["control"] if terminal else None, terminal_hold_controls=len(terminal))
    accepted, zero, strict, sampled = metric_acceptance(metric)
    metric.update(task_acceptance_passed=accepted, zero_measured_contact_force=zero,
        insertion_with_retained_grip_and_zero_measured_contact=strict,
        native_success_without_sampled_overlap=sampled)
    return metric


def initial_vector(snapshot):
    actors = snapshot["actor_states"]
    return [*actors["wheel_pose_p_qwxyz"], *actors["hub_pose_p_qwxyz"],
            *snapshot["robot_state"]["qpos"], *snapshot["observation"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--repair-job", type=lambda p: Path(p).resolve())
    parser.add_argument("--r2-job", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    project = args.project_dir
    diag = project/"runs/diagnostics"
    repair = args.repair_job or diag/"classical-first-advance.q7xg5niq"
    source = args.r2_job or diag/"action-target-final.e4uee511"
    require(repair.is_relative_to(diag) and source.is_relative_to(diag), "Use the verified project sources")
    package = Path(__file__).resolve().parent
    manifest = verify_package(package)
    plan = read(package/"final_test_plan.json")
    conditions = validate_plan(plan)
    print("FROZEN_FINAL_SOURCE_VERIFICATION_STARTED", flush=True)
    verified = verify_source(source)
    accepted = verify_snapshot(repair, REPAIR_INDEX, REPAIR_SHA, 3184)
    acceptance = read(repair/"advance_repair_comparison.json")
    require(acceptance["strict_development_target_passed"] is True
        and acceptance["all_prefixes_matched"] is True, "Development acceptance failed")
    require(digest(package/"classical_first_advance.py") == accepted["files_sha256"]["sources/classical_first_advance.py"],
        "Accepted controller factory was changed")
    output = Path(tempfile.mkdtemp(prefix="classical-first-final.", dir=diag))
    (output/"logs").mkdir()
    (output/"sources").mkdir()
    status = dict(status="preparing", planned_rollouts=12, completed_rollouts=0,
        evaluation_role="independent_final_test", held_out_test=True,
        created_utc=datetime.now(timezone.utc).isoformat())
    write_json(output/"job_status.json", status)
    print("FROZEN_FINAL_DIRECTORY: "+str(output), flush=True)
    try:
        for name in [*manifest["files_sha256"], "package_manifest.json"]:
            shutil.copy2(package/name, output/"sources"/name)
        copy_repair_inputs(repair, output, accepted)
        copy_historical_resets(source, output, verified)
        shutil.copy2(package/"final_test_plan.json", output/"final_test_plan.json")
        old = read(source/"protocol.json")
        fields = ("controller_config", "calibration_sha256", "training_mean_calibration_sha256",
            "terminal_hold_spec", "progress_guard_spec", "feature_contract_sha256", "ppo_checkpoint_sha256",
            "action_target_checkpoint_sha256", "action_target_dataset_sha256", "action_target_adapter_spec")
        protocol = {key: old[key] for key in fields}
        protocol.update(final_evaluation_version=VERSION, final_method_version=VERSION, methods=list(METHODS),
            conditions=conditions, fixtures={}, control_horizon=110, planned_rollouts=12,
            accepted_repair_snapshot_sha256=REPAIR_SHA, source_repair_snapshot_sha256=REPAIR_SHA,
            source_final_snapshot_sha256=SOURCE_SHA, final_test_plan_sha256=PLAN_SHA,
            evaluation_role="independent_final_test", held_out_test=True, shared_filtered_arbitration=True,
            repair_spec=read(package/"repair_spec.json"), models_changed=False, physics_changed=False,
            native_success_criterion_changed=False, new_training_runs=0, force_damage_limit_N=None)
        freeze_sha = freeze_method(project, source, output, package, protocol)
        protocol["freeze_snapshot_sha256"] = freeze_sha
        write_json(output/"protocol.json", protocol)
        print("FROZEN_FINAL_METHOD_FROZEN "+json.dumps(dict(freeze_snapshot_sha256=freeze_sha,
            initial_condition_families=2,planned_rollouts=12,shared_filtered_arbitration=True,new_training_runs=0)), flush=True)
        sys.path.insert(0, str(output/"frozen_runner"))
        from run_runtime_baseline import load_project
        from run_validation_job import gpu_preflight
        from heldout_session import compare_resets
        from verify_action_target_final import aggregate_metrics, metric_acceptance
        load_project(project)
        write_json(output/"gpu_preflight.json", gpu_preflight())
        outcomes, vectors = {}, []
        previous = [initial_vector(read(p)) for p in sorted((output/"historical_initial_states").glob("*.json"))]
        status["status"] = "running"
        write_json(output/"job_status.json", status)
        for case in conditions:
            (output/"cases"/case/"rollouts").mkdir(parents=True)
            metrics, resets, configs, noise = {}, {}, [], None
            for method in METHODS:
                verify_snapshot(output/"frozen_method", "freeze_files.sha256", freeze_sha)
                stage([sys.executable, "-u", "-B", str(output/"sources/run_frozen_final_case.py"),
                    "--project-dir", str(project), "--job-dir", str(output), "--case", case, "--method", method],
                    output/"logs"/(case+"-"+method+".txt"))
                run = output/"cases"/case/"rollouts"/method
                metrics[method] = describe_run(project, output, case, method)
                resets[method] = read(run/"reset_snapshot.json")
                configs.append(read(run/"run_config.json"))
                if method.startswith("CFM"):
                    schedule = [(d["noise_seed"],d["initial_noise7"]) for d in jsonl(run/"cfm_actor_inputs.jsonl")]
                    require(noise is None or schedule == noise, "Within-case CFM noise schedule changed")
                    noise = schedule
                status["completed_rollouts"] += 1
                write_json(output/"job_status.json", status)
            reference = resets[METHODS[0]]
            pairs = {m: compare_resets(reference, v) for m,v in resets.items()}
            require(all(p["passed"] for p in pairs.values()), "Within-case physical reset differs")
            vector = initial_vector(reference)
            require(all(not np.allclose(vector,v,atol=2e-6,rtol=0) for v in vectors+previous),
                    "A realized new reset duplicates another new or exposed R2 reset")
            vectors.append(vector)
            for config in configs[1:]:
                for key in ("effective_env_kwargs", "live_semantics", "seeds", "sim_freq", "control_freq", "control_horizon", "asset_sha256"):
                    require(config[key] == configs[0][key], "Within-case physical protocol differs: "+key)
            fixture = read(output/"cases"/case/"case_fixture.json")["fixture_world_p_qwxyz"]
            protocol["fixtures"][case] = fixture
            write_json(output/"protocol.json", protocol)
            outcomes[case] = dict(case=case,condition=conditions[case],methods=metrics,matched_reset=True,
                reset_comparisons=pairs,CFM_sampling_noise_matched=True,control_horizon=110)
            write_json(output/"cases"/case/"comparison.json", outcomes[case])
            print("FROZEN_FINAL_CASE_COMPLETE: "+case, flush=True)
        verify_source(source)
        verify_snapshot(repair, REPAIR_INDEX, REPAIR_SHA, 3184)
        verify_staged(output, "source_selection.json")
        verify_staged(output, "source_R2_selection.json")
        verify_snapshot(output/"frozen_method", "freeze_files.sha256", freeze_sha)
        verify_package(package)
        aggregates = aggregate_metrics(outcomes)
        learned_ok = all(metric_acceptance(d["methods"][m])[2] for d in outcomes.values() for m in METHODS if "_learned_" in m)
        summary = dict(status="complete",method_version=VERSION,evaluation_role="independent_final_test",held_out_test=True,
            source_repair_snapshot_sha256=REPAIR_SHA,accepted_repair_snapshot_sha256=REPAIR_SHA,
            source_final_snapshot_sha256=SOURCE_SHA,freeze_snapshot_sha256=freeze_sha,final_test_plan_sha256=PLAN_SHA,
            cases=outcomes,aggregates_by_method=aggregates,completed_rollouts=12,planned_rollouts=12,
            control_horizon=110,initial_condition_families=2,all_paired_resets_passed=True,
            all_initial_conditions_distinct=True,all_runtime_input_checks_passed=True,CFM_common_noise_schedule_matched=True,
            learned_empirical_target_passed=bool(learned_ok),shared_filtered_arbitration=True,
            source_unchanged=True,models_changed=False,physics_changed=False,new_training_runs=0,
            video_generated=False,force_damage_limit_N=None,failures_preserved=True,
            scope="Two fixed genuinely new near-nominal starts, each tested once per method; not population-wide robustness")
        write_json(output/"frozen_final_comparison.json", summary)
        keys = ("native_success_at_end", "first_native_success_control", "worst_depth_at_end_mm", "worst_lateral_at_end_mm",
            "reference_overlap_above_tol_frames", "peak_reference_overlap_mm3", "unknown_geometry_frames",
            "peak_hub_net_force_N", "peak_leg_net_force_N", "hub_force_magnitude_integral_Ns", "late_stall_flag")
        write_csv(output/"paired_metrics.csv", [dict(case=c,method=m,**{k:v["methods"][m][k] for k in keys})
            for c,v in outcomes.items() for m in METHODS])
        from export_frozen_final_plots import export_plots
        export_plots(output, output/"report_assets")
        status.update(status="complete",finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(output/"job_status.json",status)
        index_sha = freeze_output(output)
        (diag/"LATEST_CLASSICAL_FIRST_FINAL_JOB.txt").write_text(str(output)+"\n",encoding="ascii")
        print("FROZEN_FINAL_COMPARISON "+json.dumps(dict(status="complete",output=str(output),
            aggregates_by_method=aggregates,learned_empirical_target_passed=bool(learned_ok),
            completed_rollouts=12,initial_condition_families=2,source_unchanged=True,snapshot_sha256=index_sha),allow_nan=False),flush=True)
    except BaseException as error:
        status.update(status="interrupted" if isinstance(error,KeyboardInterrupt) else "error",error=f"{type(error).__name__}: {error}")
        write_json(output/"job_status.json",status)
        print("FROZEN_FINAL_INCOMPLETE_PRESERVED: "+str(output),flush=True)
        raise


if __name__ == "__main__":
    main()

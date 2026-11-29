#!/usr/bin/env python3
"""Run one nominal development pair using native-TCP PPO in both variants.

Run manually on the Linux simulation host. Each variant has its own process.
True object poses and task/contact flags are recorded for evaluation only; they
are not passed into the runtime decision interface. This is not a learned model
or a robustness certificate. Complete task failures are preserved as results.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from numbers import Real
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import perf_counter


REFERENCE_NAME = "gripper-nominal-final-policy-20261103T042305.321633Z-58c0c1ae"
VARIANTS = ("PPO_only_runtime", "Classical_runtime")
WORKER_SHA256 = "481bff5b61d549ddd78bb26259dad4740a6da4c21e019e35c05f5914d15ac1ed"
CHECKPOINT_SHA256 = "cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf"
NUMERIC_ATOL = 2e-6
OVERLAP_TOLERANCE_MM3 = .001


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def vector(value, size, name):
    require(isinstance(value, (list, tuple)) and len(value) == size, f"Expected {size} {name} values")
    result = []
    for number in value:
        require(not isinstance(number, bool) and isinstance(number, Real) and math.isfinite(float(number)),
                f"Nonfinite or nonnumeric {name}")
        result.append(float(number))
    return tuple(result)


def observable_state(frame):
    """Project a measured state to the two allowed observable fields only."""
    return dict(tcp_world_p_qwxyz=vector(frame["tcp_pose_p_qwxyz"], 7, "TCP pose"),
                joint_positions=vector(frame["joint_positions"], 13, "joint positions"))


def observation_packet(state, proposal_arm, previous_arm, observation_type):
    """The controller receives no frame dictionary or evaluation label."""
    return observation_type(tcp_world_p_qwxyz=state["tcp_world_p_qwxyz"],
                            joint_positions=state["joint_positions"],
                            previous_arm=vector(previous_arm, 6, "previous executed arm"),
                            ppo_arm=vector(proposal_arm, 6, "native PPO arm"))


def multiply(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return [w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y,
            w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W]


def normalized(q):
    q = vector(q, 4, "quaternion")
    norm = math.sqrt(sum(x*x for x in q))
    require(abs(norm-1.) <= 1e-3, "Non-unit pose quaternion")
    return [x/norm for x in q]


def compose(a, b):
    a, b = vector(a, 7, "pose"), vector(b, 7, "pose")
    qa, qb = normalized(a[3:]), normalized(b[3:])
    rotated = multiply(multiply(qa, [0., *b[:3]]), [qa[0], -qa[1], -qa[2], -qa[3]])[1:]
    return [a[i]+rotated[i] for i in range(3)] + multiply(qa, qb)


def inverse(value):
    value = vector(value, 7, "pose")
    q = normalized(value[3:])
    qi = [q[0], -q[1], -q[2], -q[3]]
    translation = multiply(multiply(qi, [0., *[-x for x in value[:3]]]), q)[1:]
    return translation + qi


def fixture_from_observables(tcp_world, native_tcp_in_fixture):
    """Fixed fixture calibration assumption, derived without true object pose."""
    return compose(tcp_world, inverse(native_tcp_in_fixture))


def fixture_consistency(fixture, frame):
    prediction = compose(inverse(fixture), frame["tcp_pose_p_qwxyz"])
    observed = vector(frame["observation"], 7, "native TCP observation")
    dp = 1000 * math.sqrt(sum((prediction[i]-observed[i])**2 for i in range(3)))
    q, qo = normalized(prediction[3:]), normalized(observed[3:])
    dq = min(math.sqrt(sum((x-y)**2 for x, y in zip(q, qo))),
             math.sqrt(sum((x+y)**2 for x, y in zip(q, qo))))
    require(dp <= .01 and dq <= 1e-5, "Native TCP observation is inconsistent with the fixed fixture")
    return dict(position_error_mm=dp, quaternion_sign_invariant_l2_error=dq)


def verify_package():
    directory = Path(__file__).resolve().parent
    manifest = read(directory/"package_manifest.json")
    for name, expected in manifest["files_sha256"].items():
        require(Path(name).name == name and digest(directory/name) == expected,
                f"Runtime baseline package changed: {name}")
    return directory, manifest


def load_project(project):
    diagnostics = project/"runs/diagnostics"
    require(diagnostics.is_dir(), "Project diagnostic sources are missing")
    sys.path.insert(1, str(diagnostics))
    import run_nominal_filter_pair as frozen
    frozen.verify_sources(diagnostics)
    require(frozen.CHECKPOINT_SHA == CHECKPOINT_SHA256, "Unexpected frozen actor identity")
    from probe_wheel_pose_observation import load_worker
    path = project/"scripts/diagnostics/insertion_safety/paired_nominal_worker.py"
    require(digest(path) == WORKER_SHA256, "Shared native policy worker changed")
    return frozen, load_worker(path)


def execute_native_controls(session, variant, fixture, controller, observation_type):
    """Own only the runtime bridge; measurements remain in the frozen worker.

    No wheel state, success, grasp flag, contact force, task error or teacher
    action is inspected by the decision callback. Gripper behavior is unchanged.
    """
    require(variant in VARIANTS, "Unknown runtime variant")
    require((controller is not None) == (variant == "Classical_runtime"), "Controller/variant mismatch")
    latest = session.reset()
    consistency = [fixture_consistency(fixture, latest)]
    state = observable_state(latest)
    previous_arm = (0.,) * 6
    original_step = session.env.step
    counts, decision_times, control_times = Counter(), [], []
    actor_inputs, actions = [], []
    with (session.out/"actor_inputs.jsonl").open("x", buffering=1) as actor_log, \
            (session.out/"filter_actions.jsonl").open("x", buffering=1) as action_log:
        def actor_input_hook(_module, inputs):
            (native,) = inputs
            values = session.h.flat(native)
            record = dict(control=session.control+1, environment_observation=values, actor_input=values,
                          input_unchanged=True, input_semantics="native TCP pose in calibrated fixture frame")
            actor_inputs.append(record)
            actor_log.write(json.dumps(record, allow_nan=False)+"\n")
            # Returning None records the actual native input without replacing it.
            return None

        def runtime_step(proposed):
            nonlocal previous_arm
            started = perf_counter()
            proposal = vector(session.h.flat(proposed), 7, "PPO proposal")
            observation = observation_packet(state, proposal[:6], previous_arm, observation_type)
            if controller is None:
                decision = dict(executed_arm=list(observation.ppo_arm), decision="native_ppo_full", phase="ppo",
                                selected_check=None, candidate_checks=[], estimated_state=None)
            else:
                decision = controller.decide(observation)
            require(isinstance(decision, dict), "Controller decision must be a dictionary")
            arm = vector(decision.get("executed_arm"), 6, "executed arm")
            require(all(abs(x) <= 1. for x in arm), "Controller returned an arm command outside [-1,1]")
            executed = proposed.clone()
            executed[:, :6] = session.torch.as_tensor(arm, dtype=proposed.dtype, device=proposed.device)
            elapsed = 1000*(perf_counter()-started)
            packet = dict(tcp_world_p_qwxyz=list(observation.tcp_world_p_qwxyz),
                          joint_positions=list(observation.joint_positions),
                          previous_arm=list(observation.previous_arm), ppo_arm=list(observation.ppo_arm))
            record = dict(control=session.control+1, variant=variant, runtime_observation=packet,
                          native_actor_input=actor_inputs[-1]["actor_input"],
                          ppo_proposal=list(proposal), executed_action=session.h.flat(executed),
                          decision_wall_ms=elapsed, **decision)
            actions.append(record)
            action_log.write(json.dumps(record, allow_nan=False)+"\n")
            counts[str(decision["decision"])] += 1
            decision_times.append(elapsed)
            # This is the command actually passed to the observed environment,
            # not the previous PPO proposal or the offline teacher action.
            previous_arm = tuple(float(x) for x in session.h.flat(executed)[:6])
            return original_step(executed)

        hook = session.network.register_forward_pre_hook(actor_input_hook)
        session.env.step = runtime_step
        try:
            for control in range(1, 101):
                started = perf_counter()
                latest = session.step(control)
                control_times.append(1000*(perf_counter()-started))
                consistency.append(fixture_consistency(fixture, latest))
                state = observable_state(latest)
                if control % 20 == 0:
                    print(f"RUNTIME_BASELINE_PROGRESS variant={variant} control={control}", flush=True)
        finally:
            session.env.step = original_step
            hook.remove()
    require([r["control"] for r in actor_inputs] == list(range(1,101)) and len(actions) == 100,
            "Runtime actor/action logging did not cover all controls")
    import numpy as np
    result = dict(decision_counts=dict(counts), decision_wall_ms_p95=float(np.percentile(decision_times,95)),
                  simulated_control_wall_ms_p95=float(np.percentile(control_times,95)),
                  latency_scope="Decision includes native-proposal CPU transfer/controller/command construction; control includes actor, simulation and measurement. No deployment timing guarantee.",
                  fixture_position_reconstruction_max_mm=max(r["position_error_mm"] for r in consistency),
                  fixture_quaternion_reconstruction_max_l2=max(r["quaternion_sign_invariant_l2_error"] for r in consistency))
    save(session.out/"runtime_bridge_summary.json", result)
    return result


def child(args, protocol):
    _, worker = load_project(args.project_dir)
    # Pin the reviewed local runtime API before the worker modifies sys.path.
    from runtime_filter import RuntimeObservation, build_controller
    directory, manifest = verify_package()
    target = args.output_dir/args.child
    session = None
    try:
        session = worker.Session(args.project_dir, args.reference_evaluation, target, "direct")
        arm = session.base.agent.controller.controllers["arm"].config
        require(math.isclose(float(session.base._action_scale)*float(arm.pos_upper), .025, abs_tol=1e-8)
                and math.isclose(float(session.base._action_scale_rot)*float(arm.rot_lower), -.05, abs_tol=1e-8)
                and bool(arm.normalize_action) and bool(arm.use_delta) and not bool(arm.use_target),
                "Live action scaling/controller convention differs from the runtime model")
        controller = None
        if args.child == "Classical_runtime":
            sys.path.insert(0, str(directory))
            controller = build_controller(args.project_dir, protocol["fixture_world_p_qwxyz"], read(args.calibration_json))
        metadata = dict(controller=args.child, runtime_variant=args.child, actor_input_mode="native_TCP",
            privileged_wheel_pose_used=False, extra_actor_observations=False,
            runtime_decision_input_fields=["tcp_world_p_qwxyz", "joint_positions", "previous_arm", "ppo_arm"],
            runtime_decision_ground_truth_access=False, true_state_is_evaluation_only=True,
            runtime_fixture_world_p_qwxyz=protocol["fixture_world_p_qwxyz"],
            fixture_calibration_assumption="Fixed fixture inferred from archived reset TCP/target-frame observation; noiseless simulator proprioception proxies, not validated hardware sensing.",
            runtime_calibration_sha256=protocol["calibration_sha256"], runtime_package_sha256=protocol["package_manifest_sha256"],
            runtime_runner_sha256=digest(__file__), native_actor_input_hook_changes_input=False,
            trace_action_semantics="Trace/replay action is the native PPO proposal; filter_actions.jsonl and observed controls bind execution.",
            uncertainty_claim="Classical runtime baseline with finite empirical estimated-state scenarios; no robust uncertainty guarantee.",
            runtime_filter_config=None if controller is None else dict(controller.config),
            runtime_screen_parameters=None if controller is None else dict(controller.geometry_screen.parameters),
            runtime_screen_source_provenance=None if controller is None else dict(controller.geometry_screen.source_provenance),
            rollout_scope="One nominal development pair, seed0,100controls,200Hzphysics,20Hzcontrol; no reserved tests")
        session.metadata.update(metadata)
        session.summary.update(metadata)
        for name in (*manifest["files_sha256"], "package_manifest.json"):
            shutil.copy2(directory/name, target/"sources"/name)
        shutil.copy2(args.calibration_json, target/"sources/runtime_calibration.json")
        session._save_metadata()
        execute_native_controls(session, args.child, protocol["fixture_world_p_qwxyz"], controller, RuntimeObservation)
        closed = session.close("complete")
        require(closed["status"] == "complete" and closed["verification"]["passed"] and not closed["errors"],
                "Runtime rollout recording did not close completely")
        print(f"RUNTIME_BASELINE_ROLLOUT_COMPLETE variant={args.child} controls=100", flush=True)
    except BaseException as error:
        if session is not None:
            session.close("error", error)
        raise


def load_recording(folder, variant, protocol):
    import numpy as np
    config, summary = read(folder/"run_config.json"), read(folder/"evaluation_summary.json")
    require(config["runtime_variant"] == variant and config["actor_input_mode"] == "native_TCP"
            and config["privileged_wheel_pose_used"] is False and config["extra_actor_observations"] is False
            and config["checkpoint_sha256"] == CHECKPOINT_SHA256 and config["seeds"] == [0]
            and config["reset_mode"] == "nominal_layout" and config["control_horizon"] == 100
            and config["warmup_controls"] == 0 and config["reward_changes"] is False
            and config["runtime_calibration_sha256"] == protocol["calibration_sha256"],
            f"Runtime protocol differs: {variant}")
    require(summary["status"] == "complete" and summary["verification"]["passed"]
            and not summary["errors"] and summary["controls_completed"] == 100
            and summary["completed_episodes"] == 1 and summary["physics_samples"] == 1000,
            f"Recording is incomplete: {variant}")
    frames = [r for r in rows(folder/"rollout.jsonl") if r.get("event") == "frame"]
    trace, decisions, actors = (rows(folder/name) for name in ("action_state_trace.jsonl", "filter_actions.jsonl", "actor_inputs.jsonl"))
    require([r["step"] for r in frames] == list(range(101))
            and [r["control_id"] for r in trace] == list(range(1,101))
            and [r["control"] for r in decisions] == [r["control"] for r in actors] == list(range(1,101)),
            f"Invalid state/action sequence: {variant}")
    observed = rows(folder/"measurements/evaluation/controls.jsonl")
    require([r["control_id"] for r in observed] == list(range(1,101)), "Invalid observed control sequence")
    previous = [0.] * 6
    for i, (t, decision, actor, control) in enumerate(zip(trace, decisions, actors, observed)):
        before, after = frames[i], frames[i+1]
        require(t["observation_before"] == before["observation"] and t["observation_after"] == after["observation"],
                "Pre-action observation timing differs")
        require(actor["input_unchanged"] is True and actor["actor_input"] == actor["environment_observation"] == t["observation_before"],
                "PPO actor did not receive the native TCP observation")
        require(decision["native_actor_input"] == actor["actor_input"]
                and t["action"] == after["action"] == decision["ppo_proposal"], "PPO proposal binding differs")
        applied = np.asarray(control["action_at_wrapper"], dtype=float).reshape(-1)
        require(np.array_equal(np.asarray(decision["executed_action"]), applied), "Executed command differs from observer")
        packet = decision["runtime_observation"]
        require(set(packet) == {"tcp_world_p_qwxyz", "joint_positions", "previous_arm", "ppo_arm"}
                and packet["tcp_world_p_qwxyz"] == before["tcp_pose_p_qwxyz"]
                and packet["joint_positions"] == before["joint_positions"]
                and packet["previous_arm"] == previous and packet["ppo_arm"] == t["action"][:6],
                "Runtime input field/timing/history contract differs")
        require(np.allclose(decision["executed_arm"], applied[:6], atol=1e-7, rtol=0)
                and applied[6] == decision["ppo_proposal"][6], "Arm or gripper execution convention differs")
        if variant == "PPO_only_runtime":
            require(np.array_equal(applied, np.asarray(decision["ppo_proposal"])), "Unfiltered native PPO was changed")
        previous = applied[:6].tolist()
    folder_measurements = folder/"measurements/evaluation"
    manifest = read(folder_measurements/"manifest.json")
    require(manifest["closed"] and not manifest["errors"]
            and (manifest["num_envs"],manifest["sim_freq"],manifest["control_freq"],manifest["physics_batches"],manifest["control_calls"]) == (1,200,20,1000,100),
            "Invalid physics coverage")
    require(manifest["channels"][21:] == [f"{pair}_force_{axis}_N" for pair in ("hub","leg") for axis in "xyz"],
            "Unexpected force channel order")
    chunks, cursor = [], 1
    for item in manifest["chunks"]:
        name = item["file"]
        path = folder_measurements/name
        require(Path(name).name == name and digest(path) == item["sha256"], "Physics chunk hash/path differs")
        array = np.load(path, allow_pickle=False)
        require(array.shape == (item["batches"],1,27) and np.isfinite(array).all()
                and item["start_physics_batch"] == cursor
                and item["end_physics_batch"] == cursor+len(array)-1, "Physics chunk content/order differs")
        chunks.append(array[:,0,:])
        cursor += len(array)
    require(cursor == 1001, "Expected exactly1000 physics samples")
    raw = np.concatenate(chunks).astype(float)
    resets = rows(folder_measurements/"resets.jsonl")
    require(len(resets) == 1, "Expected one reset")
    reset = np.asarray(resets[0]["poses_p_qwxyz"][0], dtype=float)
    require(reset.shape == (21,) and np.isfinite(reset).all(), "Invalid reset geometry")
    for index, name in enumerate(("wheel","hub","leg")):
        key = name+"_pose_p_qwxyz"
        require(np.allclose(frames[0][key],reset[7*index:7*(index+1)],rtol=0,atol=NUMERIC_ATOL)
                and np.array_equal(np.asarray([r[key] for r in frames[1:]]),raw[9::10,7*index:7*(index+1)]),
                "Evaluation object poses differ from measured physics")
    return (config, frames, raw, reset), decisions


class GeometryLog:
    def __init__(self, path, variant):
        self.stream = path.open("x", buffering=1)
        self.count, self.variant = 0, variant

    def write(self, text):
        self.stream.write(text)
        self.count += 1
        if self.count % 200 == 0 or self.count == 1001:
            print(f"RUNTIME_EVALUATION_GEOMETRY variant={self.variant} states={self.count}/1001", flush=True)

    def close(self):
        self.stream.close()


def compare_pair(output, protocol, frozen, project):
    import numpy as np
    from probe_lateral_priority import describe, load_geometry
    recordings = {v:load_recording(output/v, v, protocol) for v in VARIANTS}
    require(frozen.matches_reset(output/VARIANTS[0], output/VARIANTS[1]), "Measured nominal starts differ between variants")
    left, right = (recordings[v][0] for v in VARIANTS)
    for key in ("checkpoint_sha256","source_run_config_sha256","effective_env_kwargs","live_semantics","asset_sha256",
                "reset_override_options","seeds","sim_freq","control_freq","control_horizon"):
        require(left[0][key] == right[0][key], f"Pair settings differ: {key}")
    changed = [r["control"] for r in recordings[VARIANTS[1]][1]
               if np.max(np.abs(np.asarray(r["executed_action"][:6])-r["ppo_proposal"][:6])) > NUMERIC_ATOL]
    prefix = changed[0]-1 if changed else 100
    prefix_equal = bool(np.allclose(left[2][:prefix*10,:21],right[2][:prefix*10,:21],atol=NUMERIC_ATOL,rtol=0))
    for control in range(prefix+1):
        for key in ("observation","tcp_pose_p_qwxyz","joint_positions"):
            prefix_equal = prefix_equal and bool(np.allclose(left[1][control][key],right[1][control][key],atol=NUMERIC_ATOL,rtol=0))
    require(prefix_equal, "Paired states diverge before the first changed arm action")
    geometry = load_geometry(project)
    model = geometry.build_reference_model(project)
    q = normalized(protocol["fixture_world_p_qwxyz"][3:])
    axis = np.asarray(multiply(multiply(q,[0.,0.,0.,1.]),[q[0],-q[1],-q[2],-q[3]])[1:])
    metrics = {}
    for variant, (run, decisions) in recordings.items():
        log = GeometryLog(output/variant/"reference_geometry.jsonl",variant)
        try:
            measured = describe(variant,run,geometry,model,axis,log)
        finally:
            log.close()
        require(log.count == 1001, "Reference geometry did not cover every sampled evaluation pose")
        if not measured["native_success_at_end"] or measured["reference_overlap_above_tol_frames"]:
            observed_safe_insertion = False
        elif measured["unknown_geometry_frames"]:
            observed_safe_insertion = None
        else:
            observed_safe_insertion = True
        measured.update(native_success_without_sampled_overlap=observed_safe_insertion,
            task_failure_at_budget=not measured["native_success_at_end"],
            changed_arm_controls=int(sum(np.max(np.abs(np.asarray(row["executed_action"][:6])-row["ppo_proposal"][:6]))>NUMERIC_ATOL for row in decisions)))
        measured.update(read(output/variant/"runtime_bridge_summary.json"))
        metrics[variant] = measured
    summary = dict(status="complete", protocol="One nominal development pair with the same frozen native-TCP PPO and fixed runtime input contract",
        output=str(output), checkpoint_sha256=CHECKPOINT_SHA256, matched_reset=True,
        matched_before_first_changed_action=prefix_equal, matched_prefix_controls=prefix,
        first_changed_control=changed[0] if changed else None, controls_per_variant=100,
        physics_samples_per_variant=1000, reference_overlap_tolerance_mm3=OVERLAP_TOLERANCE_MM3,
        force_damage_limit_N=None, uncertainty_guarantee=False,
        train_or_validation_or_test_condition_executed=False, nominal_development_case_only=True,
        cases=metrics, learner_trained=False,
        limitations=["All task failures are retained; late-stall false does not make a timeout successful.",
            "Classical decisions use a train-calibrated estimate plus finite empirical scenarios, not true wheel poses or native task/grasp flags.",
            "Geometry screening is sampled; the train uncertainty box is not a verified robust reachable set.",
            "Recorded contact forces are actor-pair net forces; no damage threshold is declared.",
            "No learned filter, reserved test, hardware sensing or runtime safety guarantee is established."])
    save(output/"runtime_baseline_summary.json",summary)
    fields = ("native_success_at_end","native_success_without_sampled_overlap","first_native_success_control",
              "worst_depth_at_end_mm","worst_lateral_at_end_mm","reference_overlap_above_tol_frames",
              "peak_reference_overlap_mm3","valid_geometry_frames","unknown_geometry_frames","peak_hub_net_force_N",
              "hub_force_magnitude_integral_Ns","late_stall_flag","axial_advance_controls_81_100_mm","changed_arm_controls",
              "decision_wall_ms_p95","simulated_control_wall_ms_p95")
    with (output/"runtime_baseline_metrics.csv").open("x",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("variant",*fields))
        for variant in VARIANTS:
            writer.writerow((variant,*(metrics[variant][key] for key in fields)))
    return summary


def launch(script, args, variant):
    command = [sys.executable,"-u","-B",str(script),"--project-dir",str(args.project_dir),
               "--reference-evaluation",str(args.reference_evaluation),"--output-dir",str(args.output_dir),
               "--calibration-json",str(args.calibration_json),"--child",variant]
    process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
    try:
        with (args.output_dir/"logs"/f"{variant}.log").open("x",buffering=1) as log:
            for line in process.stdout:
                log.write(line)
                print(line,end="",flush=True)
        code = process.wait()
    except BaseException:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=15)
        raise
    require(code == 0, f"{variant} worker exited {code}; preserve the complete job and log")


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir",type=lambda x:Path(x).resolve(),required=True)
    parser.add_argument("--output-dir",type=lambda x:Path(x).resolve(),required=True)
    parser.add_argument("--calibration-json",type=lambda x:Path(x).resolve(),required=True)
    parser.add_argument("--reference-evaluation",type=lambda x:Path(x).resolve())
    parser.add_argument("--child",choices=VARIANTS,help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory, manifest = verify_package()
    frozen, _ = load_project(args.project_dir)
    args.reference_evaluation = args.reference_evaluation or args.project_dir/"runs"/REFERENCE_NAME
    require(args.reference_evaluation.parent == args.project_dir/"runs", "Reference must be a direct project run")
    require(args.project_dir/"runs/diagnostics" in args.output_dir.parents, "Output must be inside project diagnostics")
    if args.child:
        protocol = read(args.output_dir/"runtime_pair_protocol.json")
        require(protocol["runner_sha256"] == digest(__file__)
                and protocol["package_manifest_sha256"] == digest(directory/"package_manifest.json")
                and protocol["calibration_sha256"] == digest(args.calibration_json)
                and protocol["reference_evaluation"] == str(args.reference_evaluation), "Child protocol changed")
        child(args,protocol)
        return 0
    require(not args.output_dir.exists() and args.output_dir.parent.is_dir(), "Choose a fresh output with an existing parent")
    require(args.calibration_json.is_file(), "Train-only grasp calibration JSON is missing")
    original_calibration_path, original_calibration_hash = args.calibration_json, digest(args.calibration_json)
    calibration = read(args.calibration_json)
    require(calibration["calibration"]["validation_used_for_fitting"] is False
            and calibration["empirical_envelope"]["validation_used_for_fitting"] is False
            and calibration["calibration"]["fit_control"] == 0
            and len(calibration["calibration"]["fit_case_ids"]) == 8, "Expected the unchanged eight-train-reset calibration")
    reference_summary = read(args.reference_evaluation/"evaluation_summary.json")
    require(reference_summary["checkpoint_sha256"] == CHECKPOINT_SHA256 and len(reference_summary["episodes"]) == 1,
            "Unexpected immutable nominal reference")
    reset = reference_summary["episodes"][0]
    fixture = fixture_from_observables(reset["reset_robot_state"]["tcp_pose_p_qwxyz"],reset["reset_observation"])
    args.output_dir.mkdir()
    (args.output_dir/"logs").mkdir()
    (args.output_dir/"tools").mkdir()
    for name in (*manifest["files_sha256"],"package_manifest.json"):
        shutil.copy2(directory/name,args.output_dir/"tools"/name)
    shutil.copy2(args.calibration_json,args.output_dir/"runtime_calibration.json")
    args.calibration_json = args.output_dir/"runtime_calibration.json"
    protocol = dict(scope="Nominal development comparison only; no grouped train/validation/reserved tests",
        variants=list(VARIANTS), seed=0, controls_per_variant=100, sim_freq=200,control_freq=20,
        checkpoint_sha256=CHECKPOINT_SHA256, frozen_source_sha256=frozen.SOURCE_HASHES,
        reference_evaluation=str(args.reference_evaluation),
        reference_configuration_sha256=digest(args.reference_evaluation/"run_config.json"),
        fixture_world_p_qwxyz=fixture, fixture_calibration_source="Archived reset TCP world pose and native TCP-in-fixture observation only",
        calibration_sha256=original_calibration_hash, calibration_source=str(original_calibration_path),
        runner_sha256=digest(__file__),package_manifest_sha256=digest(directory/"package_manifest.json"),
        runtime_decision_uses_true_object_pose=False, privileged_task_flags_used_for_control=False,
        empirical_envelope_is_not_a_safety_certificate=True)
    save(args.output_dir/"runtime_pair_protocol.json",protocol)
    save(args.output_dir/"job_status.json",dict(status="running",learner_trained=False))
    (args.project_dir/"runs/diagnostics/LATEST_RUNTIME_BASELINE.txt").write_text(str(args.output_dir)+"\n")
    print("RUNTIME_BASELINE_DIRECTORY: "+str(args.output_dir),flush=True)
    try:
        for variant in VARIANTS:
            launch(args.output_dir/"tools"/Path(__file__).name,args,variant)
        summary = compare_pair(args.output_dir,protocol,frozen,args.project_dir)
        require(digest(original_calibration_path) == original_calibration_hash, "Source grasp calibration changed")
        verify_package()
        save(args.output_dir/"job_status.json",dict(status="complete",learner_trained=False,finished_utc=datetime.now(timezone.utc).isoformat()))
        paths = sorted(path for path in args.output_dir.rglob("*") if path.is_file())
        require(not any(path.is_symlink() for path in args.output_dir.rglob("*")), "Output contains a symlink")
        (args.output_dir/"runtime_baseline_files.sha256").write_text("".join(f"{digest(path)}  {path.relative_to(args.output_dir).as_posix()}\n" for path in paths))
        keys=("status","matched_reset","matched_prefix_controls","first_changed_control","cases","learner_trained")
        print("RUNTIME_BASELINE_COMPARISON "+json.dumps({key:summary[key] for key in keys},allow_nan=False),flush=True)
        print("RUNTIME_BASELINE_FINISHED: "+str(args.output_dir),flush=True)
        return 0
    except BaseException as error:
        save(args.output_dir/"job_status.json",dict(status="interrupted" if isinstance(error,KeyboardInterrupt) else "error",
            error=f"{type(error).__name__}: {error}",learner_trained=False))
        print("RUNTIME_BASELINE_PRESERVED: "+str(args.output_dir),file=sys.stderr,flush=True)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"RUNTIME_BASELINE_FAILED: {type(error).__name__}: {error}",file=sys.stderr,flush=True)
        raise SystemExit(1)

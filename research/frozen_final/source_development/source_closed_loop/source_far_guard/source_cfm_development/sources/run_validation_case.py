#!/usr/bin/env python3
"""One user-run validation rollout or read-only matched-case analysis.

All control methods receive only native TCP observations, joints, previous
executed commands and the frozen PPO proposal. Wheel truth is evaluation only.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np

from run_runtime_baseline import (CHECKPOINT_SHA256, NUMERIC_ATOL, OVERLAP_TOLERANCE_MM3,
    GeometryLog, digest, fixture_consistency, load_project, normalized, observable_state,
    observation_packet, read, require, rows, save, vector)

VARIANTS = ('PPO_only_runtime', 'Classical_runtime', 'Learned_runtime')
CASES = ('val_combined_neg', 'val_combined_pos')
COMPONENT_SHA = 'a7ae5f878be1002bcd20093fe3b5980b4ccfd36c97727f8a0a8536595d9d6ab9'


def causal_features(native_states, joint_states, executed_arms, proposal_arm):
    """Construct the last three PRE-action states; no future command is accepted."""
    count = len(native_states)
    require(count >= 1 and len(joint_states) == count and len(executed_arms) == count-1,
            'Feature states and executed-command history are misaligned')
    result = []
    for lag in range(3):
        state = count-1-lag
        if state < 0:
            result.extend([0.]*28)
            continue
        result.extend(vector(list(native_states[state]),7,'native TCP state'))
        result.extend(vector(list(joint_states[state]),13,'joint state'))
        result.extend(vector(list(executed_arms[state-1]),6,'previous executed arm') if state else [0.]*6)
        result.extend([1.,float(state >= 1)])
    result.extend(vector(list(proposal_arm),6,'native PPO arm'))
    array = np.asarray(result,dtype=np.float32)
    require(array.shape == (90,) and np.isfinite(array).all(),'Invalid runtime 90D features')
    return array


def execute_controls(session, variant, fixture, controller, observation_type, component=None):
    """Sequential native actor bridge with each method's own executed history."""
    require(variant in VARIANTS,'Unknown runtime variant')
    require((controller is None) == (variant == VARIANTS[0]),'Controller/variant mismatch')
    require((component is not None) == (variant == VARIANTS[2]),'Learned component/variant mismatch')
    latest = session.reset()
    state = observable_state(latest)
    consistency = [fixture_consistency(fixture,latest)]
    native_states = [vector(latest['observation'],7,'native TCP state')]
    joint_states = [state['joint_positions']]
    applied_arms, actors, decisions = [], [], []
    counts = Counter();decision_times=[];control_times=[];model_times=[]
    original_step = session.env.step
    with (session.out/'actor_inputs.jsonl').open('x',buffering=1) as actor_log, \
            (session.out/'filter_actions.jsonl').open('x',buffering=1) as action_log:
        def actor_hook(_module,inputs):
            (native,) = inputs
            actual = session.h.flat(native)
            require(actual == list(native_states[-1]),'Actor input differs from current native observation')
            record = dict(control=session.control+1,environment_observation=actual,actor_input=actual,
                          input_unchanged=True,input_semantics='native TCP pose in calibrated fixture frame')
            actors.append(record);actor_log.write(json.dumps(record,allow_nan=False)+'\n')
            return None

        def runtime_step(proposed):
            started = perf_counter()
            proposal = vector(session.h.flat(proposed),7,'PPO proposal')
            previous = applied_arms[-1] if applied_arms else [0.]*6
            observation = observation_packet(state,proposal[:6],previous,observation_type)
            features = causal_features(native_states,joint_states,applied_arms,proposal[:6])
            residual = None;model_ms=None
            if component is not None:
                model_started = perf_counter()
                with session.torch.inference_mode():
                    residual = component(session.torch.from_numpy(features.copy()).unsqueeze(0)).reshape(-1).tolist()
                residual = list(vector(residual,6,'learned residual'))
                model_ms = 1000*(perf_counter()-model_started);model_times.append(model_ms)
            if controller is None:
                decision = dict(executed_arm=list(observation.ppo_arm),decision='native_ppo_full',phase='ppo',
                    selected_check=None,candidate_checks={},estimated_state=None)
            elif residual is None:
                decision = controller.decide(observation)
            else:
                # The same unchanged screen and fallback check every candidate.
                decision = controller.decide(observation,residual_arm=residual)
            arm = vector(decision.get('executed_arm'),6,'executed arm')
            require(all(abs(x) <= 1. for x in arm),'Executed command exceeds normalized action bounds')
            executed = proposed.clone()
            executed[:,:6] = session.torch.as_tensor(arm,dtype=proposed.dtype,device=proposed.device)
            elapsed = 1000*(perf_counter()-started)
            record = dict(control=session.control+1,variant=variant,
                runtime_observation=dict(tcp_world_p_qwxyz=list(observation.tcp_world_p_qwxyz),
                    joint_positions=list(observation.joint_positions),previous_arm=list(observation.previous_arm),
                    ppo_arm=list(observation.ppo_arm)),native_actor_input=actors[-1]['actor_input'],
                runtime_features_90=features.tolist(),learned_residual_arm=residual,
                learned_model_inference_ms=model_ms,ppo_proposal=list(proposal),
                executed_action=session.h.flat(executed),decision_wall_ms=elapsed,**decision)
            decisions.append(record);action_log.write(json.dumps(record,allow_nan=False)+'\n')
            counts[str(decision['decision'])] += 1;decision_times.append(elapsed)
            # Record the dtype-converted command actually passed to env.step.
            applied_arms.append(session.h.flat(executed)[:6])
            return original_step(executed)

        hook = session.network.register_forward_pre_hook(actor_hook)
        session.env.step = runtime_step
        try:
            for control in range(1,101):
                started = perf_counter();latest = session.step(control)
                control_times.append(1000*(perf_counter()-started))
                consistency.append(fixture_consistency(fixture,latest))
                state = observable_state(latest)
                native_states.append(vector(latest['observation'],7,'native TCP state'))
                joint_states.append(state['joint_positions'])
                if control % 20 == 0:
                    print(f'RUNTIME_VALIDATION_PROGRESS case={session.validation_case_id} variant={variant} control={control}',flush=True)
        finally:
            session.env.step = original_step;hook.remove()
    require([r['control'] for r in actors] == list(range(1,101)) and len(decisions)==100,
            'Incomplete sequential actor/action recording')
    considered = [r for r in decisions if 'learned_candidate' in r['candidate_checks']]
    accepted = [r for r in considered if r['decision']=='learned_candidate']
    result = dict(decision_counts=dict(counts),decision_wall_ms_p95=float(np.percentile(decision_times,95)),
        simulated_control_wall_ms_p95=float(np.percentile(control_times,95)),
        learned_model_inference_ms_p95=float(np.percentile(model_times,95)) if model_times else None,
        learned_model_evaluations=len(model_times),learned_candidate_considered_controls=len(considered),
        learned_candidate_accepted_controls=len(accepted),learned_candidate_rejected_controls=len(considered)-len(accepted),
        learned_candidate_not_considered_controls=len(model_times)-len(considered),
        fixture_position_reconstruction_max_mm=max(r['position_error_mm'] for r in consistency),
        fixture_quaternion_reconstruction_max_l2=max(r['quaternion_sign_invariant_l2_error'] for r in consistency),
        latency_scope='Decision includes native-proposal CPU transfer, model inference, shared screen and fallback; control also includes actor, physics and measurement. No deployment timing guarantee.')
    save(session.out/'runtime_bridge_summary.json',result)
    return result


def run_child(args,protocol):
    # Pin the reviewed APIs before frozen worker imports alter sys.path.
    import geometry_screen
    import heldout_session
    from training_reset_session import session_factory
    from runtime_filter import RuntimeObservation,build_controller
    from learned_residual_runtime import load_component
    load_project(args.project_dir)
    condition = protocol['conditions'][args.case]
    require(condition['split']=='validation' and args.variant in VARIANTS,'Only the two planned validation cases are supported')
    target=args.output_dir/'cases'/args.case/'rollouts'/args.variant
    expected=read(Path(protocol['teacher_job'])/'collection/cases'/args.case/'rollout/reset_snapshot.json')
    fixture=protocol['fixtures'][args.case]
    session=None
    try:
        factory=session_factory(args.project_dir,condition,expected)
        session=factory(args.project_dir,Path(protocol['reference_evaluation']),target,'direct')
        session.validation_case_id=args.case
        arm=session.base.agent.controller.controllers['arm'].config
        require(math.isclose(float(session.base._action_scale)*float(arm.pos_upper),.025,abs_tol=1e-8)
                and math.isclose(float(session.base._action_scale_rot)*float(arm.rot_lower),-.05,abs_tol=1e-8)
                and bool(arm.normalize_action) and bool(arm.use_delta) and not bool(arm.use_target),
                'Live controller convention differs from the frozen runtime screen')
        controller=None if args.variant==VARIANTS[0] else build_controller(args.project_dir,fixture,read(args.output_dir/'runtime_calibration.json'))
        component=None
        if args.variant==VARIANTS[2]:
            path=args.output_dir/'frozen_component/best_model.pt'
            require(digest(path)==COMPONENT_SHA,'Frozen learned component differs')
            component,_=load_component(path,protocol['feature_contract_sha256'])
        metadata=dict(controller=args.variant,runtime_variant=args.variant,actor_input_mode='native_TCP',
            privileged_wheel_pose_used=False,extra_actor_observations=False,
            runtime_decision_input_fields=['tcp_world_p_qwxyz','joint_positions','previous_arm','ppo_arm'],
            runtime_decision_ground_truth_access=False,true_state_is_evaluation_only=True,
            runtime_fixture_world_p_qwxyz=fixture,
            fixture_calibration_assumption='Known fixed fixture inferred only from archived reset TCP/world and native TCP-in-fixture observation; noiseless simulation proxies.',
            runtime_calibration_sha256=protocol['calibration_sha256'],
            learned_component_checkpoint_sha256=COMPONENT_SHA,
            learned_component_used_for_control=args.variant==VARIANTS[2],
            runtime_feature_contract_sha256=protocol['feature_contract_sha256'],
            learned_runtime_feature_fields=['native_TCP_pose_in_calibrated_fixture','joint_positions',
                'previous_actually_executed_arm','state_and_command_validity','native_PPO_arm_proposal'],
            learned_runtime_history_states=3,
            runtime_package_sha256=protocol['package_manifest_sha256'],
            runtime_runner_sha256=digest(__file__),native_actor_input_hook_changes_input=False,
            trace_action_semantics='Replay action is the native PPO proposal; filter_actions and observed controls bind actual execution.',
            runtime_filter_config=None if controller is None else dict(controller.config),
            runtime_screen_parameters=None if controller is None else dict(controller.geometry_screen.parameters),
            runtime_screen_source_provenance=None if controller is None else dict(controller.geometry_screen.source_provenance),
            validation_condition=condition,rollout_scope='Frozen two-condition validation comparison; 100 controls; no reserved tests',
            uncertainty_claim='Shared finite empirical estimated-state screen; no robust safety guarantee')
        session.metadata.update(metadata);session.summary.update(metadata)
        directory=Path(__file__).resolve().parent
        manifest=read(directory/'package_manifest.json')
        for name in (*manifest['files_sha256'],'package_manifest.json'):
            shutil.copy2(directory/name,target/'sources'/name)
        shutil.copy2(args.output_dir/'runtime_calibration.json',target/'sources/runtime_calibration.json')
        session._save_metadata()
        execute_controls(session,args.variant,fixture,controller,RuntimeObservation,component)
        closed=session.close('complete')
        require(closed['status']=='complete' and closed['verification']['passed'] and not closed['errors'],
                'Validation recording did not close completely')
        print(f'RUNTIME_VALIDATION_ROLLOUT_COMPLETE case={args.case} variant={args.variant}',flush=True)
    except BaseException as error:
        if session is not None:session.close('error',error)
        raise


def load_recording(folder, variant, protocol, condition):
    import numpy as np
    config, summary = read(folder/"run_config.json"), read(folder/"evaluation_summary.json")
    require(config["runtime_variant"] == variant and config["actor_input_mode"] == "native_TCP"
            and config["privileged_wheel_pose_used"] is False and config["extra_actor_observations"] is False
            and config["checkpoint_sha256"] == CHECKPOINT_SHA256 and config["seeds"] == [0]
            and config["reset_mode"] == "explicit_mount_pose"
            and config["reset_override_options"] == {"mount_pose":condition["mount_pose"]}
            and config["training_condition"] == condition
            and config["validation_condition"] == condition
            and config["learned_component_checkpoint_sha256"] == COMPONENT_SHA and config["control_horizon"] == 100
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
    for i,decision in enumerate(decisions):
        expected = causal_features([f['observation'] for f in frames[:i+1]],
            [f['joint_positions'] for f in frames[:i+1]],
            [r['executed_action'][:6] for r in decisions[:i]],decision['ppo_proposal'][:6])
        require(np.array_equal(np.asarray(decision['runtime_features_90'],dtype=np.float32),expected),
                'Causal online features differ from own executed-command history')
        residual = decision['learned_residual_arm']
        require((residual is not None) == (variant == VARIANTS[2]),'Learned inference leaked into another variant')
        if residual is not None:
            residual = np.asarray(vector(residual,6,'logged residual'))
            if decision['decision']=='learned_candidate':
                require(decision['candidate_checks']['learned_candidate']['passed'] is True
                        and np.allclose(np.clip(np.asarray(decision['ppo_proposal'][:6])+residual,-1,1),
                                        decision['executed_action'][:6],rtol=0,atol=1e-7),
                        'Executed learned candidate was not the checked clipped correction')
    return (config, frames, raw, reset), decisions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--output-dir',type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--case',choices=CASES,required=True)
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    args=parser.parse_args()
    from run_validation_job import verify_package
    verify_package()
    protocol=read(args.output_dir/'protocol.json')
    require(protocol['package_manifest_sha256']==digest(Path(__file__).with_name('package_manifest.json')),
            'Validation package changed between parent and child')
    run_child(args,protocol)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""One user-run matched development rollout with the existing TRAIN mean grasp."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np

from run_runtime_baseline import (digest,fixture_consistency,load_project,observable_state,
    observation_packet,read,require,save,vector)
from run_validation_case import CASES,COMPONENT_SHA,causal_features

METHODS={'Classical_terminal_hold':'Classical_runtime',
         'Learned_terminal_hold':'Learned_runtime'}
METHOD_VERSION='training_mean_terminal_active_hold_v1'
from fixed_mean_calibration import TRAINING_MEAN_POSE_SHA256,build_training_mean_estimator


def execute_controls(session, method, fixture, controller, observation_type, component=None, archived_reset=None):
    """Run 100 controls; evaluation truth never determines decisions or termination."""
    require(method in METHODS,'Unknown declared method')
    require((component is not None)==(METHODS[method]=='Learned_runtime'),'Component/method mismatch')
    latest=session.reset()
    if archived_reset is not None:
        from heldout_session import compare_resets
        reset_check=compare_resets(archived_reset,read(session.out/'reset_snapshot.json'))
        require(reset_check['passed'],'Initial state differs from the archived development condition')
        save(session.out/'initial_state_comparison.json',reset_check)
    state=observable_state(latest)
    consistency=[fixture_consistency(fixture,latest)]
    native_states=[vector(latest['observation'],7,'native TCP state')]
    joint_states=[state['joint_positions']]
    applied_arms,actors,decisions=[],[],[]
    counts=Counter();decision_times=[];control_times=[];model_times=[]
    original_step=session.env.step
    with (session.out/'actor_inputs.jsonl').open('x',buffering=1) as actor_log, \
            (session.out/'filter_actions.jsonl').open('x',buffering=1) as action_log:
        def actor_hook(_module,inputs):
            (native,)=inputs
            actual=session.h.flat(native)
            require(actual==list(native_states[-1]),'Native actor input changed')
            record=dict(control=session.control+1,environment_observation=actual,actor_input=actual,
                input_unchanged=True,input_semantics='Native TCP pose in calibrated fixture frame')
            actors.append(record);actor_log.write(json.dumps(record,allow_nan=False)+'\n')
            return None

        def runtime_step(proposed):
            started=perf_counter()
            proposal=vector(session.h.flat(proposed),7,'PPO proposal')
            previous=applied_arms[-1] if applied_arms else [0.]*6
            observation=observation_packet(state,proposal[:6],previous,observation_type)
            features=causal_features(native_states,joint_states,applied_arms,proposal[:6])
            residual=None;model_ms=None
            if component is not None:
                model_started=perf_counter()
                with session.torch.inference_mode():
                    residual=component(session.torch.from_numpy(features.copy()).unsqueeze(0)).reshape(-1).tolist()
                residual=list(vector(residual,6,'learned residual'))
                model_ms=1000*(perf_counter()-model_started);model_times.append(model_ms)
            decision=controller.decide_from_features(observation,features,residual_arm=residual)
            estimate=decision.get('runtime_grasp_estimate')
            require(estimate is not None and estimate['grasp_p_qwxyz']==controller.pose_estimator.calibration7.tolist()
                and estimate['pose_model_sha256'] is None and estimate['pose_model_used_for_control'] is False,
                'Fixed TRAIN mean estimator failed or changed before execution')
            # The frozen helper calls every fixed calibration training-reset.
            # Correct descriptive metadata here without changing its decisions.
            estimate.update(calibration_source='existing_all_1600_TRAIN_rows_eight_family_mean',
                training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
                training_mean_calibration_sha256=getattr(session,'metadata',{}).get('training_mean_calibration_sha256'),
                output_units='Fixed TRAIN mean TCP-to-wheel pose in metres and wxyz; zero learned pose residual')
            if decision.get('estimated_state') is not None:
                decision['estimated_state']['state_source']='Runtime TCP composed with fixed all-TRAIN-family mean grasp'
            decision['runtime_method_version']=METHOD_VERSION
            arm=vector(decision.get('executed_arm'),6,'executed arm')
            require(all(abs(x)<=1. for x in arm),'Normalized arm bound exceeded')
            executed=proposed.clone()
            executed[:,:6]=session.torch.as_tensor(arm,dtype=proposed.dtype,device=proposed.device)
            require(session.h.flat(executed)[6]==proposal[6], 'Native gripper command changed')
            elapsed=1000*(perf_counter()-started)
            record=dict(control=session.control+1,variant=METHODS[method],estimated_pose_method=method,
                runtime_observation=dict(tcp_world_p_qwxyz=list(observation.tcp_world_p_qwxyz),
                    joint_positions=list(observation.joint_positions),previous_arm=list(observation.previous_arm),
                    ppo_arm=list(observation.ppo_arm)),native_actor_input=actors[-1]['actor_input'],
                runtime_features_90=features.tolist(),learned_residual_arm=residual,
                learned_model_inference_ms=model_ms,ppo_proposal=list(proposal),
                executed_action=session.h.flat(executed),decision_wall_ms=elapsed,**decision)
            decisions.append(record);action_log.write(json.dumps(record,allow_nan=False)+'\n')
            counts[str(decision['decision'])]+=1;decision_times.append(elapsed)
            applied_arms.append(session.h.flat(executed)[:6])
            return original_step(executed)

        hook=session.network.register_forward_pre_hook(actor_hook)
        session.env.step=runtime_step
        try:
            for control in range(1,101):
                started=perf_counter();latest=session.step(control)
                control_times.append(1000*(perf_counter()-started))
                consistency.append(fixture_consistency(fixture,latest))
                state=observable_state(latest)
                native_states.append(vector(latest['observation'],7,'native TCP state'))
                joint_states.append(state['joint_positions'])
                if control%20==0:
                    print(f'TERMINAL_HOLD_PROGRESS case={session.validation_case_id} method={method} control={control}',flush=True)
        finally:
            session.env.step=original_step;hook.remove()
    require([r['control'] for r in actors]==list(range(1,101)) and len(decisions)==100,
        'Incomplete actor/action bridge')
    considered=[r for r in decisions if 'learned_candidate' in r['candidate_checks']]
    accepted=[r for r in considered if r['decision']=='learned_candidate']
    require(all('runtime_grasp_estimate' in r for r in decisions),'Missing pose estimate log')
    pose_times=[r['runtime_grasp_estimate']['pose_model_inference_ms'] for r in decisions
        if r['runtime_grasp_estimate'] is not None and r['runtime_grasp_estimate'].get('pose_model_inference_ms') is not None]
    result=dict(decision_counts=dict(counts),decision_wall_ms_p95=float(np.percentile(decision_times,95)),
        simulated_control_wall_ms_p95=float(np.percentile(control_times,95)),
        learned_model_inference_ms_p95=float(np.percentile(model_times,95)) if model_times else None,
        learned_model_evaluations=len(model_times),learned_candidate_considered_controls=len(considered),
        learned_candidate_accepted_controls=len(accepted),learned_candidate_rejected_controls=len(considered)-len(accepted),
        learned_candidate_not_considered_controls=len(model_times)-len(considered),
        grasp_estimator_evaluations=100,
        pose_model_evaluations=len(pose_times),
        pose_model_inference_ms_p95=float(np.percentile(pose_times,95)) if pose_times else None,
        fixture_position_reconstruction_max_mm=max(r['position_error_mm'] for r in consistency),
        fixture_quaternion_reconstruction_max_l2=max(r['quaternion_sign_invariant_l2_error'] for r in consistency),
        native_success_used_for_control_or_stopping=False,
        fixed_training_mean_used_for_control=True,training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
        latency_scope='Includes fixed mean lookup, optional residual inference, nominal finite screen and fallback; no deployment timing guarantee')
    save(session.out/'runtime_bridge_summary.json',result)
    return result


def run_child(args,protocol):
    import geometry_screen
    import heldout_session
    import runtime_filter
    from training_reset_session import session_factory
    from learned_residual_runtime import load_component
    
    from estimated_pose_controller import nominal_calibration
    from terminal_hold_controller import TerminalHoldController
    load_project(args.project_dir)
    condition=protocol['conditions'][args.case]
    require(condition['split']=='validation' and args.case in CASES,'Only declared development cases supported')
    target=args.output_dir/'cases'/args.case/'rollouts'/args.method
    expected=read(Path(protocol['teacher_job'])/'collection/cases'/args.case/'rollout/reset_snapshot.json')
    fixture=protocol['fixtures'][args.case]
    session=None
    try:
        session=session_factory(args.project_dir,condition,expected)(args.project_dir,
            Path(protocol['reference_evaluation']),target,'direct')
        session.validation_case_id=args.case
        arm=session.base.agent.controller.controllers['arm'].config
        require(math.isclose(float(session.base._action_scale)*float(arm.pos_upper),.025,abs_tol=1e-8)
            and math.isclose(float(session.base._action_scale_rot)*float(arm.rot_lower),-.05,abs_tol=1e-8)
            and bool(arm.normalize_action) and bool(arm.use_delta) and not bool(arm.use_target),
            'Native controller/prediction convention differs')
        original=read(args.output_dir/'runtime_calibration.json')
        nominal=nominal_calibration(original)
        screen=geometry_screen.build_screen(args.project_dir,fixture,nominal)
        mean_calibration=read(args.output_dir/'training_mean_calibration.json')
        require(digest(args.output_dir/'training_mean_calibration.json')==protocol['training_mean_calibration_sha256'],
            'Verified TRAIN mean calibration changed')
        estimator=build_training_mean_estimator(mean_calibration)
        controller=TerminalHoldController(fixture,nominal,screen,pose_estimator=estimator)
        require(controller.config==protocol['controller_config'],'Fixed controller configuration changed')
        component=None
        if METHODS[args.method]=='Learned_runtime':
            checkpoint=args.output_dir/'frozen_component/best_model.pt'
            require(digest(checkpoint)==COMPONENT_SHA,'Frozen action residual checkpoint differs')
            component,_=load_component(checkpoint,protocol['feature_contract_sha256'])
        metadata=dict(controller=args.method,runtime_variant=METHODS[args.method],estimated_pose_method=args.method,
            runtime_method_version=METHOD_VERSION,actor_input_mode='native_TCP',privileged_wheel_pose_used=False,
            extra_actor_observations=False,runtime_decision_ground_truth_access=False,true_state_is_evaluation_only=True,
            runtime_decision_input_fields=['tcp_world_p_qwxyz','joint_positions','previous_arm','ppo_arm'],
            runtime_fixture_world_p_qwxyz=fixture,runtime_calibration_sha256=protocol['calibration_sha256'],
            learned_component_checkpoint_sha256=COMPONENT_SHA,learned_component_used_for_control=component is not None,
            grasp_estimator_checkpoint_sha256=None,grasp_estimator_used_for_control=False,
            fixed_training_mean_used_for_control=True,training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
            training_mean_calibration_sha256=protocol['training_mean_calibration_sha256'],
            fixed_grasp_tcp_p_qwxyz=mean_calibration['mean_grasp_tcp_p_qwxyz'],
            model_input_grasp_assumption='Fixed all-TRAIN-family mean point shared by targeting and geometry; no live object-state input',
            runtime_feature_contract_sha256=protocol['feature_contract_sha256'],learned_runtime_history_states=3,
            runtime_package_sha256=protocol['package_manifest_sha256'],runtime_runner_sha256=digest(__file__),
            native_actor_input_hook_changes_input=False,native_success_used_for_control_or_stopping=False,
            runtime_filter_config=dict(controller.config),runtime_screen_parameters=dict(screen.parameters),
            runtime_screen_source_provenance=dict(screen.source_provenance),validation_condition=condition,
            phase_aware_policy=controller.policy_spec(),
            trace_action_semantics='Replay action is native PPO proposal; filter_actions and physics observer bind executed commands',
            uncertainty_claim='Nominal fixed TRAIN mean point only; no bounded-range robustness or hardware safety guarantee',
            empirical_envelope_ignored_for_estimation_branch=True,
            nominal_geometry_candidate_source='Existing 1600-row eight-family TRAIN mean constant only',
            baseline_description='Classical and frozen learned action correction share the exact TRAIN mean and nominal geometry rule',
            rollout_scope='Four matched terminal active-hold development trials; no reserved tests',
            terminal_hold_spec=controller.terminal_spec(),
            terminal_hold_runtime_truth_access=False)
        session.metadata.update(metadata);session.summary.update(metadata)
        for source in Path(__file__).parent.iterdir():
            if source.is_file():shutil.copy2(source,target/'sources'/source.name)
        shutil.copy2(args.output_dir/'runtime_calibration.json',target/'sources/runtime_calibration.json')
        shutil.copy2(args.output_dir/'protocol.json',target/'sources/training_mean_protocol.json')
        shutil.copy2(args.output_dir/'training_mean_calibration.json',target/'sources/training_mean_calibration.json')
        session._save_metadata()
        archived=read(Path(protocol['source_v2_job'])/'cases'/args.case/'rollouts/Learned_runtime/reset_snapshot.json')
        execute_controls(session,args.method,fixture,controller,runtime_filter.RuntimeObservation,component,archived)
        closed=session.close('complete')
        require(closed['status']=='complete' and closed['verification']['passed'] and not closed['errors'],
            'Recording did not close completely')
        print(f'TERMINAL_HOLD_ROLLOUT_COMPLETE case={args.case} method={args.method} controls=100',flush=True)
    except BaseException as error:
        if session is not None:session.close('error',error)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--output-dir',type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--case',choices=CASES,required=True)
    parser.add_argument('--method',choices=tuple(METHODS),required=True)
    args=parser.parse_args()
    from run_terminal_hold_job import verify_package
    verify_package()
    protocol=read(args.output_dir/'protocol.json')
    require(protocol['package_manifest_sha256']==digest(Path(__file__).with_name('package_manifest.json')),
        'Package changed between parent and child')
    run_child(args,protocol)


if __name__=='__main__':main()

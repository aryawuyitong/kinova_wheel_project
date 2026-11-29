#!/usr/bin/env python3
"""One matched native-observation CFM rollout, with or without the frozen filter."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np
from run_runtime_baseline import digest,fixture_consistency,load_project,observable_state,observation_packet,read,require,save,vector
from run_validation_case import CASES,COMPONENT_SHA,causal_features
from fixed_mean_calibration import TRAINING_MEAN7,TRAINING_MEAN_POSE_SHA256,build_training_mean_estimator

METHODS=('CFM_only','CFM_frozen_filter')
VERSION='cfm_frozen_terminal_filter_development_v1'
CFM_CHECKPOINT_SHA='9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea'

def execute_controls(session,method,fixture,controller,observation_type,component,cfm_actor):
    require(method in METHODS and (controller is not None)==(method=='CFM_frozen_filter')
        and (component is not None)==(method=='CFM_frozen_filter'),'CFM method/controller/component role differs')
    latest=session.reset();state=observable_state(latest)
    native_states=[vector(latest['observation'],7,'native TCP state')];joint_states=[state['joint_positions']]
    applied=[];actors=[];draws=[];actions=[];times=[];control_times=[];model_times=[];consistency=[]
    original_step=session.env.step
    low=session.h.flat(session.low);high=session.h.flat(session.high)
    require(np.allclose(low,[-1.]*6+[0.],rtol=0,atol=1e-7) and
        np.allclose(high,[1.]*6+[.8],rtol=0,atol=1e-7),'Native action bounds differ from the frozen arm/gripper contract')
    with (session.out/'actor_inputs.jsonl').open('x',buffering=1) as actor_log, \
        (session.out/'cfm_actor_inputs.jsonl').open('x',buffering=1) as draw_log, \
        (session.out/'filter_actions.jsonl').open('x',buffering=1) as action_log:
        def on_proposal(draw):
            require(draw['control']==session.control+1 and draw['native_observation7']==list(native_states[-1]),
                'CFM received a non-native or mistimed observation')
            draw.update(native_action_low7=low,native_action_high7=high,
                model_clipped_proposal7=draw['clipped_proposal7'],
                native_clipped_proposal7=np.clip(draw['pre_clip_action7'],low,high).tolist(),
                proposal_policy='CFM',proposal_checkpoint_sha256=CFM_CHECKPOINT_SHA)
            draws.append(draw);draw_log.write(json.dumps(draw,allow_nan=False)+'\n')
            actor=dict(control=draw['control'],actor_input=draw['native_observation7'],
                environment_observation=draw['native_observation7'],input_unchanged=True,
                input_semantics='Native TCP pose in calibrated fixture coordinates',proposal_policy='CFM')
            actors.append(actor);actor_log.write(json.dumps(actor,allow_nan=False)+'\n')
        cfm_actor.on_proposal=on_proposal
        def runtime_step(proposed):
            started=perf_counter();proposal=vector(session.h.flat(proposed),7,'CFM native clipped proposal')
            require(len(draws)==session.control+1 and list(proposal)==draws[-1]['native_clipped_proposal7'],
                'Worker native clipping differs from the recorded CFM draw')
            previous=applied[-1] if applied else [0.]*6
            obs=observation_packet(state,proposal[:6],previous,observation_type)
            features=causal_features(native_states,joint_states,applied,proposal[:6])
            residual=None;model_ms=None
            if method=='CFM_frozen_filter':
                model_started=perf_counter()
                with session.torch.inference_mode():
                    residual=component(session.torch.from_numpy(features.copy()).unsqueeze(0)).reshape(-1).tolist()
                residual=list(vector(residual,6,'frozen action residual'));model_ms=1000*(perf_counter()-model_started)
                model_times.append(model_ms)
                decision=controller.decide_from_features(obs,features,residual_arm=residual)
                estimate=decision.get('runtime_grasp_estimate')
                require(estimate is not None and estimate['grasp_p_qwxyz']==TRAINING_MEAN7
                    and estimate['pose_model_sha256'] is None and estimate['pose_model_used_for_control'] is False,
                    'Frozen TRAIN mean estimator changed')
                estimate.update(calibration_source='existing_all_1600_TRAIN_rows_eight_family_mean',
                    training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
                    training_mean_calibration_sha256=session.metadata['training_mean_calibration_sha256'],
                    output_units='Fixed TRAIN mean TCP-to-wheel pose in metres and wxyz; zero learned pose residual')
                if decision.get('estimated_state') is not None:
                    decision['estimated_state']['state_source']='Runtime TCP composed with fixed all-TRAIN-family mean grasp'
            else:
                decision=dict(executed_arm=list(proposal[:6]),decision='cfm_unfiltered',phase='unfiltered',
                    selected_check=None,candidate_checks={},estimated_state=None,runtime_grasp_estimate=None,
                    terminal_hold_state=None,fallback_not_guaranteed_safe=False,
                    guarantee='None; unfiltered CFM proposal execution',true_state_used_for_decision=False)
            arm=vector(decision['executed_arm'],6,'executed arm')
            require(np.max(np.abs(arm))<=1.,'Filtered arm action exceeds normalized bounds')
            executed=proposed.clone();executed[:,:6]=session.torch.as_tensor(arm,dtype=proposed.dtype,device=proposed.device)
            require(session.h.flat(executed)[6]==proposal[6],'Filter changed the native gripper proposal')
            elapsed=1000*(perf_counter()-started)
            record=dict(control=session.control+1,variant=method,estimated_pose_method=method,
                proposer='CFM',proposal_policy='CFM',proposal_checkpoint_sha256=CFM_CHECKPOINT_SHA,
                runtime_observation=dict(tcp_world_p_qwxyz=list(obs.tcp_world_p_qwxyz),joint_positions=list(obs.joint_positions),
                    previous_arm=list(obs.previous_arm),ppo_arm=list(obs.ppo_arm)),
                native_actor_input=actors[-1]['actor_input'],runtime_features_90=features.tolist(),
                learned_residual_arm=residual,learned_model_inference_ms=model_ms,
                proposal_action=list(proposal),ppo_proposal=list(proposal),
                legacy_ppo_field_semantics='The ppo_proposal and ppo_arm aliases contain the current CFM proposal; no PPO actor was evaluated',
                executed_action=session.h.flat(executed),decision_wall_ms=elapsed,**decision)
            record['runtime_method_version']=VERSION
            actions.append(record);action_log.write(json.dumps(record,allow_nan=False)+'\n')
            applied.append(session.h.flat(executed)[:6]);times.append(elapsed)
            return original_step(executed)
        session.env.step=runtime_step
        try:
            for control in range(1,101):
                started=perf_counter();latest=session.step(control);control_times.append(1000*(perf_counter()-started))
                state=observable_state(latest);native_states.append(vector(latest['observation'],7,'native TCP state'))
                joint_states.append(state['joint_positions']);consistency.append(fixture_consistency(fixture,latest))
                if control%20==0:print(f'CFM_CLOSED_LOOP_PROGRESS case={session.validation_case_id} method={method} control={control}',flush=True)
        finally:session.env.step=original_step;cfm_actor.on_proposal=None
    require(cfm_actor.calls==len(actors)==len(draws)==len(actions)==100,'Incomplete CFM actor/control coverage')
    require(session.legacy_PPO_forward_calls==0,'Legacy PPO actor was evaluated during CFM execution')
    result=dict(decision_counts=dict(Counter(a['decision'] for a in actions)),
        decision_wall_ms_p95=float(np.percentile(times,95)),simulated_control_wall_ms_p95=float(np.percentile(control_times,95)),
        CFM_sampler_wall_ms_p95=float(np.percentile([d['model_inference_ms'] for d in draws],95)),
        learned_model_inference_ms_p95=float(np.percentile(model_times,95)) if model_times else None,
        learned_model_evaluations=len(model_times),CFM_actor_forward_calls=cfm_actor.calls,legacy_PPO_forward_calls=0,
        pose_model_evaluations=0,pose_model_inference_ms_p95=None,
        learned_candidate_considered_controls=sum('learned_candidate' in a['candidate_checks'] for a in actions),
        learned_candidate_accepted_controls=sum(a['decision']=='learned_candidate' for a in actions),
        fixture_position_reconstruction_max_mm=max(x['position_error_mm'] for x in consistency),
        fixture_quaternion_reconstruction_max_l2=max(x['quaternion_sign_invariant_l2_error'] for x in consistency),
        native_success_used_for_control_or_stopping=False,actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
        physical_gripper_semantics='The frozen environment overrides the physical gripper closed; wrapper coordinate7 is preserved')
    result['learned_candidate_rejected_controls']=result['learned_candidate_considered_controls']-result['learned_candidate_accepted_controls']
    save(session.out/'runtime_bridge_summary.json',result)
    return result

def run_child(args,protocol):
    import geometry_screen,runtime_filter
    from cfm_model import load_policy
    from cfm_actor_adapter import CFMProposalActor
    from estimated_pose_controller import nominal_calibration
    from terminal_hold_controller import TerminalHoldController
    from training_reset_session import session_factory
    from learned_residual_runtime import load_component
    load_project(args.project_dir)
    source=args.output_dir/'source_cfm_start';freeze=source/'freeze'
    terminal_protocol=read(freeze/'terminal_evidence/protocol.json')
    condition=terminal_protocol['conditions'][args.case];fixture=terminal_protocol['fixtures'][args.case]
    expected=read(args.output_dir/'reset_references'/(args.case+'.json'))
    target=args.output_dir/'cases'/args.case/'rollouts'/args.method
    session=None;guard=None;original_actor=None
    try:
        session=session_factory(args.project_dir,condition,expected)(args.project_dir,
            Path(terminal_protocol['reference_evaluation']),target,'direct')
        session.validation_case_id=args.case;session.legacy_PPO_forward_calls=0
        original_actor=session.network
        def forbidden_ppo(*_args):
            session.legacy_PPO_forward_calls+=1
            raise RuntimeError('PPO forward is forbidden in a CFM-only proposal rollout')
        guard=original_actor.register_forward_pre_hook(forbidden_ppo)
        model,norm,checkpoint=load_policy(source/'training/best_model.pt',device=session.base.device)
        require(digest(source/'training/best_model.pt')==CFM_CHECKPOINT_SHA,'CFM checkpoint differs')
        require(norm==read(source/'training/normalization.json'),'CFM normalization differs from the frozen trained policy')
        session.torch.backends.cuda.matmul.allow_tf32=False;session.torch.backends.cudnn.allow_tf32=False
        actor=CFMProposalActor(model,norm,lambda:session.control+1).eval();session.network=actor
        controller=None;component=None
        if args.method=='CFM_frozen_filter':
            nominal=nominal_calibration(read(freeze/'runtime_calibration.json'))
            screen=geometry_screen.build_screen(args.project_dir,fixture,nominal)
            controller=TerminalHoldController(fixture,nominal,screen,
                pose_estimator=build_training_mean_estimator(read(freeze/'training_mean_calibration.json')))
            require(controller.config==terminal_protocol['controller_config'],'Frozen filter config changed')
            require(controller.terminal_spec()==terminal_protocol['terminal_hold_spec'],'Frozen terminal hold changed')
            require(digest(freeze/'models/action_residual_best.pt')==COMPONENT_SHA,'Frozen correction checkpoint differs')
            component,_=load_component(freeze/'models/action_residual_best.pt',terminal_protocol['feature_contract_sha256'])
        metadata=dict(controller=args.method,runtime_variant=args.method,estimated_pose_method=args.method,
            runtime_method_version=VERSION,proposal_policy='CFM',proposer='CFM',proposal_checkpoint_sha256=CFM_CHECKPOINT_SHA,
            checkpoint_sha256_role='Legacy PPO harness reference for environment/physics provenance; not the proposal policy',
            legacy_PPO_actor_used_for_control=False,legacy_PPO_forward_calls=0,
            actor_input_mode='native_TCP',privileged_wheel_pose_used=False,extra_actor_observations=False,
            native_actor_input_hook_changes_input=False,runtime_decision_ground_truth_access=False,true_state_is_evaluation_only=True,
            native_success_used_for_control_or_stopping=False,actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
            runtime_fixture_world_p_qwxyz=fixture,runtime_calibration_sha256=terminal_protocol['calibration_sha256'],
            training_mean_calibration_sha256=terminal_protocol['training_mean_calibration_sha256'],
            training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,fixed_grasp_tcp_p_qwxyz=TRAINING_MEAN7,
            learned_component_checkpoint_sha256=COMPONENT_SHA,learned_component_used_for_control=component is not None,
            grasp_estimator_checkpoint_sha256=None,grasp_estimator_used_for_control=False,
            runtime_feature_contract_sha256=terminal_protocol['feature_contract_sha256'],runtime_filter_active=controller is not None,
            runtime_filter_config=terminal_protocol['controller_config'],terminal_hold_spec=terminal_protocol['terminal_hold_spec'],
            frozen_filter_runtime_method_version=terminal_protocol['method_version'],validation_condition=condition,
            CFM_sampler_spec=checkpoint['sampling_spec'],CFM_normalization_sha256=digest(source/'training/normalization.json'),
            native_action_low7=session.h.flat(session.low),native_action_high7=session.h.flat(session.high),
            proposal_condition_fields=['native_TCP_observation_7'],
            filter_runtime_feature_semantics='Three existing proprioceptive histories plus the current CFM arm6 proposal; no PPO proposal',
            legacy_ppo_field_semantics='ppo_proposal and ppo_arm aliases carry CFM; checkpoint_sha256 is the legacy harness reference only',
            legacy_phase_semantics='The frozen phase label ppo denotes the original-proposal phase; the actual proposal producer in this job is CFM',
            action_coordinate_units='Arm coordinates 0..5 normalized in [-1,1]; coordinate6 native gripper radians in [0,0.8], then the unchanged environment enforces closure',
            trace_action_semantics='raw_action is CFM preclip; action is unchanged native-bound clipping; filter_actions binds actual executed actions',
            control_horizon=100,rollout_scope='Four matched CFM development rollouts only; no training or reserved starts')
        if controller is not None:
            metadata.update(runtime_screen_parameters=dict(controller.geometry_screen.parameters),phase_aware_policy=controller.policy_spec())
        session.metadata.update(metadata);session.summary.update(metadata)
        for path in Path(__file__).parent.iterdir():
            if path.is_file():shutil.copy2(path,target/'sources'/path.name)
        session._save_metadata()
        execute_controls(session,args.method,fixture,controller,runtime_filter.RuntimeObservation,component,actor)
        session.summary.update(CFM_actor_forward_calls=actor.calls,legacy_PPO_forward_calls=session.legacy_PPO_forward_calls)
        closed=session.close('complete')
        require(closed['status']=='complete' and closed['verification']['passed'] and not closed['errors'],'CFM recording did not close')
        print(f'CFM_CLOSED_LOOP_ROLLOUT_COMPLETE case={args.case} method={args.method}',flush=True)
    except BaseException as error:
        if session is not None:session.close('error',error)
        raise
    finally:
        if guard is not None:guard.remove()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project-dir','output-dir'):p.add_argument('--'+name,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--case',choices=CASES,required=True);p.add_argument('--method',choices=METHODS,required=True)
    args=p.parse_args();from run_cfm_closed_loop_job import verify_package
    verify_package();protocol=read(args.output_dir/'protocol.json');run_child(args,protocol)

if __name__=='__main__':main()

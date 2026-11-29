#!/usr/bin/env python3
"""One fixed110-control sensitivity rollout; same action target and controller."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from run_runtime_baseline import digest,load_project,read,require
from run_validation_case import CASES
from fixed_mean_calibration import TRAINING_MEAN7,TRAINING_MEAN_POSE_SHA256,build_training_mean_estimator

METHODS=('PPO_action_target','CFM_action_target')
METHOD_VERSION='shared_absolute_action_target_closed_loop_v1'
COMPONENT_SHA='799d0c4e394e6bbb3b5f53d41d9f30232ba8119592bdac22c57d8f62adf380b4'
DATASET_SHA='43852d9a97deb5d08babaa23e7cafd83252db212b6bcf2384d9efae5cbfd9b7a'
TRAINING_SOURCE_SHA='a2e5061f11362c3427a2c5a3558c8215754b573692e97bd333cff5d45852bc55'
CFM_CHECKPOINT_SHA='9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea'

def run_case(args,protocol):
    import geometry_screen,runtime_filter
    from estimated_pose_controller import nominal_calibration
    from far_progress_controller import FarProgressController,GUARD_VERSION
    from horizon_session import session_factory,HORIZON,HORIZON_VERSION
    from action_target_adapter import load_action_target_component
    source=args.output_dir/'source_closed_loop/source_far_guard/source_ppo_terminal'
    source_cfm=args.output_dir/'source_closed_loop/source_far_guard/source_cfm_development/source_cfm_start'
    training=args.output_dir/'source_closed_loop/source_action_target_training'
    old=read(source/'protocol.json');condition=old['conditions'][args.case];fixture=old['fixtures'][args.case]
    expected=read(source/'cases'/args.case/'rollouts/Learned_terminal_hold/reset_snapshot.json')
    require(args.method in METHODS,'Unknown filtered proposer method')
    session=None;actor_hook=None;component_hook=None;target_log=None;original_actor=None
    try:
        load_project(args.project_dir)
        session=session_factory(args.project_dir,condition,expected)(args.project_dir,
            Path(old['reference_evaluation']),args.output_dir/'cases'/args.case/'rollouts'/args.method,'direct')
        session.validation_case_id=args.case
        nominal=nominal_calibration(read(source/'runtime_calibration.json'))
        screen=geometry_screen.build_screen(args.project_dir,fixture,nominal)
        controller=FarProgressController(fixture,nominal,screen,
            pose_estimator=build_training_mean_estimator(read(source/'training_mean_calibration.json')))
        require(controller.config==old['controller_config'] and
            controller.terminal_spec()==old['terminal_hold_spec'],'Existing configuration or terminal method changed')
        require(controller.config['minimum_release_inward_mm']==.1,'Frozen minimum inward requirement differs')
        require(controller.guard_spec()==protocol['progress_guard_spec'],'Approach guard specification changed between parent and child')
        require(digest(training/'action_target_training_job_files.sha256')==TRAINING_SOURCE_SHA,'Frozen action target training archive identity changed')
        require(protocol['action_target_checkpoint_sha256']==COMPONENT_SHA,'Parent and child action target checkpoint identities differ')
        require(digest(training/'training/best_model.pt')==COMPONENT_SHA,'Frozen absolute target checkpoint changed')
        require(digest(training/'dataset/action_target_dataset_files.sha256')==DATASET_SHA,'Frozen target dataset identity changed')
        require(digest(Path(__file__).with_name('target_model.py'))==digest(training/'training/sources/target_model.py'),'Target model helper differs from training')
        require(digest(Path(__file__).with_name('action_target_adapter.py'))==digest(training/'sources/action_target_adapter.py'),'Target adapter differs from the trained kit')
        component,payload=load_action_target_component(training/'training/best_model.pt',expected_dataset_snapshot=DATASET_SHA)
        require(payload['selected_epoch']==520 and payload['current_proposal_in_neural_input'] is False,'Selected target model contract differs')
        policy='PPO' if args.method=='PPO_action_target' else 'CFM'
        legacy_method='Learned_terminal_hold' if policy=='PPO' else 'CFM_frozen_filter'
        legacy_version='training_mean_terminal_active_hold_v1' if policy=='PPO' else 'cfm_frozen_terminal_filter_development_v1'
        legacy_variant='Learned_runtime' if policy=='PPO' else 'CFM_frozen_filter'
        metadata=dict(controller=args.method,primary_method=args.method,proposal_policy=policy,proposer=policy,
            action_target_method_version=METHOD_VERSION,far_progress_method_version=GUARD_VERSION,progress_guard_spec=controller.guard_spec(),
            horizon_version=HORIZON_VERSION,horizon_sensitivity_version=HORIZON_VERSION,effective_terminal_control_budget=HORIZON,control_horizon=HORIZON,original_control_horizon=100,
            task_success_definition_changed=False,terminal_hold_behavior_changed=False,
            original_terminal_spec_control_budget=100,
            runtime_variant=legacy_variant,estimated_pose_method=legacy_method,runtime_method_version=legacy_version,
            actor_input_mode='native_TCP',privileged_wheel_pose_used=False,extra_actor_observations=False,
            runtime_decision_ground_truth_access=False,true_state_is_evaluation_only=True,
            native_actor_input_hook_changes_input=False,native_success_used_for_control_or_stopping=False,
            actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
            runtime_fixture_world_p_qwxyz=fixture,runtime_calibration_sha256=old['calibration_sha256'],
            training_mean_calibration_sha256=old['training_mean_calibration_sha256'],training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
            fixed_grasp_tcp_p_qwxyz=TRAINING_MEAN7,fixed_training_mean_used_for_control=True,
            learned_component_checkpoint_sha256=COMPONENT_SHA,action_target_checkpoint_sha256=COMPONENT_SHA,
            action_target_training_source_sha256=TRAINING_SOURCE_SHA,learned_component_used_for_control=True,
            learned_component_kind=payload['kind'],learned_component_selected_epoch=520,
            learned_component_training_dataset_sha256=DATASET_SHA,learned_neural_input_dimension=84,
            learned_wrapper_input_dimension=90,learned_output_dimension=6,
            learned_current_proposal_in_neural_input=False,action_target_adapter_spec=component.adapter_spec(),
            learned_target_output_semantics='Bounded absolute arm6 target, converted to target minus current proposal without residual clipping',
            grasp_estimator_checkpoint_sha256=None,grasp_estimator_used_for_control=False,
            runtime_feature_contract_sha256=old['feature_contract_sha256'],runtime_filter_active=True,
            runtime_filter_config=dict(controller.config),runtime_screen_parameters=dict(screen.parameters),
            runtime_screen_source_provenance=dict(screen.source_provenance),terminal_hold_spec=controller.terminal_spec(),
            phase_aware_policy=controller.policy_spec(),validation_condition=condition,
            native_action_low7=session.h.flat(session.low),native_action_high7=session.h.flat(session.high),
            source_mean_calibration_unchanged=True,
            legacy_method_label_semantics='Existing tested execution bridge labels are retained; primary_method and action_target_method_version identify this changed method; old bridge labels describe execution plumbing only',
            action_coordinate_units='Arm6 normalized [-1,1]; seventh native gripper radians [0,0.8], followed by unchanged environment closure override',
            rollout_scope='Four prespecified110-control horizon sensitivity trials; original100-control outcomes retained; no fitting or reserved starts')
        original_actor=session.network
        if policy=='PPO':
            session.PPO_actor_forward_calls=0
            def count_ppo(_module,_inputs):session.PPO_actor_forward_calls+=1
            actor_hook=original_actor.register_forward_pre_hook(count_ppo)
            metadata.update(proposal_checkpoint_sha256=old['ppo_checkpoint_sha256'],PPO_actor_used_for_control=True,
                trace_action_semantics='raw/action are the unchanged native PPO proposal; filter_actions binds actually executed arm corrections')
        else:
            from cfm_model import load_policy
            from horizon_cfm_actor import HorizonCFMProposalActor as CFMProposalActor
            session.legacy_PPO_forward_calls=0
            def forbidden_ppo(*_args):
                session.legacy_PPO_forward_calls+=1
                raise RuntimeError('PPO forward is forbidden in the CFM proposal branch')
            actor_hook=original_actor.register_forward_pre_hook(forbidden_ppo)
            require(digest(source_cfm/'training/best_model.pt')==CFM_CHECKPOINT_SHA,'Frozen CFM checkpoint changed')
            model,norm,checkpoint=load_policy(source_cfm/'training/best_model.pt',device=session.base.device)
            require(norm==read(source_cfm/'training/normalization.json'),'Frozen CFM normalization differs')
            session.torch.backends.cuda.matmul.allow_tf32=False;session.torch.backends.cudnn.allow_tf32=False
            cfm_actor=CFMProposalActor(model,norm,lambda:session.control+1).eval();session.network=cfm_actor
            metadata.update(proposal_checkpoint_sha256=CFM_CHECKPOINT_SHA,
                checkpoint_sha256_role='Legacy PPO harness reference for environment/physics provenance; not the CFM proposal policy',
                legacy_PPO_actor_used_for_control=False,CFM_sampler_spec=checkpoint['sampling_spec'],
                CFM_normalization_sha256=digest(source_cfm/'training/normalization.json'),
                native_action_low7=session.h.flat(session.low),native_action_high7=session.h.flat(session.high),
                proposal_condition_fields=['native_TCP_observation_7'],
                legacy_ppo_field_semantics='ppo_proposal, ppo_arm and phase ppo contain/name the current CFM original proposal; no PPO actor was evaluated',
                trace_action_semantics='raw_action is CFM preclip; action is unchanged native-bound clipping; filter_actions binds actual executed actions')
        target_records=[]
        target_log=(session.out/'learned_action_targets.jsonl').open('x',encoding='ascii',buffering=1)
        def record_target(module,inputs,output):
            require(len(inputs)==1 and tuple(inputs[0].shape)==(1,90),'Target adapter received an invalid runtime feature batch')
            control=session.control+1
            require(control==len(target_records)+1 and 1<=control<=HORIZON,'Target adapter evaluation order differs')
            features=inputs[0].detach().cpu().reshape(-1).tolist()
            record=module.last_record
            require(record is not None and record['batch_size']==1 and record['neural_input_dimension']==84
                and record['residual_clipped'] is False,'Target adapter record is incomplete')
            residual=output.detach().cpu().reshape(-1).tolist()
            require(residual==record['residual6'][0] and features[84:]==record['current_proposal6'][0],
                'Target adapter input/output record differs')
            reconstructed=np.clip(np.asarray(features[84:])+np.asarray(residual),-1.,1.)
            bounded=np.asarray(record['bounded_target6'][0])
            require(float(np.max(np.abs(reconstructed-bounded)))<=1e-7,'Algebraic target reconstruction changed')
            item=dict(control=control,primary_method=args.method,proposer=policy,
                component_checkpoint_sha256=COMPONENT_SHA,training_dataset_sha256=DATASET_SHA,
                source_training_index_sha256=TRAINING_SOURCE_SHA,
                neural_input_dimension=84,wrapper_input_dimension=90,feature84=features[:84],
                current_proposal6=features[84:],pre_clip_target6=record['pre_clip_target6'][0],
                bounded_target6=record['bounded_target6'][0],residual6=residual,
                reconstructed_candidate6=reconstructed.tolist(),residual_clipped=False,
                current_proposal_used_by_neural_model=False,ground_truth_used_by_neural_model=False)
            target_records.append(item);target_log.write(json.dumps(item,allow_nan=False)+'\n')
        component_hook=component.register_forward_hook(record_target)
        session.metadata.update(metadata);session.summary.update(metadata)
        for path in Path(__file__).parent.iterdir():
            if path.is_file():shutil.copy2(path,session.out/'sources'/path.name)
        session._save_metadata()
        if policy=='PPO':
            from horizon_execution import execute_ppo_controls as execute_controls
            execute_controls(session,'Learned_terminal_hold',fixture,controller,runtime_filter.RuntimeObservation,component)
            require(session.PPO_actor_forward_calls==HORIZON,'PPO did not propose exactly 110 actions')
            counts=dict(PPO_actor_forward_calls=HORIZON,CFM_actor_forward_calls=0,legacy_PPO_forward_calls=0)
        else:
            from horizon_execution import execute_cfm_controls as execute_controls
            execute_controls(session,'CFM_frozen_filter',fixture,controller,runtime_filter.RuntimeObservation,component,cfm_actor)
            require(cfm_actor.calls==HORIZON and session.legacy_PPO_forward_calls==0,'CFM or forbidden PPO call count differs')
            counts=dict(PPO_actor_forward_calls=0,CFM_actor_forward_calls=HORIZON,legacy_PPO_forward_calls=0)
        require(len(target_records)==HORIZON,'The shared action target was not evaluated exactly 110 times')
        bridge=read(session.out/'runtime_bridge_summary.json');bridge.update(counts)
        bridge.update(primary_method=args.method,far_progress_method_version=GUARD_VERSION,
            horizon_version=HORIZON_VERSION,horizon_sensitivity_version=HORIZON_VERSION,effective_terminal_control_budget=HORIZON,control_horizon=HORIZON,original_control_horizon=100,
            action_target_method_version=METHOD_VERSION,progress_guard_spec=controller.guard_spec(),
            learned_action_target_evaluations=len(target_records),
            learned_component_checkpoint_sha256=COMPONENT_SHA,learned_neural_input_dimension=84,
            learned_wrapper_input_dimension=90,residual_clipped_before_reconstruction=False)
        session.h.save(session.out/'runtime_bridge_summary.json',bridge)
        session.summary.update(counts)
        closed=session.close('complete')
        require(closed['status']=='complete' and closed['verification']['passed'] and not closed['errors'],'Filtered development recording did not close')
        print(f'ACTION_TARGET_HORIZON_ROLLOUT_COMPLETE case={args.case} method={args.method}',flush=True)
    except BaseException as error:
        if session is not None:session.close('error',error)
        raise
    finally:
        if component_hook is not None:component_hook.remove()
        if target_log is not None:target_log.close()
        if actor_hook is not None:actor_hook.remove()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('project-dir','output-dir'):parser.add_argument('--'+name,type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--case',choices=CASES,required=True);parser.add_argument('--method',choices=METHODS,required=True)
    args=parser.parse_args()
    from run_horizon_job import verify_package
    verify_package();protocol=read(args.output_dir/'protocol.json')
    require(protocol['control_horizon']==110 and protocol['horizon_sensitivity_version']=='action_target_110_control_horizon_v1','Sensitivity horizon contract differs')
    run_case(args,protocol)

if __name__=='__main__':main()

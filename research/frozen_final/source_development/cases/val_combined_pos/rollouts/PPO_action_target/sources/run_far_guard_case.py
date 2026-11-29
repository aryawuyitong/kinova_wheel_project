#!/usr/bin/env python3
"""One filtered PPO or CFM development rollout with one approach-stage guard."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import numpy as np
from run_runtime_baseline import digest,load_project,read,require
from run_validation_case import CASES,COMPONENT_SHA
from fixed_mean_calibration import TRAINING_MEAN7,TRAINING_MEAN_POSE_SHA256,build_training_mean_estimator

METHODS=('PPO_far_guard','CFM_far_guard')
CFM_CHECKPOINT_SHA='9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea'

def run_case(args,protocol):
    import geometry_screen,runtime_filter
    from estimated_pose_controller import nominal_calibration
    from far_progress_controller import FarProgressController,GUARD_VERSION
    from training_reset_session import session_factory
    from learned_residual_runtime import load_component
    source=args.output_dir/'source_ppo_terminal'
    source_cfm=args.output_dir/'source_cfm_development/source_cfm_start'
    old=read(source/'protocol.json');condition=old['conditions'][args.case];fixture=old['fixtures'][args.case]
    expected=read(source/'cases'/args.case/'rollouts/Learned_terminal_hold/reset_snapshot.json')
    require(args.method in METHODS,'Unknown filtered proposer method')
    session=None;actor_hook=None;original_actor=None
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
        require(digest(source/'frozen_component/best_model.pt')==COMPONENT_SHA,'Frozen residual checkpoint changed')
        component,_=load_component(source/'frozen_component/best_model.pt',old['feature_contract_sha256'])
        policy='PPO' if args.method=='PPO_far_guard' else 'CFM'
        legacy_method='Learned_terminal_hold' if policy=='PPO' else 'CFM_frozen_filter'
        legacy_version='training_mean_terminal_active_hold_v1' if policy=='PPO' else 'cfm_frozen_terminal_filter_development_v1'
        legacy_variant='Learned_runtime' if policy=='PPO' else 'CFM_frozen_filter'
        metadata=dict(controller=args.method,primary_method=args.method,proposal_policy=policy,proposer=policy,
            far_progress_method_version=GUARD_VERSION,progress_guard_spec=controller.guard_spec(),
            runtime_variant=legacy_variant,estimated_pose_method=legacy_method,runtime_method_version=legacy_version,
            actor_input_mode='native_TCP',privileged_wheel_pose_used=False,extra_actor_observations=False,
            runtime_decision_ground_truth_access=False,true_state_is_evaluation_only=True,
            native_actor_input_hook_changes_input=False,native_success_used_for_control_or_stopping=False,
            actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
            runtime_fixture_world_p_qwxyz=fixture,runtime_calibration_sha256=old['calibration_sha256'],
            training_mean_calibration_sha256=old['training_mean_calibration_sha256'],training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
            fixed_grasp_tcp_p_qwxyz=TRAINING_MEAN7,fixed_training_mean_used_for_control=True,
            learned_component_checkpoint_sha256=COMPONENT_SHA,learned_component_used_for_control=True,
            grasp_estimator_checkpoint_sha256=None,grasp_estimator_used_for_control=False,
            runtime_feature_contract_sha256=old['feature_contract_sha256'],runtime_filter_active=True,
            runtime_filter_config=dict(controller.config),runtime_screen_parameters=dict(screen.parameters),
            runtime_screen_source_provenance=dict(screen.source_provenance),terminal_hold_spec=controller.terminal_spec(),
            phase_aware_policy=controller.policy_spec(),validation_condition=condition,
            native_action_low7=session.h.flat(session.low),native_action_high7=session.h.flat(session.high),
            source_mean_calibration_unchanged=True,
            legacy_method_label_semantics='Existing tested execution bridge labels are retained; primary_method and far_progress_method_version identify this changed method',
            action_coordinate_units='Arm6 normalized [-1,1]; seventh native gripper radians [0,0.8], followed by unchanged environment closure override',
            rollout_scope='Four filtered development repair trials only; no fitting or reserved starts')
        original_actor=session.network
        if policy=='PPO':
            session.PPO_actor_forward_calls=0
            def count_ppo(_module,_inputs):session.PPO_actor_forward_calls+=1
            actor_hook=original_actor.register_forward_pre_hook(count_ppo)
            metadata.update(proposal_checkpoint_sha256=old['ppo_checkpoint_sha256'],PPO_actor_used_for_control=True,
                trace_action_semantics='raw/action are the unchanged native PPO proposal; filter_actions binds actually executed arm corrections')
        else:
            from cfm_model import load_policy
            from cfm_actor_adapter import CFMProposalActor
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
        session.metadata.update(metadata);session.summary.update(metadata)
        for path in Path(__file__).parent.iterdir():
            if path.is_file():shutil.copy2(path,session.out/'sources'/path.name)
        session._save_metadata()
        if policy=='PPO':
            from run_terminal_hold_case import execute_controls
            execute_controls(session,'Learned_terminal_hold',fixture,controller,runtime_filter.RuntimeObservation,component)
            require(session.PPO_actor_forward_calls==100,'PPO did not propose exactly 100 actions')
            counts=dict(PPO_actor_forward_calls=100,CFM_actor_forward_calls=0,legacy_PPO_forward_calls=0)
        else:
            from run_cfm_case import execute_controls
            execute_controls(session,'CFM_frozen_filter',fixture,controller,runtime_filter.RuntimeObservation,component,cfm_actor)
            require(cfm_actor.calls==100 and session.legacy_PPO_forward_calls==0,'CFM or forbidden PPO call count differs')
            counts=dict(PPO_actor_forward_calls=0,CFM_actor_forward_calls=100,legacy_PPO_forward_calls=0)
        bridge=read(session.out/'runtime_bridge_summary.json');bridge.update(counts)
        bridge.update(primary_method=args.method,far_progress_method_version=GUARD_VERSION,
            progress_guard_spec=controller.guard_spec())
        session.h.save(session.out/'runtime_bridge_summary.json',bridge)
        session.summary.update(counts)
        closed=session.close('complete')
        require(closed['status']=='complete' and closed['verification']['passed'] and not closed['errors'],'Filtered development recording did not close')
        print(f'FAR_PROGRESS_ROLLOUT_COMPLETE case={args.case} method={args.method}',flush=True)
    except BaseException as error:
        if session is not None:session.close('error',error)
        raise
    finally:
        if actor_hook is not None:actor_hook.remove()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('project-dir','output-dir'):parser.add_argument('--'+name,type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--case',choices=CASES,required=True);parser.add_argument('--method',choices=METHODS,required=True)
    args=parser.parse_args()
    from run_far_guard_job import verify_package
    verify_package();run_case(args,read(args.output_dir/'protocol.json'))

if __name__=='__main__':main()

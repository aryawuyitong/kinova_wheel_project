#!/usr/bin/env python3
"""One predeclared new-start final trial; frozen native proposer and filter."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import shutil
import numpy as np
from run_runtime_baseline import digest,fixture_consistency,fixture_from_observables,load_project,read,require,save
from fixed_mean_calibration import TRAINING_MEAN7,TRAINING_MEAN_POSE_SHA256,build_training_mean_estimator
from final_execution import METHODS,VERSION,method_roles,execute_controls

COMPONENT_SHA='799d0c4e394e6bbb3b5f53d41d9f30232ba8119592bdac22c57d8f62adf380b4'
DATASET_SHA='43852d9a97deb5d08babaa23e7cafd83252db212b6bcf2384d9efae5cbfd9b7a'
TRAINING_SOURCE_SHA='a2e5061f11362c3427a2c5a3558c8215754b573692e97bd333cff5d45852bc55'
CFM_CHECKPOINT_SHA='9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea'
TARGET_VERSION='shared_absolute_action_target_closed_loop_v1'


def final_session_factory(project,condition,expected_reset,on_reset):
    """Keep the accepted horizon/reset logic, adding the observable fixture callback."""
    from training_reset_session import session_factory
    from horizon_session import HORIZON,HORIZON_VERSION,HorizonSessionMixin,retime_time_limits
    BaseSession=session_factory(project,condition,expected_reset,on_reset)
    class FinalSession(HorizonSessionMixin,BaseSession):
        def __init__(self,project_dir,reference,output,driver):
            super().__init__(project_dir,reference,output,driver)
            retiming=retime_time_limits(self.env,self.gym.Wrapper)
            metadata=dict(control_horizon=HORIZON,episode_limit=HORIZON,
                horizon_version=HORIZON_VERSION,horizon_sensitivity_version=HORIZON_VERSION,
                effective_terminal_control_budget=HORIZON,original_control_horizon=100,
                horizon_retiming=retiming,wrapper_chain=retiming['wrapper_chain'],
                horizon_change_scope='Accepted110-control method; same instance-only wrapper retiming and accounting',
                protocol='Frozen110-control final evaluation; no early stop from success or contact',
                horizon_session_source_sha256=digest(Path(__file__).with_name('horizon_session.py')),
                final_session_adapter_source_sha256=digest(__file__))
            self.metadata.update(metadata);self.summary.update(metadata);self._save_metadata()
    return FinalSession


def run_case(args,protocol):
    import geometry_screen,runtime_filter
    from estimated_pose_controller import nominal_calibration
    from far_progress_controller import FarProgressController,GUARD_VERSION
    from horizon_session import HORIZON,HORIZON_VERSION
    from action_target_adapter import ActionTargetResidualAdapter,load_action_target_component
    require(protocol['control_horizon']==HORIZON and protocol['final_evaluation_version']==VERSION,
        'Frozen final protocol version or horizon differs')
    require(args.case in protocol['conditions'] and args.method in METHODS,'Unknown predeclared final trial')
    condition=protocol['conditions'][args.case]
    require(condition['id']==args.case and condition['split'] in ('test','test_reserved'),
        'Final runner accepts only the predeclared test conditions')
    policy,mode=method_roles(args.method)
    accepted=args.output_dir/'source_development'
    source=accepted/'source_closed_loop/source_far_guard/source_ppo_terminal'
    source_cfm=accepted/'source_closed_loop/source_far_guard/source_cfm_development/source_cfm_start'
    training=accepted/'source_closed_loop/source_action_target_training'
    old=read(source/'protocol.json')
    expected_path=args.output_dir/'cases'/args.case/'rollouts'/METHODS[0]/'reset_snapshot.json'
    expected=None if args.method==METHODS[0] else read(expected_path)
    fixture_path=args.output_dir/'cases'/args.case/'case_fixture.json'
    target=args.output_dir/'cases'/args.case/'rollouts'/args.method
    component=None;payload=None;runtime={}
    session=None;actor_hook=None;component_hook=None;target_log=None

    def on_reset(current,frame,_snapshot):
        require(current.control==current.recorder.batches==0,'Fixture calibration must precede every physical/control step')
        derived=fixture_from_observables(frame['tcp_pose_p_qwxyz'],frame['observation'])
        if args.method==METHODS[0]:
            require(not fixture_path.exists(),'First final reset cannot overwrite a fixture')
            save(fixture_path,dict(case=args.case,fixture_world_p_qwxyz=derived,
                source_tcp_world_p_qwxyz=frame['tcp_pose_p_qwxyz'],source_native_tcp_in_fixture=frame['observation'],
                source_fields=['tcp_pose_p_qwxyz','observation'],source_control=0,source_physics_samples=0,
                true_object_poses_used=False,
                assumption='Known fixed fixture calibrated at the first reset from noiseless simulated TCP/world and native TCP-in-fixture observations'))
        fixture=read(fixture_path)['fixture_world_p_qwxyz'];fixture_consistency(fixture,frame)
        require(np.allclose(derived,fixture,rtol=0,atol=2e-6),'Fixture calibration differs across paired resets')
        controller=None
        if mode!='none':
            nominal=nominal_calibration(read(source/'runtime_calibration.json'))
            screen=geometry_screen.build_screen(args.project_dir,fixture,nominal)
            controller=FarProgressController(fixture,nominal,screen,
                pose_estimator=build_training_mean_estimator(read(source/'training_mean_calibration.json')))
            require(controller.config==old['controller_config'] and controller.terminal_spec()==old['terminal_hold_spec']
                and controller.guard_spec()==protocol['progress_guard_spec'],
                'Accepted classical/controller/terminal behavior changed')
        metadata=dict(runtime_fixture_world_p_qwxyz=fixture,fixture_calibration_sha256=digest(fixture_path),
            fixture_calibration_assumption='Fixed fixture from first pre-control TCP/world and native TCP-in-fixture observations only',
            runtime_filter_config=None if controller is None else dict(controller.config),
            runtime_screen_parameters=None if controller is None else dict(controller.geometry_screen.parameters),
            runtime_screen_source_provenance=None if controller is None else dict(controller.geometry_screen.source_provenance),
            terminal_hold_spec=None if controller is None else controller.terminal_spec(),
            phase_aware_policy=None if controller is None else controller.policy_spec())
        current.metadata.update(metadata);current.summary.update(metadata);current._save_metadata()
        runtime.update(fixture=fixture,controller=controller)

    try:
        load_project(args.project_dir)
        session=final_session_factory(args.project_dir,condition,expected,on_reset)(args.project_dir,
            Path(old['reference_evaluation']),target,'direct')
        session.validation_case_id=args.case
        if mode=='learned':
            require(digest(training/'action_target_training_job_files.sha256')==TRAINING_SOURCE_SHA
                and digest(training/'training/best_model.pt')==COMPONENT_SHA
                and digest(training/'dataset/action_target_dataset_files.sha256')==DATASET_SHA,
                'Frozen absolute-target model or training source changed')
            require(digest(Path(__file__).with_name('target_model.py'))==digest(training/'training/sources/target_model.py')
                and digest(Path(__file__).with_name('action_target_adapter.py'))==digest(training/'sources/action_target_adapter.py'),
                'Frozen target implementation changed')
            component,payload=load_action_target_component(training/'training/best_model.pt',expected_dataset_snapshot=DATASET_SHA)
            require(payload['selected_epoch']==520 and payload['current_proposal_in_neural_input'] is False,
                'Selected absolute target contract differs')
        arm=session.base.agent.controller.controllers['arm'].config
        require(math.isclose(float(session.base._action_scale)*float(arm.pos_upper),.025,abs_tol=1e-8)
            and math.isclose(float(session.base._action_scale_rot)*float(arm.rot_lower),-.05,abs_tol=1e-8)
            and bool(arm.normalize_action) and bool(arm.use_delta) and not bool(arm.use_target),
            'Frozen native command/prediction convention differs')
        metadata=dict(controller=args.method,primary_method=args.method,runtime_variant=args.method,
            proposal_policy=policy,proposer=policy,filter_mode=mode,filter_variant=mode,
            final_evaluation_version=VERSION,final_method_version=VERSION,runtime_method_version=VERSION,
            action_target_method_version=TARGET_VERSION,far_progress_method_version=GUARD_VERSION,
            progress_guard_spec=FarProgressController.guard_spec(),
            horizon_version=HORIZON_VERSION,horizon_sensitivity_version=HORIZON_VERSION,
            effective_terminal_control_budget=HORIZON,control_horizon=HORIZON,original_control_horizon=100,
            task_success_definition_changed=False,terminal_hold_behavior_changed=False,original_terminal_spec_control_budget=100,
            actor_input_mode='native_TCP',privileged_wheel_pose_used=False,extra_actor_observations=False,
            runtime_decision_ground_truth_access=False,true_state_is_evaluation_only=True,
            native_actor_input_hook_changes_input=False,native_success_used_for_control_or_stopping=False,
            actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
            runtime_calibration_sha256=old['calibration_sha256'],training_mean_calibration_sha256=old['training_mean_calibration_sha256'],
            training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,fixed_grasp_tcp_p_qwxyz=TRAINING_MEAN7,
            fixed_training_mean_used_for_control=mode!='none',
            learned_component_checkpoint_sha256=COMPONENT_SHA if mode=='learned' else None,
            action_target_checkpoint_sha256=COMPONENT_SHA,action_target_training_source_sha256=TRAINING_SOURCE_SHA,
            learned_component_used_for_control=mode=='learned',learned_component_kind=None if payload is None else payload['kind'],
            learned_component_selected_epoch=520 if mode=='learned' else None,
            learned_component_training_dataset_sha256=DATASET_SHA if mode=='learned' else None,
            learned_neural_input_dimension=84,learned_wrapper_input_dimension=90,learned_output_dimension=6,
            learned_current_proposal_in_neural_input=False,action_target_adapter_spec=ActionTargetResidualAdapter.adapter_spec(),
            learned_target_output_semantics='Bounded absolute arm6 target; subtract current proposal without residual clipping',
            grasp_estimator_checkpoint_sha256=None,grasp_estimator_used_for_control=False,
            runtime_feature_contract_sha256=old['feature_contract_sha256'],runtime_filter_active=mode!='none',
            test_condition=condition,validation_condition=condition,test_case=args.case,held_out_test=True,
            final_freeze_snapshot_sha256=protocol['freeze_snapshot_sha256'],
            source_mean_calibration_unchanged=True,
            action_coordinate_units='Arm6 normalized [-1,1]; native gripper coordinate7 radians [0,0.8] with frozen closure override',
            native_action_low7=session.h.flat(session.low),native_action_high7=session.h.flat(session.high),
            rollout_scope='Predeclared fresh initial-condition final test; no fitting, selection, threshold changes or success-dependent stopping')
        original_actor=session.network
        cfm_actor=None
        if policy=='PPO':
            session.PPO_actor_forward_calls=0
            def count_ppo(_module,_inputs):session.PPO_actor_forward_calls+=1
            actor_hook=original_actor.register_forward_pre_hook(count_ppo)
            metadata.update(proposal_checkpoint_sha256=old['ppo_checkpoint_sha256'],PPO_actor_used_for_control=True,
                legacy_PPO_actor_used_for_control=True,
                trace_action_semantics='Native PPO raw/action proposals; final filter_actions binds actual wrapper execution')
        else:
            from cfm_model import load_policy
            from horizon_cfm_actor import HorizonCFMProposalActor
            session.legacy_PPO_forward_calls=0
            def forbidden_ppo(*_args):
                session.legacy_PPO_forward_calls+=1
                raise RuntimeError('PPO forward is forbidden in every CFM final branch')
            actor_hook=original_actor.register_forward_pre_hook(forbidden_ppo)
            require(digest(source_cfm/'training/best_model.pt')==CFM_CHECKPOINT_SHA,'Frozen CFM proposal checkpoint changed')
            model,norm,checkpoint=load_policy(source_cfm/'training/best_model.pt',device=session.base.device)
            require(norm==read(source_cfm/'training/normalization.json'),'Frozen CFM normalization changed')
            session.torch.backends.cuda.matmul.allow_tf32=False;session.torch.backends.cudnn.allow_tf32=False
            cfm_actor=HorizonCFMProposalActor(model,norm,lambda:session.control+1).eval();session.network=cfm_actor
            metadata.update(proposal_checkpoint_sha256=CFM_CHECKPOINT_SHA,
                checkpoint_sha256_role='PPO harness checkpoint preserves native environment provenance; CFM is the only active proposer',
                legacy_PPO_actor_used_for_control=False,CFM_sampler_spec=checkpoint['sampling_spec'],
                CFM_normalization_sha256=digest(source_cfm/'training/normalization.json'),
                proposal_condition_fields=['native_TCP_observation_7'],
                trace_action_semantics='Native CFM preclip/raw action and wrapper-clipped proposal; filter_actions binds actual execution')
        target_records=[]
        target_log=(target/'learned_action_targets.jsonl').open('x',encoding='ascii',buffering=1)
        if component is not None:
            def record_target(module,inputs,output):
                require(len(inputs)==1 and tuple(inputs[0].shape)==(1,90),'Invalid target wrapper feature shape')
                k=session.control+1;require(k==len(target_records)+1 and 1<=k<=HORIZON,'Target inference order differs')
                features=inputs[0].detach().cpu().reshape(-1).tolist();record=module.last_record
                require(record is not None and record['batch_size']==1 and record['neural_input_dimension']==84
                    and record['residual_clipped'] is False,'Incomplete learned target metadata')
                residual=output.detach().cpu().reshape(-1).tolist()
                require(residual==record['residual6'][0] and features[84:]==record['current_proposal6'][0],
                    'Target return differs from the saved forward input/output')
                reconstructed=np.clip(np.asarray(features[84:])+np.asarray(residual),-1.,1.)
                require(np.max(np.abs(reconstructed-record['bounded_target6'][0]))<=1e-7,'Absolute target reconstruction changed')
                item=dict(control=k,primary_method=args.method,proposer=policy,
                    component_checkpoint_sha256=COMPONENT_SHA,training_dataset_sha256=DATASET_SHA,
                    source_training_index_sha256=TRAINING_SOURCE_SHA,neural_input_dimension=84,wrapper_input_dimension=90,
                    feature84=features[:84],current_proposal6=features[84:],pre_clip_target6=record['pre_clip_target6'][0],
                    bounded_target6=record['bounded_target6'][0],residual6=residual,reconstructed_candidate6=reconstructed.tolist(),
                    residual_clipped=False,current_proposal_used_by_neural_model=False,ground_truth_used_by_neural_model=False)
                target_records.append(item);target_log.write(json.dumps(item,allow_nan=False)+'\n')
            component_hook=component.register_forward_hook(record_target)
        session.metadata.update(metadata);session.summary.update(metadata)
        for path in Path(__file__).resolve().parent.iterdir():
            if path.is_file():shutil.copy2(path,target/'sources'/path.name)
        session._save_metadata()
        reset_frame=session.reset()
        execute_controls(session,args.method,runtime['fixture'],runtime['controller'],runtime_filter.RuntimeObservation,
            component,cfm_actor,reset_frame=reset_frame)
        if policy=='PPO':
            require(session.PPO_actor_forward_calls==HORIZON,'PPO did not propose exactly110 times')
            counts=dict(PPO_actor_forward_calls=HORIZON,CFM_actor_forward_calls=0,legacy_PPO_forward_calls=0)
        else:
            require(cfm_actor.calls==HORIZON and session.legacy_PPO_forward_calls==0,'CFM/PPO call isolation differs')
            counts=dict(PPO_actor_forward_calls=0,CFM_actor_forward_calls=HORIZON,legacy_PPO_forward_calls=0)
        require(len(target_records)==(HORIZON if mode=='learned' else 0),'Final target inference count differs')
        bridge=read(target/'runtime_bridge_summary.json');bridge.update(counts)
        bridge.update(learned_action_target_evaluations=len(target_records),
            learned_component_checkpoint_sha256=COMPONENT_SHA if mode=='learned' else None,
            learned_neural_input_dimension=84,learned_wrapper_input_dimension=90,
            residual_clipped_before_reconstruction=False)
        save(target/'runtime_bridge_summary.json',bridge);session.summary.update(counts)
        closed=session.close('complete')
        require(closed['status']=='complete' and closed['verification']['passed'] and not closed['errors'],
            'Final recording did not close completely')
        print(f'FINAL_EVALUATION_ROLLOUT_COMPLETE case={args.case} method={args.method}',flush=True)
    except BaseException as error:
        if session is not None:session.close('error',error)
        raise
    finally:
        if component_hook is not None:component_hook.remove()
        if target_log is not None:target_log.close()
        if actor_hook is not None:actor_hook.remove()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project-dir','output-dir'):p.add_argument('--'+name,type=lambda p:Path(p).resolve(),required=True)
    p.add_argument('--case',required=True);p.add_argument('--method',choices=METHODS,required=True)
    args=p.parse_args()
    from run_final_job import verify_package
    verify_package();run_case(args,read(args.output_dir/'protocol.json'))


if __name__=='__main__':main()

"""Frozen execution bridges with only their planned loop/count horizon set to110.

The PPO and CFM per-control code, legacy row labels, learned candidate adapter,
causal feature history, checks and applied gripper commands are unchanged.
"""
from __future__ import annotations
from collections import Counter
import json
from time import perf_counter
import numpy as np
from run_runtime_baseline import fixture_consistency,observable_state,observation_packet,require,save,vector
from run_validation_case import causal_features
from fixed_mean_calibration import TRAINING_MEAN7,TRAINING_MEAN_POSE_SHA256
from horizon_session import HORIZON
PPO_METHODS={'Classical_terminal_hold':'Classical_runtime','Learned_terminal_hold':'Learned_runtime'}
CFM_METHODS=('CFM_only','CFM_frozen_filter')
METHOD_VERSION='training_mean_terminal_active_hold_v1'
VERSION='cfm_frozen_terminal_filter_development_v1'
CFM_CHECKPOINT_SHA='9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea'

def execute_ppo_controls(session, method, fixture, controller, observation_type, component=None, archived_reset=None):
    """Run the prespecified110 controls; evaluation truth never determines decisions or termination."""
    require(method in PPO_METHODS,'Unknown declared method')
    require((component is not None)==(PPO_METHODS[method]=='Learned_runtime'),'Component/method mismatch')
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
            record=dict(control=session.control+1,variant=PPO_METHODS[method],estimated_pose_method=method,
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
            for control in range(1,HORIZON+1):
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
    require([r['control'] for r in actors]==list(range(1,HORIZON+1)) and len(decisions)==HORIZON,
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
        grasp_estimator_evaluations=HORIZON,
        pose_model_evaluations=len(pose_times),
        pose_model_inference_ms_p95=float(np.percentile(pose_times,95)) if pose_times else None,
        fixture_position_reconstruction_max_mm=max(r['position_error_mm'] for r in consistency),
        fixture_quaternion_reconstruction_max_l2=max(r['quaternion_sign_invariant_l2_error'] for r in consistency),
        native_success_used_for_control_or_stopping=False,
        fixed_training_mean_used_for_control=True,training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
        latency_scope='Includes fixed mean lookup, optional residual inference, nominal finite screen and fallback; no deployment timing guarantee')
    save(session.out/'runtime_bridge_summary.json',result)
    return result

def execute_cfm_controls(session,method,fixture,controller,observation_type,component,cfm_actor):
    require(method in CFM_METHODS and (controller is not None)==(method=='CFM_frozen_filter')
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
            for control in range(1,HORIZON+1):
                started=perf_counter();latest=session.step(control);control_times.append(1000*(perf_counter()-started))
                state=observable_state(latest);native_states.append(vector(latest['observation'],7,'native TCP state'))
                joint_states.append(state['joint_positions']);consistency.append(fixture_consistency(fixture,latest))
                if control%20==0:print(f'CFM_CLOSED_LOOP_PROGRESS case={session.validation_case_id} method={method} control={control}',flush=True)
        finally:session.env.step=original_step;cfm_actor.on_proposal=None
    require(cfm_actor.calls==len(actors)==len(draws)==len(actions)==HORIZON,'Incomplete CFM actor/control coverage')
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

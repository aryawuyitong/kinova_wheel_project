"""One110-control native-observation bridge for six predeclared final methods.

The same own-history construction and proposed/native clipping semantics are
used for every method. Simulator truth is recorded by the existing observer;
it is never supplied to a proposer or controller here.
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

VERSION='action_target_final_110_control_v1'
METHODS=('PPO_only','PPO_classical_filter','PPO_learned_filter',
         'CFM_only','CFM_classical_filter','CFM_learned_filter')
CFM_CHECKPOINT_SHA='9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea'


def method_roles(method):
    require(method in METHODS,'Unknown frozen final method')
    policy=method.split('_',1)[0]
    mode='none' if method.endswith('_only') else 'learned' if '_learned_' in method else 'classical'
    return policy,mode


def unfiltered_decision(proposal):
    return dict(executed_arm=list(proposal[:6]),decision='unfiltered',phase='unfiltered',
        selected_check=None,candidate_checks={},estimated_state=None,runtime_grasp_estimate=None,
        terminal_hold_state=None,fallback_not_guaranteed_safe=False,
        guarantee='None; original proposer execution without a filter',true_state_used_for_decision=False)


def execute_controls(session,method,fixture,controller,observation_type,component=None,cfm_actor=None,*,reset_frame):
    policy,mode=method_roles(method)
    require((controller is None)==(mode=='none') and (component is not None)==(mode=='learned'),
        'Controller/component does not match the predeclared method')
    require((cfm_actor is not None)==(policy=='CFM'),'Proposal actor does not match the predeclared policy')
    require(session.did_reset and session.control==0 and reset_frame['step']==0,
        'Use the single recorded pre-control reset')
    state=observable_state(reset_frame)
    native_states=[vector(reset_frame['observation'],7,'native TCP state')]
    joint_states=[state['joint_positions']]
    applied=[];actors=[];draws=[];actions=[];times=[];control_times=[];model_times=[]
    consistency=[fixture_consistency(fixture,reset_frame)]
    low=session.h.flat(session.low);high=session.h.flat(session.high)
    require(np.allclose(low,[-1.]*6+[0.],rtol=0,atol=1e-7)
        and np.allclose(high,[1.]*6+[.8],rtol=0,atol=1e-7),'Native arm/gripper bounds changed')
    original_step=session.env.step
    actor_hook=None
    with (session.out/'actor_inputs.jsonl').open('x',buffering=1) as actor_log, \
            (session.out/'filter_actions.jsonl').open('x',buffering=1) as action_log, \
            (session.out/'cfm_actor_inputs.jsonl').open('x',buffering=1) as draw_log:
        def on_ppo(_module,inputs):
            (native,)=inputs;actual=session.h.flat(native)
            require(actual==list(native_states[-1]),'PPO actor input changed')
            record=dict(control=session.control+1,environment_observation=actual,actor_input=actual,
                input_unchanged=True,proposal_policy='PPO',input_semantics='Native TCP pose in calibrated fixture coordinates')
            actors.append(record);actor_log.write(json.dumps(record,allow_nan=False)+'\n')
        def on_cfm(draw):
            require(draw['control']==session.control+1 and draw['native_observation7']==list(native_states[-1]),
                'CFM actor received a mistimed or changed native observation')
            draw.update(native_action_low7=low,native_action_high7=high,
                model_clipped_proposal7=draw['clipped_proposal7'],
                native_clipped_proposal7=np.clip(draw['pre_clip_action7'],low,high).tolist(),
                proposal_policy='CFM',proposal_checkpoint_sha256=CFM_CHECKPOINT_SHA)
            draws.append(draw);draw_log.write(json.dumps(draw,allow_nan=False)+'\n')
            record=dict(control=draw['control'],environment_observation=draw['native_observation7'],
                actor_input=draw['native_observation7'],input_unchanged=True,proposal_policy='CFM',
                input_semantics='Native TCP pose in calibrated fixture coordinates')
            actors.append(record);actor_log.write(json.dumps(record,allow_nan=False)+'\n')
        if policy=='PPO':actor_hook=session.network.register_forward_pre_hook(on_ppo)
        else:cfm_actor.on_proposal=on_cfm

        def runtime_step(proposed):
            started=perf_counter();proposal=vector(session.h.flat(proposed),7,'native proposal')
            if policy=='CFM':
                require(len(draws)==session.control+1 and list(proposal)==draws[-1]['native_clipped_proposal7'],
                    'CFM native clipping differs from its sampled proposal')
            previous=applied[-1] if applied else [0.]*6
            obs=observation_packet(state,proposal[:6],previous,observation_type)
            features=causal_features(native_states,joint_states,applied,proposal[:6])
            residual=None;model_ms=None
            if component is not None:
                model_started=perf_counter()
                with session.torch.inference_mode():
                    residual=component(session.torch.from_numpy(features.copy()).unsqueeze(0)).reshape(-1).tolist()
                residual=list(vector(residual,6,'learned algebraic residual'))
                model_ms=1000*(perf_counter()-model_started);model_times.append(model_ms)
            decision=unfiltered_decision(proposal) if controller is None else controller.decide_from_features(
                obs,features,residual_arm=residual)
            if controller is not None:
                estimate=decision.get('runtime_grasp_estimate')
                require(estimate is not None and estimate['grasp_p_qwxyz']==TRAINING_MEAN7
                    and estimate['pose_model_sha256'] is None and estimate['pose_model_used_for_control'] is False,
                    'Frozen TRAIN mean changed or could not be estimated')
                estimate.update(calibration_source='existing_all_1600_TRAIN_rows_eight_family_mean',
                    training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
                    training_mean_calibration_sha256=session.metadata['training_mean_calibration_sha256'],
                    output_units='Fixed TRAIN mean TCP-to-wheel pose in metres and wxyz; zero learned pose residual')
                if decision.get('estimated_state') is not None:
                    decision['estimated_state']['state_source']='Runtime TCP composed with fixed all-TRAIN-family mean grasp'
            arm=vector(decision['executed_arm'],6,'executed arm')
            require(max(abs(v) for v in arm)<=1.,'Normalized executed arm bounds exceeded')
            executed=proposed.clone()
            executed[:,:6]=session.torch.as_tensor(arm,dtype=proposed.dtype,device=proposed.device)
            require(session.h.flat(executed)[6]==proposal[6],'Native gripper channel changed')
            elapsed=1000*(perf_counter()-started)
            record=dict(control=session.control+1,variant=method,primary_method=method,
                estimated_pose_method=method,proposer=policy,proposal_policy=policy,filter_variant=mode,
                proposal_checkpoint_sha256=session.metadata['proposal_checkpoint_sha256'],
                runtime_observation=dict(tcp_world_p_qwxyz=list(obs.tcp_world_p_qwxyz),joint_positions=list(obs.joint_positions),
                    previous_arm=list(obs.previous_arm),ppo_arm=list(obs.ppo_arm)),native_actor_input=actors[-1]['actor_input'],
                runtime_features_90=features.tolist(),learned_residual_arm=residual,learned_model_inference_ms=model_ms,
                proposal_action=list(proposal),ppo_proposal=list(proposal),
                legacy_ppo_field_semantics='ppo_proposal and ppo_arm alias the current original proposal of the declared policy',
                executed_action=session.h.flat(executed),decision_wall_ms=elapsed)
            # The frozen controller already reports its own runtime version.
            # Merge its diagnostics without duplicate keyword arguments, then
            # distinguish the controller version from this execution bridge.
            record.update(decision)
            record['controller_runtime_method_version']=decision.get('runtime_method_version')
            record.update(runtime_method_version=VERSION,final_method_version=VERSION)
            actions.append(record);action_log.write(json.dumps(record,allow_nan=False)+'\n')
            applied.append(session.h.flat(executed)[:6]);times.append(elapsed)
            return original_step(executed)
        session.env.step=runtime_step
        try:
            for control in range(1,HORIZON+1):
                started=perf_counter();latest=session.step(control);control_times.append(1000*(perf_counter()-started))
                state=observable_state(latest);native_states.append(vector(latest['observation'],7,'native TCP state'))
                joint_states.append(state['joint_positions']);consistency.append(fixture_consistency(fixture,latest))
                if control%20==0 or control==HORIZON:
                    print(f'FINAL_EVALUATION_PROGRESS case={session.validation_case_id} method={method} control={control}',flush=True)
        finally:
            session.env.step=original_step
            if actor_hook is not None:actor_hook.remove()
            if cfm_actor is not None:cfm_actor.on_proposal=None
    require([a['control'] for a in actors]==[a['control'] for a in actions]==list(range(1,HORIZON+1)),
        'Incomplete native actor/action coverage')
    require(len(draws)==(HORIZON if policy=='CFM' else 0),'Wrong flow sampling count')
    considered=[a for a in actions if 'learned_candidate' in a['candidate_checks']]
    accepted=[a for a in considered if a['decision']=='learned_candidate']
    result=dict(primary_method=method,proposal_policy=policy,filter_variant=mode,final_method_version=VERSION,
        decision_counts=dict(Counter(a['decision'] for a in actions)),decision_wall_ms_p95=float(np.percentile(times,95)),
        simulated_control_wall_ms_p95=float(np.percentile(control_times,95)),
        learned_model_inference_ms_p95=float(np.percentile(model_times,95)) if model_times else None,
        learned_model_evaluations=len(model_times),learned_candidate_considered_controls=len(considered),
        learned_candidate_accepted_controls=len(accepted),learned_candidate_rejected_controls=len(considered)-len(accepted),
        learned_candidate_not_considered_controls=len(model_times)-len(considered),
        grasp_estimator_evaluations=HORIZON if controller is not None else 0,pose_model_evaluations=0,
        pose_model_inference_ms_p95=None,fixture_position_reconstruction_max_mm=max(c['position_error_mm'] for c in consistency),
        fixture_quaternion_reconstruction_max_l2=max(c['quaternion_sign_invariant_l2_error'] for c in consistency),
        native_success_used_for_control_or_stopping=False,actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
        fixed_training_mean_used_for_control=controller is not None,
        training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256 if controller is not None else None,
        physical_gripper_semantics='Original environment closure override; wrapper gripper proposal preserved',
        latency_scope='Saved host timing only; no deployment deadline guarantee')
    if draws:result['CFM_sampler_wall_ms_p95']=float(np.percentile([d['model_inference_ms'] for d in draws],95))
    save(session.out/'runtime_bridge_summary.json',result)
    return result

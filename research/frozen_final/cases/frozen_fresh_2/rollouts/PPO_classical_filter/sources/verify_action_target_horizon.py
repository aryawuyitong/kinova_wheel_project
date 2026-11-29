#!/usr/bin/env python3
"""Verify one fixed 110-control horizon sensitivity from saved records only.

No neural inference, physics, training, CAD execution or network is started.
The original100-control outcomes remain failures where recorded; new110-control
outcomes are a separate protocol, not a rewrite of the original task result.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import shutil
import saved_measurement_checks as measured
import verify_action_target_closed_loop as original
import verify_cfm_closed_loop as cfm_backup
import verify_far_progress_guard as far_backup

CASES=original.CASES
METHODS=original.METHODS
COMPONENT_SHA=original.COMPONENT_SHA
DATASET_SHA=original.DATASET_SHA
TRAINING_SHA=original.TRAINING_SHA
VERSION='action_target_110_control_horizon_v1'
SOURCE_SHA='1f08f047d2050ca9fba41661d8736cb2aed7b96a69852de35afe9a054e2279b9'
HORIZON=110
ORIGINAL_HORIZON=100
INDEX='action_target_horizon_files.sha256'
require,digest,read,rows=measured.require,measured.digest,measured.read,measured.rows
finite_vector=original.finite_vector


def verify_target_records(records,actions,method):
    """Bind saved neural targets to causal histories and actual residuals."""
    proposer='PPO' if method==METHODS[0] else 'CFM'
    require([r['control'] for r in records]==[a['control'] for a in actions]==list(range(1,len(actions)+1)),
        'Action-target inference-log coverage differs')
    selected=[];exceed_one=[];maximum=0.;max_reconstruction_error=0.
    for record,action in zip(records,actions):
        require(record['primary_method']==method and record['proposer']==proposer
            and record['component_checkpoint_sha256']==COMPONENT_SHA
            and record['training_dataset_sha256']==DATASET_SHA
            and record['source_training_index_sha256']==TRAINING_SHA
            and record['neural_input_dimension']==84 and record['wrapper_input_dimension']==90
            and record['residual_clipped'] is False
            and record['current_proposal_used_by_neural_model'] is False
            and record['ground_truth_used_by_neural_model'] is False,
            'Neural action-target source, shape or declared input scope differs')
        feature=finite_vector(record['feature84'],84,'neural history')
        proposal=finite_vector(record['current_proposal6'],6,'current proposal')
        pre=finite_vector(record['pre_clip_target6'],6,'raw absolute target')
        target=finite_vector(record['bounded_target6'],6,'bounded absolute target')
        residual=finite_vector(record['residual6'],6,'unclipped algebraic residual')
        reconstructed=finite_vector(record['reconstructed_candidate6'],6,'reconstructed candidate')
        require(feature==action['runtime_features_90'][:84]
            and proposal==action['runtime_features_90'][84:90]==action['ppo_proposal'][:6]
            and all(abs(v)<=1. for v in proposal),'Target inputs differ from the actual causal packet/current proposer')
        require(target==[max(-1.,min(1.,v)) for v in pre],'Absolute target was not bounded before residual subtraction')
        expected=[measured.f32(t-p) for t,p in zip(target,proposal)]
        require(residual==expected==action['learned_residual_arm'],
            'Residual was clipped or differs from bounded target minus current proposal')
        candidate=[max(-1.,min(1.,p+r)) for p,r in zip(proposal,residual)]
        require(measured.numeric_equal(candidate,reconstructed,1e-12),
            'Recorded candidate differs from proposal plus the unclipped residual')
        error=max(abs(a-b) for a,b in zip(candidate,target));max_reconstruction_error=max(max_reconstruction_error,error)
        require(error<=1e-7,'Residual reconstruction is not the bounded absolute target')
        maximum=max(maximum,max(abs(v) for v in residual))
        if any(abs(v)>1. for v in residual):exceed_one.append(action['control'])
        if action['decision']=='learned_candidate':
            require(action['candidate_checks']['learned_candidate']['passed'] is True
                and measured.numeric_equal(action['executed_arm'],candidate,1e-10)
                and measured.numeric_equal(action['executed_action'][:6],target,1e-7),
                'Executed learned candidate differs from its checked reconstructed absolute target')
            selected.append(action['control'])
    return dict(target_evaluations=len(actions),selected_learned_target_controls=selected,
        residual_coordinates_exceeding_one_controls=exceed_one,maximum_absolute_residual=maximum,
        maximum_reconstruction_error=max_reconstruction_error,residual_clipped=False,
        current_proposal_excluded_from_neural_input=True)

def verify_ppo_execution(frames, actions, actors, trace, controls, config):
    expected = list(range(1,HORIZON+1))
    require([f['step'] for f in frames] == list(range(HORIZON+1))
        and [a['control'] for a in actions] == [a['control'] for a in actors]
        == [t['control_id'] for t in trace] == [c['control_id'] for c in controls] == expected,
        'PPO control/frame coverage differs')
    low, high = config['native_action_low7'], config['native_action_high7']
    require(low[:6] == [-1.] * 6 and high[:6] == [1.] * 6 and low[6] == 0.
        and abs(high[6] - .8) < 1e-6, 'Native action bounds differ')
    previous = [0.] * 6
    changed = 0
    for k, (action, actor, transition, observer) in enumerate(zip(actions, actors, trace, controls)):
        native = frames[k]['observation']
        require(actor['input_unchanged'] is True and actor['actor_input'] == actor['environment_observation']
            == native == action['native_actor_input'], 'PPO actor input is not the native TCP observation')
        proposal = action.get('proposal_action', action['ppo_proposal'])
        raw = transition['raw_action']
        require(action.get('proposer', 'PPO') == 'PPO' and proposal == action['ppo_proposal']
            == transition['action'] == frames[k+1]['action']
            and proposal == [max(a, min(b, x)) for a,b,x in zip(low, high, raw)],
            'PPO proposal identity or native clipping differs')
        require(transition['observation_before'] == native
            and transition['observation_after'] == frames[k+1]['observation'], 'PPO transition timing differs')
        packet = action['runtime_observation']
        require(set(packet) == {'tcp_world_p_qwxyz', 'joint_positions', 'previous_arm', 'ppo_arm'}
            and packet['tcp_world_p_qwxyz'] == frames[k]['tcp_pose_p_qwxyz']
            and packet['joint_positions'] == frames[k]['joint_positions']
            and packet['previous_arm'] == previous and packet['ppo_arm'] == proposal[:6],
            'PPO filter packet is not causal')
        executed = action['executed_action']
        require(executed == measured.flattened(observer['action_at_wrapper'])
            and executed[6] == proposal[6]
            and measured.numeric_equal(action['executed_arm'], executed[:6], 1e-7), 'PPO actual execution differs')
        features = []
        for lag in range(3):
            state = k-lag
            if state < 0:
                features += [0.] * 28
            else:
                features += frames[state]['observation'] + frames[state]['joint_positions']
                features += actions[state-1]['executed_action'][:6] if state else [0.] * 6
                features += [1., float(state >= 1)]
        require(action['runtime_features_90'] == list(map(measured.f32, features + proposal[:6])),
            'PPO filter features do not match own executed history')
        changed += int(max(abs(a-b) for a,b in zip(executed[:6], proposal[:6])) > 2e-6)
        previous = executed[:6]
    return dict(changed_arm_controls=changed)

def verify_actor_execution(frames, actions, actors, cfm, trace, controls, method):
    """Bind the native input, logged sample, proposal, and actually executed action."""
    expected = list(range(1,HORIZON+1))
    require([f['step'] for f in frames] == list(range(HORIZON+1))
        and [r['control'] for r in actions] == [r['control'] for r in actors]
        == [r['control'] for r in cfm] == [r['control_id'] for r in trace]
        == [r['control_id'] for r in controls] == expected, 'CFM state/action coverage differs')
    previous = [0.] * 6
    changed = 0
    seed_values = []
    initial_noises = []
    for k, (action, actor, sample, transition, observer) in enumerate(zip(actions, actors, cfm, trace, controls)):
        before, after = frames[k], frames[k+1]
        native = finite_vector(before['observation'], 7, 'native TCP condition')
        require(actor['input_unchanged'] is True and actor['actor_input'] == actor['environment_observation']
            == native == sample['native_observation7'] == action['native_actor_input'], 'Native CFM observation binding differs')
        require(sample['control'] == k+1 and sample['noise_seed'] == 785000+k+1, 'CFM seeded sampling schedule differs')
        initial_noises.append(finite_vector(sample['initial_noise7'], 7, 'initial flow noise'))
        seed_values.append(sample['noise_seed'])
        pre = finite_vector(sample['pre_clip_action7'], 7, 'pre-clipped CFM proposal')
        model_proposal = finite_vector(sample['clipped_proposal7'], 7, 'model-clipped CFM proposal')
        require(model_proposal == [max(-1., min(1., x)) for x in pre], 'CFM model clipping differs')
        low = finite_vector(sample['native_action_low7'], 7, 'native action lower bounds')
        high = finite_vector(sample['native_action_high7'], 7, 'native action upper bounds')
        require(low[:6] == [-1.] * 6 and high[:6] == [1.] * 6
            and low[6] == 0. and abs(high[6] - .8) < 1e-6, 'Native action interface bounds differ')
        proposal = finite_vector(sample['native_clipped_proposal7'], 7, 'native-clipped CFM proposal')
        require(proposal == [max(a, min(b, x)) for a, b, x in zip(low, high, pre)],
            'Native environment clipping differs from the pre-clipped proposal')
        require(action['proposer'] == 'CFM' and action['proposal_action'] == action['ppo_proposal']
            == proposal == after['action'] == transition['action'], 'Proposal identity or legacy alias binding differs')
        require(transition['raw_action'] == pre and transition['observation_before'] == native
            and transition['observation_after'] == after['observation'], 'Native transition timing/raw proposal differs')
        executed = finite_vector(action['executed_action'], 7, 'executed wrapper action')
        require(executed == measured.flattened(observer['action_at_wrapper'])
            and executed[6] == proposal[6], 'Actual action or preserved gripper channel differs')
        require(max(abs(x) for x in executed) <= 1.000002, 'Executed wrapper action exceeds declared bounds')
        require(measured.numeric_equal(action['executed_arm'], executed[:6], 1e-7), 'Executed arm differs')
        packet = action['runtime_observation']
        require(set(packet) == {'tcp_world_p_qwxyz', 'joint_positions', 'previous_arm', 'ppo_arm'}
            and packet['tcp_world_p_qwxyz'] == before['tcp_pose_p_qwxyz']
            and packet['joint_positions'] == before['joint_positions']
            and packet['previous_arm'] == previous and packet['ppo_arm'] == proposal[:6], 'Runtime packet is not causal/current-CFM bound')
        features = []
        for lag in range(3):
            state = k-lag
            if state < 0:
                features += [0.] * 28
            else:
                features += frames[state]['observation'] + frames[state]['joint_positions']
                features += actions[state-1]['executed_action'][:6] if state else [0.] * 6
                features += [1., float(state >= 1)]
        require(action['runtime_features_90'] == list(map(measured.f32, features + proposal[:6])),
            'Runtime filter history or current proposer feature differs')
        altered = max(abs(a-b) for a,b in zip(executed[:6], proposal[:6])) > 2e-6
        changed += int(altered)
        if method == METHODS[0]:
            require(executed == proposal and action['learned_residual_arm'] is None,
                'Unfiltered CFM proposal was altered or used a residual')
        previous = executed[:6]
    return dict(changed_arm_controls=changed, noise_seeds=seed_values, initial_noises=initial_noises)

def verify_terminal_log(actions, config):
    spec = config['terminal_hold_spec']
    require(spec['entry_estimated_worst_depth_mm'] == 6.
            and spec['entry_lateral_gate_mm'] == 2.
            and spec['entry_orientation_gate_deg'] == 2., 'Predeclared terminal gates differ')
    entry, target, admitted, fallback = None, None, [], []
    for action in actions:
        k = action['control']; state = action['estimated_state']
        eligible = (state['estimated_worst_depth_mm'] <= 6.
                    and state['estimated_worst_lateral_mm'] <= 2.
                    and state['estimated_orientation_error_deg'] <= 2.)
        if entry is None and eligible:
            entry, target = k, action['runtime_observation']['tcp_world_p_qwxyz']
        terminal = action['terminal_hold_state']
        require(terminal['active'] is (entry is not None)
                and terminal['entry_control'] == entry
                and terminal['target_tcp_world_p_qwxyz'] == target,
                'Terminal latch timing or target differs from runtime state')
        if entry is None:
            require(action['phase'] != 'terminal_hold', 'Premature terminal phase')
        else:
            require(action['phase'] == 'terminal_hold'
                    and terminal['native_success_used'] is False
                    and terminal['actual_wheel_pose_used'] is False
                    and terminal['contact_force_used'] is False,
                    'Terminal latch released or used evaluation-only information')
            require(action['decision'] in ('terminal_active_hold', 'terminal_fallback_zero_checked',
                                           'terminal_fallback_zero_unresolved'),
                    'Undeclared terminal action choice')
            if action['decision'] == 'terminal_active_hold':
                require(terminal['active_hold_candidate_admitted'] is True
                        and action['selected_check']['passed'] is True,
                        'Active hold executed without a passing final check')
                admitted.append(k)
            else:
                require(terminal['active_hold_candidate_admitted'] is False,
                        'Rejected active hold was marked admitted')
                fallback.append(k)
    return dict(terminal_entry_control=entry, target_tcp_world_p_qwxyz=target,
                terminal_controls=list(range(entry,HORIZON+1)) if entry is not None else [],
                admitted_active_hold_controls=admitted, terminal_fallback_controls=fallback)

def physics_rows(run):
    folder=Path(run)/'measurements/evaluation';manifest=read(folder/'manifest.json')
    require(manifest['closed'] is True and not manifest['errors']
        and (manifest['num_envs'],manifest['sim_freq'],manifest['control_freq'],manifest['physics_batches'],manifest['control_calls'])
        ==(1,200,20,HORIZON*10,HORIZON),'Incomplete110-control physics recording')
    measured.validate_force_timing(manifest)
    result=[];cursor=1
    for item in manifest['chunks']:
        name=item['file']
        require(Path(name).name==name and digest(folder/name)==item['sha256']
            and item['start_physics_batch']==cursor and item['end_physics_batch']==cursor+item['batches']-1,
            'Physics chunk identity or ordering differs')
        result.extend(measured.read_npy(folder/name,(item['batches'],1,27)))
        cursor+=item['batches']
    require(cursor==HORIZON*10+1 and len(result)==HORIZON*10,'Incorrect110-control physics sample count')
    return result


def independent_metrics(frames,raw,geometry,fixture):
    require([f['step'] for f in frames]==list(range(HORIZON+1))
        and len(raw)==HORIZON*10 and [g['physics_sample'] for g in geometry]==list(range(HORIZON*10+1)),
        'Incorrect110-control state or geometry coverage')
    final=frames[-1]
    require(all(type(f['native_success']) is bool and type(f['is_grasped']) is bool for f in frames),
        'Invalid native success or grasp flag')
    volumes=[]
    for item in geometry:
        value=item.get('reference_total_wheel_hub_overlap_mm3')
        if item.get('geometry_valid') is True and type(value) in (int,float) and math.isfinite(value) and value>=0:
            volumes.append(float(value))
    hub=[math.sqrt(sum(v*v for v in row[21:24])) for row in raw]
    leg=[math.sqrt(sum(v*v for v in row[24:27])) for row in raw]
    axis=measured.fixture_axis(fixture[3:]);start=HORIZON-20
    late=1000*sum((frames[start]['wheel_pose_p_qwxyz'][i]-final['wheel_pose_p_qwxyz'][i])*axis[i] for i in range(3))
    grasp=next((f['step'] for f in frames if f['is_grasped']),None)
    losses=[f['step'] for f in frames[1:] if grasp is not None and f['step']>grasp and not f['is_grasped']]
    streak=0
    for f in reversed(frames[1:]):
        if not f['native_success']:break
        streak+=1
    return dict(native_success_at_end=final['native_success'],first_native_success_control=next((f['step'] for f in frames[1:] if f['native_success']),None),
        final_is_grasped=final['is_grasped'],first_confirmed_grasp_control=grasp,grasp_loss_controls=losses,
        grasp_loss_control_count=len(losses),terminal_native_success_streak_controls=streak,
        worst_depth_at_end_mm=final['worst_depth_mm'],worst_lateral_at_end_mm=final['worst_align_dist_mm'],
        valid_geometry_frames=len(volumes),unknown_geometry_frames=len(geometry)-len(volumes),
        reference_overlap_above_tol_frames=sum(v>measured.TOLERANCE_MM3 for v in volumes),
        peak_reference_overlap_mm3=max(volumes) if volumes else None,
        peak_hub_net_force_N=max(hub),peak_leg_net_force_N=max(leg),hub_force_magnitude_integral_Ns=math.fsum(hub)/200,
        first_nonzero_hub_force_sample=next((k for k,v in enumerate(hub,1) if v>0),None),
        axial_advance_controls_91_110_mm=late,late_stall_flag=not final['native_success'] and late<1.)


def verify_prefix(old_run,new_run,new_frames,new_actions,new_raw):
    old_frames=[r for r in rows(old_run/'rollout.jsonl') if r.get('event')=='frame']
    old_actions=rows(old_run/'filter_actions.jsonl');old_raw=measured.physics_rows(old_run)
    require(len(old_frames)==101 and len(old_actions)==100,'Original100-control source coverage differs')
    fields=('observation','joint_positions','tcp_pose_p_qwxyz','wheel_pose_p_qwxyz','hub_pose_p_qwxyz','leg_pose_p_qwxyz')
    maximum=0.
    for k in range(101):
        for field in fields:
            require(measured.numeric_equal(old_frames[k][field],new_frames[k][field],2e-6),
                'First100-control state prefix differs: '+field)
        for field in ('native_success','is_grasped'):
            require(old_frames[k][field] is new_frames[k][field],'First100-control flag prefix differs')
    for previous,current in zip(old_actions,new_actions[:100]):
        require(previous['control']==current['control'] and previous['phase']==current['phase']
            and previous['decision']==current['decision'],'First100-control decision prefix differs')
        for field in ('executed_action','ppo_proposal','runtime_features_90'):
            require(measured.numeric_equal(previous[field],current[field],2e-6),
                'First100-control action/history prefix differs: '+field)
    old_targets=rows(old_run/'learned_action_targets.jsonl')
    new_targets=rows(new_run/'learned_action_targets.jsonl')
    require(len(old_targets)==100 and len(new_targets)==HORIZON,'Target-prefix record coverage differs')
    for previous,current in zip(old_targets,new_targets[:100]):
        for field in ('control','primary_method','proposer','component_checkpoint_sha256','training_dataset_sha256',
            'source_training_index_sha256','neural_input_dimension','wrapper_input_dimension','residual_clipped',
            'current_proposal_used_by_neural_model','ground_truth_used_by_neural_model'):
            require(previous[field]==current[field],'First100 target metadata differs: '+field)
        for field in ('feature84','current_proposal6','pre_clip_target6','bounded_target6','residual6','reconstructed_candidate6'):
            require(measured.numeric_equal(previous[field],current[field],2e-6),'First100 target numerical prefix differs: '+field)
    for a,b in zip(old_raw,new_raw[:1000]):
        require(all(abs(x-y)<=2e-6 for x,y in zip(a[:21],b[:21])),'First1000 physics pose samples differ')
        require(all(abs(x-y)<=.001 for x,y in zip(a[21:],b[21:])),'First1000 force samples differ')
        maximum=max(maximum,max(abs(x-y) for x,y in zip(a[:21],b[:21])))
    return dict(checked_prefix_controls=100,matched_first100_controls=True,
        maximum_raw_pose_component_difference=maximum,pose_component_atol=2e-6,force_component_atol_N=.001)


def verify_run(root,source,case,method,metric,protocol):
    proposer='PPO' if method==METHODS[0] else 'CFM'
    run=root/'cases'/case/'rollouts'/method;old_run=source/'cases'/case/'rollouts'/method
    config=read(run/'run_config.json');old_config=read(old_run/'run_config.json')
    for key in ('controller','primary_method','proposer','proposal_policy','proposal_checkpoint_sha256',
        'action_target_method_version','learned_component_checkpoint_sha256','action_target_checkpoint_sha256',
        'learned_component_training_dataset_sha256','learned_component_selected_epoch','learned_neural_input_dimension',
        'learned_wrapper_input_dimension','learned_output_dimension','learned_current_proposal_in_neural_input',
        'runtime_filter_config','runtime_screen_parameters','training_mean_pose_sha256','fixed_grasp_tcp_p_qwxyz',
        'progress_guard_spec','action_target_adapter_spec'):
        require(config[key]==old_config[key],'Frozen model or numerical controller differs: '+key)
    require(config['control_horizon']==HORIZON,'New horizon metadata differs')
    require(config['horizon_sensitivity_version']==VERSION,'New horizon version differs')
    require(config['actor_input_mode']=='native_TCP' and config['privileged_wheel_pose_used'] is False
        and config['extra_actor_observations'] is False and config['runtime_decision_ground_truth_access'] is False
        and config['native_success_used_for_control_or_stopping'] is False
        and config['actual_wheel_pose_used_for_control'] is False and config['contact_force_used_for_control'] is False,
        'Runtime input isolation differs')
    require(config['terminal_hold_spec']==old_config['terminal_hold_spec']
        and config['terminal_hold_spec']['control_budget']==100
        and config['effective_terminal_control_budget']==HORIZON
        and config['original_terminal_spec_control_budget']==100,
        'Terminal controller changed beyond declared effective horizon metadata')
    evaluation=read(run/'evaluation_summary.json')
    require(evaluation['status']=='complete' and evaluation['verification']['passed'] is True
        and not evaluation['errors'] and evaluation['controls_completed']==HORIZON
        and evaluation['physics_samples']==HORIZON*10 and evaluation['completed_episodes']==1,
        'Incomplete110-control rollout')
    frames=[r for r in rows(run/'rollout.jsonl') if r.get('event')=='frame']
    actions,actors,trace,controls=(rows(run/name) for name in
        ('filter_actions.jsonl','actor_inputs.jsonl','action_state_trace.jsonl','measurements/evaluation/controls.jsonl'))
    measured.compare_reset_snapshots(read(old_run/'reset_snapshot.json'),read(run/'reset_snapshot.json'))
    if proposer=='CFM':
        require(config['CFM_sampler_spec']==old_config['CFM_sampler_spec']
            and config['CFM_normalization_sha256']==old_config['CFM_normalization_sha256'],
            'Frozen CFM sampler or normalization changed')
        samples=rows(run/'cfm_actor_inputs.jsonl')
        binding=verify_actor_execution(frames,actions,actors,samples,trace,controls,cfm_backup.METHODS[1])
        old_samples=rows(old_run/'cfm_actor_inputs.jsonl')
        require(all(a['noise_seed']==b['noise_seed'] and a['initial_noise7']==b['initial_noise7']
            for a,b in zip(samples[:100],old_samples)),'CFM first100 sampling noise differs')
    else:binding=verify_ppo_execution(frames,actions,actors,trace,controls,config)
    target=verify_target_records(rows(run/'learned_action_targets.jsonl'),actions,method)
    require(target['target_evaluations']==HORIZON,'Incomplete110-target coverage')
    bridge=read(run/'runtime_bridge_summary.json')
    require(bridge['learned_action_target_evaluations']==HORIZON
        and bridge['PPO_actor_forward_calls']==(HORIZON if proposer=='PPO' else 0)
        and bridge['CFM_actor_forward_calls']==(HORIZON if proposer=='CFM' else 0)
        and bridge['legacy_PPO_forward_calls']==0
        and bridge['residual_clipped_before_reconstruction'] is False,
        'Actual proposal and target evaluation counts differ')
    for action in actions:
        estimate=action['runtime_grasp_estimate']
        require(estimate['grasp_p_qwxyz']==cfm_backup.MEAN7 and estimate['estimator_kind']=='training_mean'
            and estimate['pose_model_used_for_control'] is False and estimate['ground_truth_used_for_estimation'] is False
            and estimate['pose_features84']==action['runtime_features_90'][:84], 'Fixed runtime estimation differs')
        selected=action['selected_check']
        if selected.get('passed') is True:
            require(selected.get('geometry_status',selected.get('status'))=='clear'
                and selected.get('unknown_geometry_states',0)==0,'Selected action lacks a known-clear saved check')
        else:
            require(action['fallback_not_guaranteed_safe'] is True and all(abs(v)<=1e-12 for v in action['executed_arm']),
                'Unresolved candidate lacks an explicit fallback')
    terminal=verify_terminal_log(actions,config)
    guard=far_backup.verify_far_admission(actions,frames,config['runtime_fixture_world_p_qwxyz'])
    raw=physics_rows(run);geometry=rows(run/'reference_geometry.jsonl');fixture=config['runtime_fixture_world_p_qwxyz']
    for k,frame in enumerate(frames):
        if k:
            for j,name in enumerate(('wheel','hub','leg')):
                require(frame[name+'_pose_p_qwxyz']==list(raw[k*10-1][j*7:j*7+7]),'Actor pose differs from raw110-control physics')
        native=measured.independent_native_state(frame['wheel_pose_p_qwxyz'],fixture)
        require(abs(native['worst_depth_mm']-frame['worst_depth_mm'])<=.0002
            and abs(native['worst_align_dist_mm']-frame['worst_align_dist_mm'])<=.0002
            and native['native_success'] is frame['native_success'],'Native insertion predicate differs')
    result=independent_metrics(frames,raw,geometry,fixture)
    for key,value in result.items():measured.close(metric[key],value,key)
    accepted=bool(result['native_success_at_end'] and not result['reference_overlap_above_tol_frames']
        and not result['unknown_geometry_frames'] and not result['late_stall_flag'])
    zero=result['peak_hub_net_force_N']==result['peak_leg_net_force_N']==0.
    retained=bool(accepted and result['final_is_grasped'] and not result['grasp_loss_controls'] and zero)
    sampled_success=False if not result['native_success_at_end'] or result['reference_overlap_above_tol_frames'] else (
        None if result['unknown_geometry_frames'] else True)
    require(metric['native_success_without_sampled_overlap'] is sampled_success
        and metric['task_failure_at_budget'] is (not result['native_success_at_end'])
        and metric['task_acceptance_passed'] is accepted and metric['zero_measured_contact_force'] is zero
        and metric['insertion_with_retained_grip_and_zero_measured_contact'] is retained
        and metric['force_damage_limit_N'] is None,'Combined110-control acceptance differs')
    measured.close(metric['changed_arm_controls'],binding['changed_arm_controls'],'changed controls')
    measured.close(metric['terminal_entry_control'],terminal['terminal_entry_control'],'terminal entry')
    measured.close(metric['terminal_hold_controls'],len(terminal['terminal_controls']),'terminal hold count')
    prefix=verify_prefix(old_run,run,frames,actions,raw)
    at100=measured.independent_metrics(frames[:101],raw[:1000],geometry[:1001],fixture)
    require(metric['original100_native_success_at_end'] is frames[100]['native_success']
        and metric['control_horizon']==HORIZON,'Reported original100 checkpoint differs')
    measured.close(metric['original100_worst_depth_at_end_mm'],frames[100]['worst_depth_mm'],'original100 depth')
    original_metric=read(source/'action_target_closed_loop_comparison.json')['cases'][case]['methods'][method]
    for key,value in at100.items():measured.close(original_metric[key],value,'preserved100/'+key)
    return dict(metrics_at110=result,metrics_at100=at100,target=target,terminal=terminal,guard=guard,prefix=prefix,
        original100_outcome_preserved=True)


def verify(root,expected):
    root=Path(root).absolute();listed=cfm_backup.verify_snapshot(root,INDEX,expected);root=root.resolve()
    source=root/'source_closed_loop';source_report=original.verify(source,SOURCE_SHA)
    require(source_report['files_verified']==1851,'Original four-rollout evidence coverage differs')
    protocol=read(root/'protocol.json');summary=read(root/'action_target_horizon_comparison.json')
    require(summary['status']=='complete' and summary['recording_valid'] is True and summary['completed_rollouts']==4
        and summary['horizon_sensitivity_version']==VERSION and summary['source_closed_loop_snapshot_sha256']==SOURCE_SHA
        and summary['control_horizon']==HORIZON and summary['original_control_horizon']==100
        and summary['recorded_target_evaluations']==440
        and summary['all_runtime_input_checks_passed'] is True
        and summary['models_changed'] is False and summary['admission_rule_changed'] is False
        and summary['all_prefix_comparisons_passed'] is True and summary['primary100_control_results_retained'] is True
        and summary['new_training_runs']==0 and summary['reserved_test_rollouts_executed']==0
        and summary['source_unchanged'] is True and summary['video_generated'] is False,
        'Horizon sensitivity identity or scope differs')
    require(protocol['horizon_sensitivity_version']==VERSION and protocol['control_horizon']==HORIZON
        and protocol['original_control_horizon']==100 and protocol['source_closed_loop_snapshot_sha256']==SOURCE_SHA
        and protocol['action_target_checkpoint_sha256']==COMPONENT_SHA
        and protocol['action_target_dataset_sha256']==DATASET_SHA,'Horizon protocol source/model identity differs')
    for name in ('runtime_filter.py','phase_aware_controller.py','estimated_pose_controller.py','terminal_hold_controller.py',
        'geometry_screen.py','fixed_mean_calibration.py','runtime_grasp_estimator.py','far_progress_controller.py',
        'target_model.py','action_target_adapter.py','cfm_model.py','cfm_actor_adapter.py'):
        require(digest(root/'sources'/name)==digest(source/'sources'/name),'Frozen controller or model code changed: '+name)
    original_summary=read(source/'action_target_closed_loop_comparison.json');outcomes={}
    for case in CASES:
        data=summary['cases'][case]
        require(set(data['methods'])==set(METHODS)
            and data['original100_control_results']==original_summary['cases'][case]['methods'],
            'Original100-control outcome or four-method coverage changed')
        outcomes[case]={m:verify_run(root,source,case,m,data['methods'][m],protocol) for m in METHODS}
    table=list(csv.DictReader((root/'paired_metrics.csv').open(newline='')))
    require(len(table)==4 and {(r['case'],r['method']) for r in table}=={(c,m) for c in CASES for m in METHODS},
        '110-control paired metric table coverage differs')
    for row in table:
        metric=summary['cases'][row['case']]['methods'][row['method']]
        for key,value in row.items():
            if key in ('case','method'):continue
            require(key in metric,'Unbound110-control CSV field: '+key);expected_value=metric[key]
            if expected_value is None:require(value=='','CSV unknown differs')
            elif type(expected_value) is bool:require(value==str(expected_value),'CSV Boolean differs')
            elif type(expected_value) in (int,float):measured.close(float(value),expected_value,'CSV/'+key)
            else:require(value==str(expected_value),'CSV text differs')
    accepted=all(summary['cases'][c]['methods'][m]['insertion_with_retained_grip_and_zero_measured_contact'] for c in CASES for m in METHODS)
    require(summary['development_acceptance_at110_passed'] is accepted,'Combined110-control acceptance differs')
    return dict(status='verified',verified_utc=datetime.now(timezone.utc).isoformat(),directory=str(root),
        files_verified=len(listed),snapshot_sha256=expected,source100_files_verified=1851,
        new_rollouts=4,control_horizon=HORIZON,original_control_horizon=100,
        physics_samples_per_rollout=1100,geometry_states_per_rollout=1101,force_integral_sample_period_s=.005,
        target_evaluations_verified=440,first100_prefixes_independently_verified=True,
        primary100_control_results_retained=True,new_outcomes=outcomes,
        development_acceptance_at110_passed=accepted,models_changed=False,new_training_runs=0,
        reserved_initial_states_read=False,video_generated=False,
        scope='One fixed110-control development sensitivity. Original100-control failures remain reported. No inference, physics, CAD or safety guarantee is supplied by this verifier.')


def presentation_copy(root,output,report):
    root=Path(root).resolve();output=Path(output).absolute()
    require(not output.exists() and not output.is_relative_to(root) and not root.is_relative_to(output),'Choose fresh external presentation directory')
    output.mkdir(parents=True)
    for name in ('action_target_horizon_comparison.json','paired_metrics.csv','protocol.json'):
        shutil.copy2(root/name,output/name)
    for case in CASES:
        target=output/'cases'/case;target.mkdir(parents=True)
        shutil.copy2(root/'cases'/case/'curves.csv',target/'curves.csv')
    (output/'PRESENTATION_README_EN.txt').write_text(
        'One fixed110-control horizon sensitivity of the unchanged action-target component and filter. '
        'Always show the original100-control outcomes separately. Same initial states and first100 command/pose histories are verified. '
        'Any later comparison must give all methods the same declared budget. This folder includes numerical data only; no new motion video.\n',encoding='ascii')
    copied={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}
    (output/'presentation_sources.json').write_text(json.dumps(dict(source_verified_directory=str(root),
        source_index_sha256=report['snapshot_sha256'],files_sha256=copied),indent=2)+'\n',encoding='ascii')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--expected-manifest-sha256',required=True)
    parser.add_argument('--presentation-dir',type=Path)
    args=parser.parse_args();report=verify(args.root,args.expected_manifest_sha256)
    if args.presentation_dir:
        presentation_copy(args.root,args.presentation_dir,report);report['presentation_directory']=str(args.presentation_dir)
    print('MAC_ACTION_TARGET_HORIZON_BACKUP_OK '+json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()

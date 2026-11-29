#!/usr/bin/env python3
"""Verify saved final paired110-control trials using only the standard library.

This checks frozen provenance, causal execution records and independently
recomputed measurements. No tensor loading, NN, physics, CAD or network runs.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import saved_measurement_checks as measured
import verify_action_target_horizon as horizon
import verify_cfm_closed_loop as cfm_backup
import verify_far_progress_guard as far_backup

VERSION='action_target_final_110_control_v1'
SOURCE_SHA='19b41a8fd4a30bea9ce46356741e750a30837c678e5fb43254143b67bdacbfcf'
INDEX='action_target_final_files.sha256'
METHODS=('PPO_only','PPO_classical_filter','PPO_learned_filter',
    'CFM_only','CFM_classical_filter','CFM_learned_filter')
HORIZON=110
COMPONENT_SHA=horizon.COMPONENT_SHA
DATASET_SHA=horizon.DATASET_SHA
require,digest,read,rows=measured.require,measured.digest,measured.read,measured.rows


def role(method):
    require(method in METHODS,'Unknown final method')
    return method.split('_',1)[0],('none' if method.endswith('_only') else
        'learned' if '_learned_' in method else 'classical')


def condition_key(condition):
    return tuple(float(v) for name in ('mount_pose','wheel_offset_seat_mm','wheel_rotvec_seat_deg') for v in condition[name])


def validate_plan(plan):
    raw=plan['conditions']
    require(isinstance(raw,list) and len(raw)==4,'Final plan requires four explicit conditions')
    conditions={c['id']:c for c in raw}
    require(len(conditions)==4 and list(plan['methods'])==list(METHODS)
        and plan['control_horizon']==HORIZON,'Final plan matrix or budget differs')
    values=[]
    for case,c in conditions.items():
        require(c['id']==case and c['split'] in ('test','test_reserved'),'Final plan does not identify test-only cases')
        require(len(c['mount_pose'])==6 and len(c['wheel_offset_seat_mm'])==3
            and len(c['wheel_rotvec_seat_deg'])==3,'Final condition dimensions differ')
        values.append(condition_key(c))
        require(all(math.isfinite(v) for v in values[-1]),'Nonfinite final condition')
        off=c['wheel_offset_seat_mm'];rot=c['wheel_rotvec_seat_deg']
        require(math.hypot(*off[:2])<=6.+1e-12 and abs(off[2])<=4.+1e-12
            and math.sqrt(sum(v*v for v in rot))<=3.+1e-12,'Final condition exceeds the validated reset bounds')
    require(len(set(values))==4,'Final initial conditions are duplicated')
    historical={condition_key(c) for c in plan['historical_reset_conditions']}
    require(len(historical)==14 and not historical.intersection(values),
        'Final conditions duplicate exposed historical starts')
    return conditions


def verify_target_records(records,actions,method):
    """Explicitly bind final labels, then reuse the numeric residual algebra."""
    proposer,variant=role(method)
    require(variant=='learned' and len(records)==len(actions)==HORIZON,
        'Only learned variants may contain110 target evaluations')
    require(all(r['primary_method']==method and r['proposer']==proposer for r in records),
        'Final learned target labels differ from the executed method')
    numeric_alias='PPO_action_target' if proposer=='PPO' else 'CFM_action_target'
    numeric_records=[dict(r,primary_method=numeric_alias) for r in records]
    return horizon.verify_target_records(numeric_records,actions,numeric_alias)


def verify_mode(actions,targets,method,bridge):
    proposer,variant=role(method)
    require(len(actions)==HORIZON and [a['control'] for a in actions]==list(range(1,HORIZON+1)),
        'Final decision coverage differs')
    require(bridge['PPO_actor_forward_calls']==(HORIZON if proposer=='PPO' else 0)
        and bridge['CFM_actor_forward_calls']==(HORIZON if proposer=='CFM' else 0)
        and bridge['legacy_PPO_forward_calls']==0,'Final proposal inference counts differ')
    expected=HORIZON if variant=='learned' else 0
    require(bridge['learned_model_evaluations']==expected,'Learned model evaluated in the wrong variant')
    if variant=='learned':return verify_target_records(targets,actions,method)
    require(not targets and all(a['learned_residual_arm'] is None for a in actions),
        'Classical or unfiltered method used a learned residual')
    require(all('learned_candidate' not in a.get('candidate_checks',{}) for a in actions),
        'A nonlearned method considered a learned action target')
    if variant=='none':
        require(all(a['executed_action']==a['ppo_proposal'] and a['candidate_checks']=={}
            and a['selected_check'] is None for a in actions),'Unfiltered policy action was altered or checked')
    return dict(target_evaluations=0,learned_component_used=False)


def metric_acceptance(metric):
    accepted=bool(metric['native_success_at_end'] and metric['reference_overlap_above_tol_frames']==0
        and metric['unknown_geometry_frames']==0 and not metric['late_stall_flag'])
    zero=metric['peak_hub_net_force_N']==metric['peak_leg_net_force_N']==0.
    retained=bool(accepted and metric['final_is_grasped'] and not metric['grasp_loss_controls'] and zero)
    sampled=False if not metric['native_success_at_end'] or metric['reference_overlap_above_tol_frames'] else (
        None if metric['unknown_geometry_frames'] else True)
    return accepted,zero,retained,sampled


def aggregate_metrics(cases):
    result={}
    for method in METHODS:
        values=[data['methods'][method] for data in cases.values()]
        result[method]=dict(trials=len(values),native_success_count=sum(v['native_success_at_end'] for v in values),
            sampled_collision_free_success_count=sum(metric_acceptance(v)[0] for v in values),
            zero_net_contact_grip_success_count=sum(metric_acceptance(v)[2] for v in values),
            penetration_rollouts=sum(v['reference_overlap_above_tol_frames']>0 for v in values),
            unknown_geometry_rollouts=sum(v['unknown_geometry_frames']>0 for v in values),
            late_stall_rollouts=sum(v['late_stall_flag'] for v in values),
            peak_hub_net_force_N=max(v['peak_hub_net_force_N'] for v in values),
            peak_leg_net_force_N=max(v['peak_leg_net_force_N'] for v in values))
    return result


def verify_run(root,case,method,metric,protocol,frozen):
    proposer,variant=role(method)
    run=root/'cases'/case/'rollouts'/method;config=read(run/'run_config.json')
    require(config['primary_method']==method and config['controller']==method
        and config['proposal_policy']==config['proposer']==proposer
        and config['final_method_version']==VERSION and config['control_horizon']==HORIZON,
        'Final method or horizon identity differs')
    require(config['proposal_checkpoint_sha256']==(cfm_backup.PPO_SHA if proposer=='PPO' else cfm_backup.CFM_SHA),
        'Frozen proposal policy checkpoint differs')
    condition=protocol['conditions'][case]
    require(config['training_condition']==condition and config['reset_mode']=='explicit_mount_pose'
        and config['reset_override_options']=={'mount_pose':condition['mount_pose']},'Final reset condition binding differs')
    require(config['actor_input_mode']=='native_TCP' and config['privileged_wheel_pose_used'] is False
        and config['extra_actor_observations'] is False and config['runtime_decision_ground_truth_access'] is False
        and config['native_success_used_for_control_or_stopping'] is False
        and config['actual_wheel_pose_used_for_control'] is False and config['contact_force_used_for_control'] is False,
        'Final method used undeclared runtime information')
    require(config['final_freeze_snapshot_sha256']==protocol['freeze_snapshot_sha256'],
        'Executed method is not bound to the pre-run freeze')
    require(config['runtime_filter_active'] is (variant!='none')
        and config['learned_component_used_for_control'] is (variant=='learned'), 'Final filter/component activation differs')
    if variant!='none':
        require(config['training_mean_pose_sha256']==cfm_backup.MEAN_SHA
            and config['fixed_grasp_tcp_p_qwxyz']==cfm_backup.MEAN7
            and config['runtime_filter_config']==protocol['controller_config']
            and config['progress_guard_spec']==protocol['progress_guard_spec']
            and config['terminal_hold_spec']==protocol['terminal_hold_spec']
            and config['effective_terminal_control_budget']==HORIZON,'Frozen filtered method differs')
    if variant=='learned':
        require(config['learned_component_checkpoint_sha256']==COMPONENT_SHA
            and config['learned_component_training_dataset_sha256']==DATASET_SHA
            and config['learned_component_selected_epoch']==520 and config['learned_neural_input_dimension']==84
            and config['learned_current_proposal_in_neural_input'] is False,'Frozen learned action component differs')
    summary=read(run/'evaluation_summary.json')
    require(summary['status']=='complete' and summary['verification']['passed'] is True and not summary['errors']
        and summary['controls_completed']==HORIZON and summary['physics_samples']==HORIZON*10
        and summary['completed_episodes']==1,'Incomplete final rollout')
    frames=[r for r in rows(run/'rollout.jsonl') if r.get('event')=='frame']
    actions,actors,trace,controls=(rows(run/name) for name in
        ('filter_actions.jsonl','actor_inputs.jsonl','action_state_trace.jsonl','measurements/evaluation/controls.jsonl'))
    targets=rows(run/'learned_action_targets.jsonl') if (run/'learned_action_targets.jsonl').is_file() else []
    if proposer=='PPO':binding=horizon.verify_ppo_execution(frames,actions,actors,trace,controls,config)
    else:
        draws=rows(run/'cfm_actor_inputs.jsonl')
        binding=horizon.verify_actor_execution(frames,actions,actors,draws,trace,controls,method)
    bridge=read(run/'runtime_bridge_summary.json');target=verify_mode(actions,targets,method,bridge)
    fixture=config['runtime_fixture_world_p_qwxyz']
    require(measured.numeric_equal(fixture,protocol['fixtures'][case],.000001),'Runtime fixture calibration differs')
    if variant!='none':
        for action in actions:
            estimate=action['runtime_grasp_estimate']
            require(estimate['grasp_p_qwxyz']==cfm_backup.MEAN7
                and estimate['estimator_kind']=='training_mean'
                and estimate['pose_model_used_for_control'] is False
                and estimate['ground_truth_used_for_estimation'] is False
                and estimate['pose_features84']==action['runtime_features_90'][:84],
                'Final runtime fixed calibration or causal pose features differ')
            selected=action['selected_check']
            if selected.get('passed') is True:
                require(selected.get('geometry_status',selected.get('status'))=='clear'
                    and selected.get('unknown_geometry_states',0)==0,'Selected action lacks a known-clear saved check')
            else:
                require(action['fallback_not_guaranteed_safe'] is True and all(abs(v)<=1e-12 for v in action['executed_arm']),
                    'Unresolved action lacks an explicit stationary fallback')
        terminal=horizon.verify_terminal_log(actions,config)
        guard=far_backup.verify_far_admission(actions,frames,fixture)
    else:terminal=dict(terminal_entry_control=None,terminal_controls=[]);guard=dict(tested_far_approach_learned_controls=[])
    raw=horizon.physics_rows(run);geometry=rows(run/'reference_geometry.jsonl')
    resets=rows(run/'measurements/evaluation/resets.jsonl')
    require(len(resets)==1,'Final rollout reset coverage differs')
    reset=measured.flattened(resets[0]['poses_p_qwxyz'])
    for k,frame in enumerate(frames):
        for j,name in enumerate(('wheel','hub','leg')):
            source=reset[j*7:j*7+7] if k==0 else list(raw[k*10-1][j*7:j*7+7])
            require(measured.numeric_equal(frame[name+'_pose_p_qwxyz'],source,2e-6 if k==0 else 0.),
                'Evaluation pose does not bind the measured physics')
        native=measured.independent_native_state(frame['wheel_pose_p_qwxyz'],fixture)
        require(abs(native['worst_depth_mm']-frame['worst_depth_mm'])<=.0002
            and abs(native['worst_align_dist_mm']-frame['worst_align_dist_mm'])<=.0002
            and native['native_success'] is frame['native_success'],'Native insertion predicate differs')
    measured_result=horizon.independent_metrics(frames,raw,geometry,fixture)
    for key,value in measured_result.items():measured.close(metric[key],value,key)
    accepted,zero,retained,sampled=metric_acceptance(measured_result)
    require(metric['task_acceptance_passed'] is accepted and metric['zero_measured_contact_force'] is zero
        and metric['insertion_with_retained_grip_and_zero_measured_contact'] is retained
        and metric['native_success_without_sampled_overlap'] is sampled
        and metric['task_failure_at_budget'] is (not measured_result['native_success_at_end'])
        and metric['force_damage_limit_N'] is None,'Final task/safety classification differs')
    measured.close(metric['changed_arm_controls'],binding['changed_arm_controls'],'changed arm controls')
    measured.close(metric['terminal_entry_control'],terminal['terminal_entry_control'],'terminal entry')
    measured.close(metric['terminal_hold_controls'],len(terminal['terminal_controls']),'terminal hold count')
    return dict(measurements=measured_result,target=target,
        phase_guard_evaluations=len(guard['tested_far_approach_learned_controls']),
        terminal_entry_control=terminal['terminal_entry_control'],control_horizon=HORIZON,
        actual_runtime_input_and_execution_bound=True)


def verify_freeze_contents(root,source,freeze_root):
    """Bind the concrete frozen copies to the accepted sources, not labels alone."""
    training=source/'source_closed_loop/source_action_target_training'
    cfm=source/'source_closed_loop/source_far_guard/source_cfm_development/source_cfm_start'
    baseline=source/'source_closed_loop/source_far_guard/source_ppo_terminal'
    for name,sha in (('PPO.pt',cfm_backup.PPO_SHA),('CFM.pt',cfm_backup.CFM_SHA),('action_target.pt',COMPONENT_SHA)):
        require(digest(freeze_root/'models'/name)==sha,'Frozen checkpoint bytes differ: '+name)
    for source_path,target in ((training/'training/normalization.json','normalization/action_target_normalization.json'),
        (cfm/'training/normalization.json','normalization/CFM_normalization.json'),
        (baseline/'runtime_calibration.json','calibration/runtime_calibration.json'),
        (baseline/'training_mean_calibration.json','calibration/training_mean_calibration.json')):
        require(digest(source_path)==digest(freeze_root/target),'Frozen normalization or calibration bytes differ: '+target)
    for item in (freeze_root/'sources').iterdir():
        require(item.is_file() and digest(item)==digest(root/'sources'/item.name),
            'Executed source differs from its pre-run frozen copy: '+item.name)
    template=read(freeze_root/'protocol_template.json')
    require(template['control_horizon']==110 and template['fixtures']=={}
        and template['new_training_runs']==0,'Pre-run frozen template already contains test feedback or a changed budget')


def verify(root,expected):
    root=Path(root).absolute();listed=cfm_backup.verify_snapshot(root,INDEX,expected);root=root.resolve()
    source=root/'source_development';source_report=horizon.verify(source,SOURCE_SHA)
    require(source_report['files_verified']==2443 and source_report['development_acceptance_at110_passed'] is True,
        'Accepted development evidence differs')
    protocol=read(root/'protocol.json');summary=read(root/'action_target_final_comparison.json')
    plan=read(root/'final_test_plan.json');conditions=validate_plan(plan)
    historical_path=root/'sources/historical_teacher_plan.json'
    require(digest(historical_path)==plan['original_teacher_plan_sha256']
        and read(historical_path)['conditions']==plan['historical_reset_conditions'],
        'Historical condition novelty check is not bound to the original teacher plan')
    require(protocol['conditions']==conditions and protocol['methods']==list(METHODS),
        'Executed final matrix differs from the prespecified plan')
    require(protocol['final_method_version']==VERSION and protocol['source_development_snapshot_sha256']==SOURCE_SHA
        and protocol['control_horizon']==HORIZON and protocol['action_target_checkpoint_sha256']==COMPONENT_SHA
        and protocol['action_target_dataset_sha256']==DATASET_SHA,'Final protocol identity differs')
    freeze_root=root/'frozen_method';freeze=read(freeze_root/'method_freeze.json')
    freeze_files=cfm_backup.verify_snapshot(freeze_root,'freeze_files.sha256',protocol['freeze_snapshot_sha256'])
    verify_freeze_contents(root,source,freeze_root)
    require(freeze['final_method_version']==VERSION and freeze['control_horizon']==HORIZON
        and freeze['source_development_snapshot_sha256']==SOURCE_SHA
        and freeze['action_target_checkpoint_sha256']==COMPONENT_SHA and freeze['action_target_dataset_sha256']==DATASET_SHA
        and freeze['plan_sha256']==digest(root/'final_test_plan.json')
        and freeze['new_training_runs']==0 and freeze['frozen_before_final_rollouts'] is True,
        'Method/plan freeze differs')
    require(summary['status']=='complete' and summary['recording_valid'] is True
        and summary['final_method_version']==VERSION and summary['control_horizon']==HORIZON
        and summary['completed_rollouts']==summary['planned_rollouts']==24
        and summary['source_development_snapshot_sha256']==SOURCE_SHA
        and summary['freeze_snapshot_sha256']==protocol['freeze_snapshot_sha256']
        and summary['frozen_before_final_rollouts'] is True and summary['new_training_runs']==0
        and summary['models_changed'] is False and summary['admission_rule_changed'] is False
        and summary['source_unchanged'] is True and summary['video_generated'] is False,
        'Final evaluation completion or frozen scope differs')
    for name in ('runtime_filter.py','phase_aware_controller.py','estimated_pose_controller.py','terminal_hold_controller.py',
        'geometry_screen.py','fixed_mean_calibration.py','runtime_grasp_estimator.py','far_progress_controller.py',
        'target_model.py','action_target_adapter.py','cfm_model.py','cfm_actor_adapter.py','horizon_cfm_actor.py',
        'horizon_session.py','training_reset_session.py','heldout_session.py'):
        require(digest(root/'sources'/name)==digest(source/'sources'/name),'Frozen control/model/reset source changed: '+name)
    outcomes={};initial=[];seeds={}
    require(set(summary['cases'])==set(conditions),'Final case coverage differs')
    for case,data in summary['cases'].items():
        require(set(data['methods'])==set(METHODS),'Final method coverage differs')
        outcomes[case]={m:verify_run(root,case,m,data['methods'][m],protocol,freeze) for m in METHODS}
        first=root/'cases'/case/'rollouts'/METHODS[0]
        reset=read(first/'reset_snapshot.json')
        fixture_record=read(root/'cases'/case/'case_fixture.json')
        require(fixture_record['source_control']==fixture_record['source_physics_samples']==0
            and fixture_record['true_object_poses_used'] is False
            and fixture_record['source_fields']==['tcp_pose_p_qwxyz','observation']
            and fixture_record['source_tcp_world_p_qwxyz']==reset['robot_state']['tcp_pose_p_qwxyz']
            and fixture_record['source_native_tcp_in_fixture']==reset['observation'],
            'Final fixture calibration is not bound to the initial observable TCP packet')
        reconstructed_fixture=measured.compose(fixture_record['source_tcp_world_p_qwxyz'],
            measured.inverse(fixture_record['source_native_tcp_in_fixture']))
        require(measured.numeric_equal(reconstructed_fixture,fixture_record['fixture_world_p_qwxyz'],1e-6)
            and measured.numeric_equal(fixture_record['fixture_world_p_qwxyz'],protocol['fixtures'][case],1e-6),
            'Fixture transform differs from its observable reconstruction')
        require(reset['training_condition']==conditions[case],'Measured final reset does not bind the plan')
        initial.append(reset['actor_states']['wheel_pose_p_qwxyz']+reset['robot_state']['qpos'])
        for method in METHODS[1:]:
            run=root/'cases'/case/'rollouts'/method
            measured.compare_reset_snapshots(reset,read(run/'reset_snapshot.json'))
        draws=[rows(root/'cases'/case/'rollouts'/m/'cfm_actor_inputs.jsonl') for m in METHODS if m.startswith('CFM')]
        reference=[(v['noise_seed'],v['initial_noise7']) for v in draws[0]]
        require(all([(v['noise_seed'],v['initial_noise7']) for v in sequence]==reference for sequence in draws[1:]),
            'Paired CFM noise schedule differs across variants')
        seeds[case]=dict(samples=110,schedule_first_seed=reference[0][0],schedule_last_seed=reference[-1][0])
    require(all(not measured.numeric_equal(a,b,2e-6) for i,a in enumerate(initial) for b in initial[i+1:]),
        'The four planned cases produced duplicate physical initial states')
    table=list(csv.DictReader((root/'paired_metrics.csv').open(newline='')))
    require(len(table)==24 and {(r['case'],r['method']) for r in table}=={(c,m) for c in conditions for m in METHODS},
        'Final paired table coverage differs')
    for row in table:
        metric=summary['cases'][row['case']]['methods'][row['method']]
        for key,value in row.items():
            if key in ('case','method'):continue
            require(key in metric,'Unbound final metric column: '+key);expect=metric[key]
            if expect is None:require(value=='','CSV unknown differs')
            elif type(expect) is bool:require(value==str(expect),'CSV Boolean differs')
            elif type(expect) in (int,float):measured.close(float(value),expect,'CSV/'+key)
            else:require(value==str(expect),'CSV text differs')
    aggregates=aggregate_metrics(summary['cases'])
    if 'aggregates_by_method' in summary:require(summary['aggregates_by_method']==aggregates,'Aggregate final counts differ')
    learned_ok=all(metric_acceptance(data['methods'][method])[2] for data in summary['cases'].values()
        for method in METHODS if '_learned_' in method)
    if 'learned_empirical_target_passed' in summary:
        require(summary['learned_empirical_target_passed'] is learned_ok,'Learned final empirical outcome differs')
    return dict(status='verified',verified_utc=datetime.now(timezone.utc).isoformat(),directory=str(root),
        snapshot_sha256=expected,files_verified=len(listed),source_development_files_verified=2443,
        freeze_files_verified=len(freeze_files),frozen_before_final_rollouts=True,
        final_cases=4,methods_per_case=6,rollouts=24,control_horizon=110,
        physics_samples_per_rollout=1100,geometry_states_per_rollout=1101,force_integral_sample_period_s=.005,
        learned_target_evaluations_verified=880,classical_and_unfiltered_target_evaluations=0,
        all_paired_resets_and_distinct_case_initial_states_checked=True,
        native_actor_inputs_and_actual_execution_verified=True,paired_CFM_sampling=seeds,
        aggregates_by_method=aggregates,learned_empirical_target_passed=learned_ok,
        outcomes=outcomes,new_training_runs=0,new_physics_started_by_verifier=False,
        neural_inference_started_by_verifier=False,video_generated=False,
        scope='Frozen final evaluation on four prespecified new reset conditions with equal110-control budgets. Saved trajectories, targets and measured metrics are independently bound; finite recorded CAD checks are not re-executed and do not provide a robust or hardware safety guarantee.')


def presentation_copy(root,output,report):
    root=Path(root).resolve();output=Path(output).absolute()
    require(not output.exists() and not output.is_relative_to(root) and not root.is_relative_to(output),'Choose fresh presentation output outside source evidence')
    output.mkdir(parents=True)
    for name in ('action_target_final_comparison.json','paired_metrics.csv','protocol.json','final_test_plan.json'):
        shutil.copy2(root/name,output/name)
    for case in report['outcomes']:
        target=output/'cases'/case;target.mkdir(parents=True)
        shutil.copy2(root/'cases'/case/'curves.csv',target/'curves.csv')
    (output/'PRESENTATION_README_EN.txt').write_text(
        'Final frozen110-control comparison: PPO and CFM, each unfiltered, classical-filtered and learned-filtered, '
        'on four prespecified new initial conditions. All24 outcomes remain included. '
        'Report native insertion, sampled geometric penetration, actor-pair net force and stalling together. '
        'The classical/learned comparisons share calibration, checks and fallback. '
        'This folder contains numerical records only; motion videos and screenshots must replay these exact final trajectories.\n',encoding='ascii')
    copied={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}
    (output/'presentation_sources.json').write_text(json.dumps(dict(source_verified_directory=str(root),
        source_snapshot_sha256=report['snapshot_sha256'],files_sha256=copied),indent=2)+'\n',encoding='ascii')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--expected-manifest-sha256',required=True)
    parser.add_argument('--presentation-dir',type=Path)
    args=parser.parse_args();report=verify(args.root,args.expected_manifest_sha256)
    if args.presentation_dir:
        presentation_copy(args.root,args.presentation_dir,report);report['presentation_directory']=str(args.presentation_dir)
    print('MAC_ACTION_TARGET_FINAL_BACKUP_OK '+json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()

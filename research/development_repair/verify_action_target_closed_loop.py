#!/usr/bin/env python3
"""Verify four saved action-target development rollouts, using stdlib only.

No neural inference, checkpoint deserialization, physics, training or CAD is run.
The complete saved target/proposal/residual execution path is checked as evidence.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import saved_measurement_checks as measured
import verify_cfm_closed_loop as cfm_backup
import verify_far_progress_guard as far_backup
import verify_action_target_training as training_backup

CASES=('val_combined_neg','val_combined_pos')
METHODS=('PPO_action_target','CFM_action_target')
VERSION='shared_absolute_action_target_closed_loop_v1'
TRAINING_SHA='a2e5061f11362c3427a2c5a3558c8215754b573692e97bd333cff5d45852bc55'
FAR_SHA='a48133b7afee7a3358b14c6f298a4483689ff15179a383aa3ca5b2f2b57e0551'
COMPONENT_SHA='799d0c4e394e6bbb3b5f53d41d9f30232ba8119592bdac22c57d8f62adf380b4'
DATASET_SHA='43852d9a97deb5d08babaa23e7cafd83252db212b6bcf2384d9efae5cbfd9b7a'
INDEX='action_target_closed_loop_files.sha256'
require,digest,read,rows=measured.require,measured.digest,measured.read,measured.rows


def finite_vector(values,size,label):
    require(isinstance(values,list) and len(values)==size and all(type(v) in (float,int)
        and math.isfinite(v) for v in values),'Invalid finite numeric vector: '+label)
    return values


def verify_target_records(records,actions,method):
    """Bind 100 saved neural targets to causal histories and actual residuals."""
    proposer='PPO' if method==METHODS[0] else 'CFM'
    require([r['control'] for r in records]==[a['control'] for a in actions]==list(range(1,101)),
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
    return dict(target_evaluations=100,selected_learned_target_controls=selected,
        residual_coordinates_exceeding_one_controls=exceed_one,maximum_absolute_residual=maximum,
        maximum_reconstruction_error=max_reconstruction_error,residual_clipped=False,
        current_proposal_excluded_from_neural_input=True)


def verify_run(root,case,method,metric,protocol,far_source):
    proposer='PPO' if method==METHODS[0] else 'CFM'
    run=root/'cases'/case/'rollouts'/method;config=read(run/'run_config.json')
    require(config['controller']==config['primary_method']==method and config['proposer']==config['proposal_policy']==proposer
        and config['action_target_method_version']==VERSION
        and config['proposal_checkpoint_sha256']==(cfm_backup.PPO_SHA if proposer=='PPO' else cfm_backup.CFM_SHA)
        and config['learned_component_checkpoint_sha256']==config['action_target_checkpoint_sha256']==COMPONENT_SHA
        and config['learned_component_training_dataset_sha256']==DATASET_SHA
        and config['action_target_training_source_sha256']==TRAINING_SHA
        and config['learned_component_selected_epoch']==520 and config['learned_component_used_for_control'] is True
        and config['learned_neural_input_dimension']==84 and config['learned_wrapper_input_dimension']==90
        and config['learned_output_dimension']==6 and config['learned_current_proposal_in_neural_input'] is False,
        'New policy/component method identity differs')
    require(config['actor_input_mode']=='native_TCP' and config['privileged_wheel_pose_used'] is False
        and config['extra_actor_observations'] is False and config['runtime_decision_ground_truth_access'] is False
        and config['native_success_used_for_control_or_stopping'] is False
        and config['actual_wheel_pose_used_for_control'] is False and config['contact_force_used_for_control'] is False,
        'The runtime component used undeclared execution information')
    require(config['training_mean_pose_sha256']==cfm_backup.MEAN_SHA
        and config['fixed_grasp_tcp_p_qwxyz']==cfm_backup.MEAN7
        and config['runtime_filter_config']==protocol['controller_config']
        and config['terminal_hold_spec']==protocol['terminal_hold_spec']
        and config['progress_guard_spec']==protocol['progress_guard_spec'],
        'Shared calibration, checks, terminal method or approach guard changed')
    adapter=config['action_target_adapter_spec']
    require(adapter==protocol['action_target_adapter_spec'],'Common adapter specification differs')
    require(adapter['wrapper_input_dimension']==90 and adapter['neural_input_dimension']==84
        and adapter['arm_action_dimension']==6 and adapter['residual_clipped'] is False
        and adapter['residual_possible_range']==[-2.,2.],'Explicit target-to-residual adapter contract differs')
    evaluation=read(run/'evaluation_summary.json')
    require(evaluation['status']=='complete' and evaluation['verification']['passed'] is True
        and not evaluation['errors'] and evaluation['controls_completed']==100
        and evaluation['physics_samples']==1000 and evaluation['completed_episodes']==1,
        'Incomplete action-target rollout')
    frames=[r for r in rows(run/'rollout.jsonl') if r.get('event')=='frame']
    actions,actors,trace,controls=(rows(run/name) for name in
        ('filter_actions.jsonl','actor_inputs.jsonl','action_state_trace.jsonl','measurements/evaluation/controls.jsonl'))
    old_method='PPO_far_guard' if proposer=='PPO' else 'CFM_far_guard'
    old_run=far_source/'cases'/case/'rollouts'/old_method
    measured.compare_reset_snapshots(read(old_run/'reset_snapshot.json'),read(run/'reset_snapshot.json'))
    if proposer=='CFM':
        samples=rows(run/'cfm_actor_inputs.jsonl')
        binding=cfm_backup.verify_actor_execution(frames,actions,actors,samples,trace,controls,cfm_backup.METHODS[1])
        old_samples=rows(old_run/'cfm_actor_inputs.jsonl')
        require(all(a['noise_seed']==b['noise_seed'] and a['initial_noise7']==b['initial_noise7']
            for a,b in zip(samples,old_samples)),'Frozen CFM seed/noise schedule differs')
    else:
        binding=far_backup.verify_ppo_execution(frames,actions,actors,trace,controls,config)
    target=verify_target_records(rows(run/'learned_action_targets.jsonl'),actions,method)
    bridge=read(run/'runtime_bridge_summary.json')
    require(bridge['primary_method']==method and bridge['action_target_method_version']==VERSION
        and bridge['learned_component_checkpoint_sha256']==COMPONENT_SHA
        and bridge['learned_action_target_evaluations']==100
        and bridge['residual_clipped_before_reconstruction'] is False
        and bridge['PPO_actor_forward_calls']==(100 if proposer=='PPO' else 0)
        and bridge['CFM_actor_forward_calls']==(100 if proposer=='CFM' else 0)
        and bridge['legacy_PPO_forward_calls']==0,'Actual proposal/target inference role counts differ')
    for action in actions:
        require(action['estimated_pose_method']==('Learned_terminal_hold' if proposer=='PPO' else 'CFM_frozen_filter')
            and action['runtime_method_version']==('training_mean_terminal_active_hold_v1' if proposer=='PPO'
                else 'cfm_frozen_terminal_filter_development_v1'),'Legacy execution-bridge labels differ from their declared meaning')
        estimate=action['runtime_grasp_estimate']
        require(estimate['grasp_p_qwxyz']==cfm_backup.MEAN7 and estimate['estimator_kind']=='training_mean'
            and estimate['pose_model_used_for_control'] is False and estimate['ground_truth_used_for_estimation'] is False
            and estimate['pose_features84']==action['runtime_features_90'][:84],'Fixed runtime calibration contract differs')
        selected=action['selected_check']
        if selected.get('passed') is True:
            require(selected.get('geometry_status',selected.get('status'))=='clear'
                and selected.get('unknown_geometry_states',0)==0,'Executed candidate lacks a known-clear saved final geometry check')
        else:
            require(action['fallback_not_guaranteed_safe'] is True
                and all(abs(v)<=1e-12 for v in action['executed_arm']),'Unresolved/rejected candidate lacks the explicit zero fallback')
    fixture=config['runtime_fixture_world_p_qwxyz']
    guard=far_backup.verify_far_admission(actions,frames,fixture)
    terminal=measured.verify_terminal_log(actions,config)
    result=cfm_backup.verify_metrics(run,frames,metric,fixture)
    for key,value in (('changed_arm_controls',binding['changed_arm_controls']),
        ('approach_progress_guard_evaluations',len(guard['tested_far_approach_learned_controls'])),
        ('approach_progress_guard_rejections',len(guard['rejected_far_approach_learned_controls'])),
        ('terminal_entry_control',terminal['terminal_entry_control']),('terminal_hold_controls',len(terminal['terminal_controls']))):
        measured.close(metric[key],value,key)
    return dict(metrics=result,target=target,guard=guard,terminal=terminal,matched_archived_reset=True,
        exact_old_action_prefix_required=False)


def verify(root,expected):
    root=Path(root).absolute();listed=cfm_backup.verify_snapshot(root,INDEX,expected);root=root.resolve()
    training_source=root/'source_action_target_training';far_source=root/'source_far_guard'
    trained=training_backup.verify(training_source,TRAINING_SHA)
    previous=far_backup.verify(far_source,FAR_SHA)
    require(trained['files_verified']==57 and previous['files_verified']==1271,
        'Pinned training or previous runtime evidence file count differs')
    require(trained['checkpoint_sha256']==COMPONENT_SHA and trained['selected_epoch']==520,
        'Accepted offline model identity differs')
    protocol=read(root/'protocol.json');summary=read(root/'action_target_closed_loop_comparison.json')
    require(summary['status']=='complete' and summary['recording_valid'] is True and summary['completed_rollouts']==4
        and summary['action_target_method_version']==VERSION
        and summary['source_action_target_training_snapshot_sha256']==TRAINING_SHA
        and summary['source_far_guard_snapshot_sha256']==FAR_SHA
        and summary['proposals_changed'] is False and summary['learned_component_changed'] is True
        and summary['models_changed'] is True and summary['admission_rule_changed'] is False
        and summary['all_runtime_input_checks_passed'] is True
        and summary['all_matched_reset_checks_passed'] is True and summary['CFM_reference_noise_matched'] is True
        and summary['recorded_target_evaluations']==400 and summary['old_action_prefix_reproduction_required'] is False
        and summary['action_target_checkpoint_sha256']==COMPONENT_SHA and summary['action_target_dataset_sha256']==DATASET_SHA
        and summary['failures_preserved'] is True and summary['force_damage_limit_N'] is None
        and summary['new_training_runs']==0 and summary['reserved_test_rollouts_executed']==0
        and summary['source_unchanged'] is True and summary['video_generated'] is False
        and summary['independent_test_claim'] is False,'Four-trial method, integrity or development-only scope differs')
    require(protocol['source_action_target_training_snapshot_sha256']==TRAINING_SHA
        and protocol['source_far_guard_snapshot_sha256']==FAR_SHA
        and protocol['action_target_checkpoint_sha256']==COMPONENT_SHA
        and protocol['action_target_dataset_sha256']==protocol['action_target_dataset_snapshot_sha256']==DATASET_SHA,
        'Parent protocol source/component anchors differ')
    for name in ('runtime_filter.py','phase_aware_controller.py','estimated_pose_controller.py',
        'terminal_hold_controller.py','geometry_screen.py','fixed_mean_calibration.py','runtime_grasp_estimator.py','far_progress_controller.py'):
        require(digest(root/'sources'/name)==digest(far_source/'sources'/name),'Existing admission/controller code changed: '+name)
    for name in ('target_model.py','action_target_adapter.py'):
        require(digest(root/'sources'/name)==digest(training_source/'sources'/name),
            'Accepted model/adapter source differs from offline training: '+name)
    outcomes={}
    for case in CASES:
        data=summary['cases'][case]
        require(set(data['methods'])==set(METHODS) and data['matched_reset'] is True
            and data['old_action_prefix_reproduction_required'] is False
            and data['component_changed'] is True and data['independent_test_claim'] is False,
            'Paired case coverage or changed-model comparison scope differs')
        outcomes[case]={method:verify_run(root,case,method,data['methods'][method],protocol,far_source) for method in METHODS}
        runs=[root/'cases'/case/'rollouts'/m for m in METHODS]
        measured.compare_reset_snapshots(read(runs[0]/'reset_snapshot.json'),read(runs[1]/'reset_snapshot.json'))
        configs=[read(p/'run_config.json') for p in runs]
        require(all(configs[0][key]==configs[1][key] for key in
            ('effective_env_kwargs','live_semantics','seeds','sim_freq','control_freq','control_horizon')),
            'Paired native observation or control protocol differs')
        original=read(far_source/'far_progress_guard_comparison.json')['cases'][case]['methods']
        require(data['previous_component_results']==original,'Prior model comparison outcomes were altered')
        archived=read(far_source/'source_cfm_development/cfm_closed_loop_development_comparison.json')['cases'][case]['methods']['CFM_only']
        require(data['reused_unfiltered_CFM']==archived,'Archived unfiltered CFM results were altered')
        # This conditional checks the proposed invariance only when saved inputs are identical.
        first=[rows(p/'learned_action_targets.jsonl')[0] for p in runs]
        same=first[0]['feature84']==first[1]['feature84']
        if same:
            require(first[0]['pre_clip_target6']==first[1]['pre_clip_target6'],
                'Identical causal histories produced proposer-dependent neural targets')
        outcomes[case]['initial_history_comparison']=dict(identical_feature84=same,
            identical_raw_target6=first[0]['pre_clip_target6']==first[1]['pre_clip_target6'])
    table=list(csv.DictReader((root/'paired_metrics.csv').open(newline='')))
    require(len(table)==4 and {(r['case'],r['method']) for r in table}=={(c,m) for c in CASES for m in METHODS},
        'New paired metric CSV coverage differs')
    for row in table:
        metric=summary['cases'][row['case']]['methods'][row['method']]
        for key,value in row.items():
            if key in ('case','method'):continue
            require(key in metric,'Unbound CSV metric: '+key);expected_value=metric[key]
            if expected_value is None:require(value=='','CSV unknown value differs')
            elif type(expected_value) is bool:require(value==str(expected_value),'CSV Boolean differs')
            elif type(expected_value) in (int,float):measured.close(float(value),expected_value,'CSV/'+key)
            else:require(value==str(expected_value),'CSV text differs')
    accepted=all(summary['cases'][c]['methods'][m]['insertion_with_retained_grip_and_zero_measured_contact']
        for c in CASES for m in METHODS)
    require(summary['development_acceptance_passed'] is accepted,'Combined development acceptance summary differs')
    return dict(status='verified',verified_utc=datetime.now(timezone.utc).isoformat(),directory=str(root),
        snapshot_sha256=expected,files_verified=len(listed),source_training_files_verified=57,
        source_previous_runtime_files_verified=1271,new_rollouts=4,controls_per_rollout=100,
        physics_samples_per_rollout=1000,geometry_states_per_rollout=1001,force_integral_sample_period_s=.005,
        action_target_checkpoint_sha256=COMPONENT_SHA,selected_epoch=520,neural_input_dimension=84,
        wrapper_feature_dimension=90,arm_target_dimension=6,original_PPO_and_CFM_policy_weights_unchanged=True,
        target_evaluations_verified=400,unclipped_target_minus_proposal_residuals_verified=True,
        exact_old_action_prefix_reproduction_required=False,matched_reset_and_CFM_noise_checked=True,
        new_outcomes=outcomes,development_acceptance_passed=accepted,video_generated=False,
        training_started_by_verifier=False,policy_inference_started_by_verifier=False,
        new_physics_started_by_verifier=False,reserved_initial_states_read=False,
        scope='Saved four-rollout development outcomes, source/seed/reset binding, target-residual algebra and raw metric arithmetic only. Collision checks are recorded finite nominal predictions, not independently recomputed CAD or a safety guarantee; motion video is not included.')


def presentation_copy(root,output,report):
    root,output=Path(root).resolve(),Path(output).absolute()
    require(not output.exists() and not output.is_relative_to(root) and not root.is_relative_to(output),
        'Choose fresh presentation output outside source evidence')
    output.mkdir(parents=True)
    for name in ('action_target_closed_loop_comparison.json','paired_metrics.csv','protocol.json'):
        shutil.copy2(root/name,output/name)
    for case in CASES:
        for method in METHODS:
            source=root/'cases'/case/'rollouts'/method;target=output/'cases'/case/method;target.mkdir(parents=True)
            for name in ('run_config.json','evaluation_summary.json','runtime_bridge_summary.json','rollout.jsonl',
                'filter_actions.jsonl','learned_action_targets.jsonl','reference_geometry.jsonl'):
                shutil.copy2(source/name,target/name)
    (output/'PRESENTATION_README_EN.txt').write_text(
        'Four development trials use the same frozen 84D-history to absolute-arm6 target model with PPO or CFM proposals. '
        'The explicit adapter subtracts the current proposal after bounding the target; the residual itself is not clipped. '
        'Compare insertion, sampled penetration, net contact force and stalling together. '
        'The new weights change the controller; action-prefix reproduction is not required. Matched resets and CFM noise are checked. '
        'This folder includes saved logs and numerical evidence. No new motion video or independent held-out performance is claimed.\n',encoding='ascii')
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
    print('MAC_ACTION_TARGET_CLOSED_LOOP_BACKUP_OK '+json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()

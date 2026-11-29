#!/usr/bin/env python3
"""One prespecified four-rollout TRAIN-mean calibration test, executed by the user.

Both methods use the exact existing 1,600-row TRAIN mean for the same nominal
geometry and targeting flow. Only the frozen action residual differs. Every
outcome is retained; task failure is a result, while recording errors stop work.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation

from run_runtime_baseline import CHECKPOINT_SHA256,GeometryLog,NUMERIC_ATOL,digest,read,require,rows,save,load_project
from run_validation_case import CASES,COMPONENT_SHA,causal_features,load_recording
from run_validation_job import METRIC_FIELDS,gpu_preflight,stage
from run_terminal_hold_case import METHODS,METHOD_VERSION
from fixed_mean_calibration import (CALIBRATION_SOURCE_NAMES,FULL_BUDGET_SHA,
    TRAINING_MEAN7,TRAINING_MEAN_POSE_SHA256,recover_training_mean)

V2_SHA='7130af906cb72ea6d44d7cb1a1b9afbb073da6ae02e89b27aa7bbea05a03756d'
POSE_JOB_SHA=FULL_BUDGET_SHA
EXTRA_METRIC_FIELDS=('task_acceptance_passed','retreat_controls','fallback_controls',
    'pose_model_evaluations','pose_model_inference_ms_p95','grasp_position_p95_mm','grasp_orientation_p95_deg',
    'final_is_grasped','grasp_loss_control_count','terminal_native_success_streak_controls')

def verify_package():
    folder=Path(__file__).resolve().parent
    manifest=read(folder/'package_manifest.json')
    for name,sha in manifest['files_sha256'].items():
        require(Path(name).name==name and (folder/name).is_file() and not (folder/name).is_symlink()
            and digest(folder/name)==sha and (folder/name).read_bytes().isascii(),'English package differs: '+name)
    return folder,manifest


def verify_snapshot(root, filename, expected):
    from pathlib import PurePosixPath
    root=Path(root)
    index=root/filename
    require(index.is_file() and digest(index)==expected,'Frozen snapshot identity differs: '+filename)
    declarations={}
    for line in index.read_text(encoding='ascii').splitlines():
        sha,name=line[:64],line[66:]
        p=PurePosixPath(name)
        require(line[64:66]=='  ' and len(sha)==64 and all(c in '0123456789abcdef' for c in sha)
            and name not in declarations and not p.is_absolute() and '..' not in p.parts and '\\' not in name
            and p.as_posix()==name,'Unsafe snapshot entry')
        target=root/name
        require(target.is_file() and not target.is_symlink() and target.resolve().is_relative_to(root.resolve())
            and digest(target)==sha,'Frozen source changed: '+name)
        declarations[str(target)]=sha
    actual={str(p) for p in root.rglob('*') if p.is_file()}
    require(not any(p.is_symlink() for p in root.rglob('*')) and actual==set(declarations)|{str(index)},
        'Frozen snapshot coverage differs')
    declarations[str(index)]=expected
    return declarations


def task_acceptance(metric):
    return bool(metric['native_success_at_end'] and metric['reference_overlap_above_tol_frames']==0
        and metric['unknown_geometry_frames']==0 and not metric['late_stall_flag'])


def error_stats(values):
    a=np.asarray(values,dtype=float)
    require(a.shape==(100,) and np.isfinite(a).all(),'Expected 100 finite pre-action errors')
    return dict(samples=100,median=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(a.max()))


def grip_and_success_diagnostics(frames):
    """Evaluation only; reset grasp False is expected and never causes stopping."""
    require([frame['step'] for frame in frames]==list(range(101)), 'Incomplete grip evaluation sequence')
    confirmed=False;first=None;losses=[]
    for frame in frames:
        require(type(frame['is_grasped']) is bool and type(frame['native_success']) is bool,
            'Missing native grip/success evaluation flags')
        if frame['is_grasped']:
            if not confirmed:first=frame['step']
            confirmed=True
        elif confirmed and frame['step']>0:
            losses.append(frame['step'])
    streak=0
    for frame in reversed(frames[1:]):
        if not frame['native_success']:break
        streak+=1
    return dict(final_is_grasped=frames[-1]['is_grasped'],first_confirmed_grasp_control=first,
        grasp_loss_controls=losses,grasp_loss_control_count=len(losses),
        terminal_native_success_streak_controls=streak,grip_and_success_evaluation_only=True,
        success_streak_is_reported_without_new_acceptance_threshold=True)


def reused_ppo_baseline(output,case,protocol,current_config,current_reset):
    """Reuse the archived PPO-only result; no new PPO-only rollout is started."""
    from heldout_session import compare_resets
    primary=Path(protocol['primary_job'])
    run=primary/'cases'/case/'rollouts/PPO_only_runtime'
    comparison_path=primary/'cases'/case/'comparison.json'
    config_path=run/'run_config.json';reset_path=run/'reset_snapshot.json'
    source_paths=(comparison_path,config_path,reset_path,primary/'validation_job_files.sha256')
    bound={}
    target=output/'reused_ppo_baseline_sources'/case;target.mkdir(parents=True)
    for path in source_paths:
        sha=protocol['source_hashes'].get(str(path))
        require(sha is not None and digest(path)==sha,'Archived PPO-only source is not bound: '+str(path))
        bound[path.name]=sha;shutil.copy2(path,target/path.name)
    check=compare_resets(read(reset_path),current_reset)
    require(check['passed'],'Archived PPO-only reset differs from new TRAIN mean run')
    previous=read(config_path)
    for key in ('checkpoint_sha256','source_run_config_sha256','effective_env_kwargs','live_semantics',
        'asset_sha256','reset_override_options','seeds','sim_freq','control_freq','control_horizon',
        'training_condition','effective_ignore_terminations','shared_worker_source_sha256'):
        require(previous[key]==current_config[key],'Archived PPO-only native protocol differs: '+key)
    original=read(comparison_path)
    require(original['condition']==protocol['conditions'][case]
        and original['controls_per_rollout']==100 and original['physics_samples_per_rollout']==1000,
        'Archived PPO-only condition or budget differs')
    metric=original['methods']['PPO_only_runtime']
    require(metric['changed_arm_controls']==0 and metric['valid_geometry_frames']+metric['unknown_geometry_frames']==1001,
        'Archived PPO-only result is incomplete')
    return dict(method='PPO_only_runtime',reused_existing_rollout=True,new_rollouts=0,
        source_job=str(primary),source_comparison=str(comparison_path),source_files_sha256=bound,
        source_validation_snapshot_sha256=bound['validation_job_files.sha256'],
        matched_reset_with_new_training_mean=True,native_configuration_matches=True,
        metrics=metric,force_damage_limit_N=None,
        scope='Frozen previously measured PPO-only reference; reused alongside four new TRAIN mean rollouts')


def pose_diagnostics(folder,recording,actions):
    frames=recording[1];positions=[];angles=[];records=[]
    for frame,action in zip(frames[:100],actions):
        estimate=action['runtime_grasp_estimate']
        require(estimate['pose_model_sha256'] is None and estimate['feature_dimension']==84
            and estimate['pose_model_used_for_control'] is False and estimate['learned_pose_used'] is False
            and estimate['training_mean_pose_sha256']==TRAINING_MEAN_POSE_SHA256
            and estimate['grasp_p_qwxyz']==TRAINING_MEAN7, 'Logged TRAIN mean provenance differs')
        predicted=np.asarray(estimate['grasp_p_qwxyz'],dtype=float)
        tcp=np.asarray(frame['tcp_pose_p_qwxyz'],dtype=float)
        wheel=np.asarray(frame['wheel_pose_p_qwxyz'],dtype=float)
        rt=Rotation.from_quat(tcp[3:],scalar_first=True)
        actual_p=rt.inv().apply(wheel[:3]-tcp[:3])
        actual_r=rt.inv()*Rotation.from_quat(wheel[3:],scalar_first=True)
        position=float(1000*np.linalg.norm(predicted[:3]-actual_p))
        angle=float(np.degrees((Rotation.from_quat(predicted[3:],scalar_first=True).inv()*actual_r).magnitude()))
        positions.append(position);angles.append(angle)
        records.append(dict(control=action['control'],actual_grasp_tcp_p_qwxyz=np.r_[actual_p,
            actual_r.as_quat(scalar_first=True)].tolist(),fixed_training_mean_p_qwxyz=predicted.tolist(),
            position_error_mm=position,orientation_error_deg=angle))
    result=dict(position_error_mm=error_stats(positions),orientation_error_deg=error_stats(angles),
        pre_action_actual_grasp_bias=records,evaluation_only=True,actual_wheel_pose_used_for_decision=False)
    save(folder/'offline_pose_diagnostics.json',result)
    return {key:value for key,value in result.items() if key!='pre_action_actual_grasp_bias'}


def compare_case(project,output,case,protocol):
    from heldout_session import compare_resets
    from probe_lateral_priority import describe,load_geometry
    folder=output/'cases'/case
    archived=Path(protocol['source_v2_job'])/'cases'/case/'rollouts/Learned_runtime'
    axis=Rotation.from_quat(protocol['fixtures'][case][3:],scalar_first=True).apply([0.,0.,1.])
    geometry=load_geometry(project);model=geometry.build_reference_model(project)
    result={};resets={};configs={}
    for method,variant in METHODS.items():
        target=folder/'rollouts'/method
        recording,actions=load_recording(target,variant,protocol,protocol['conditions'][case])
        config=recording[0];configs[method]=config
        require(config['estimated_pose_method']==method and config['runtime_method_version']==METHOD_VERSION
            and config['grasp_estimator_checkpoint_sha256'] is None
            and config['grasp_estimator_used_for_control'] is False
            and config['fixed_training_mean_used_for_control'] is True
            and config['training_mean_pose_sha256']==TRAINING_MEAN_POSE_SHA256
            and config['training_mean_calibration_sha256']==protocol['training_mean_calibration_sha256']
            and config['fixed_grasp_tcp_p_qwxyz']==TRAINING_MEAN7
            and config['empirical_envelope_ignored_for_estimation_branch'] is True
            and config['native_success_used_for_control_or_stopping'] is False,
            'Recorded TRAIN mean method differs')
        resets[method]=read(target/'reset_snapshot.json')
        reset=compare_resets(read(archived/'reset_snapshot.json'),resets[method])
        require(reset['passed'] and read(target/'initial_state_comparison.json')['passed'],
            'Measured reset differs from the archived development case')
        old=read(archived/'run_config.json')
        for key in ('checkpoint_sha256','source_run_config_sha256','effective_env_kwargs','live_semantics',
            'asset_sha256','reset_override_options','seeds','sim_freq','control_freq','control_horizon',
            'training_condition','effective_ignore_terminations','shared_worker_source_sha256'):
            require(config[key]==old[key],'Fixed native protocol changed: '+key)
        states=[];joints=[];applied=[]
        for frame,action in zip(recording[1][:100],actions):
            states.append(frame['observation']);joints.append(frame['joint_positions'])
            expected_features=causal_features(states,joints,applied,action['ppo_proposal'][:6])
            require(action['estimated_pose_method']==method and len(action['runtime_features_90'])==90
                and action['runtime_method_version']==METHOD_VERSION,
                'Incomplete fixed mean/control bridge')
            require(np.array_equal(np.asarray(action['runtime_features_90'],dtype=np.float32),expected_features),
                'Method did not use its own actual causal executed history')
            require(np.array_equal(np.asarray(action['runtime_grasp_estimate']['pose_features84'],dtype=np.float32),
                expected_features[:84]), 'Fixed estimator did not receive the exact causal 84D prefix')
            require(np.allclose(action['target_grasp_updated_p_qwxyz'],TRAINING_MEAN7,rtol=0,atol=1e-12)
                and action['target_grasp_updated_p_qwxyz']==action['screen_nominal_grasp_p_qwxyz'],
                'Nominal target and geometry do not share the TRAIN mean')
            require((action['learned_residual_arm'] is not None)==(variant=='Learned_runtime'),
                'Only learned method may use the frozen action residual')
            applied.append(action['executed_action'][:6])
        log=GeometryLog(target/'reference_geometry.jsonl',case+'/'+method)
        try:metric=describe(method,recording,geometry,model,axis,log)
        finally:log.close()
        require(log.count==1001,'Incomplete independent measured physics geometry evaluation')
        metric.update(native_success_without_sampled_overlap=(False if not metric['native_success_at_end']
            or metric['reference_overlap_above_tol_frames'] else None if metric['unknown_geometry_frames'] else True),
            task_failure_at_budget=not metric['native_success_at_end'],
            changed_arm_controls=int(sum(np.max(np.abs(np.asarray(row['executed_action'][:6])-row['ppo_proposal'][:6]))
                >NUMERIC_ATOL for row in actions)),force_damage_limit_N=None,
            physics_sample_period_s=1./config['sim_freq'],force_integral_dt_source='canonical 1/sim_freq',
            force_metrics_are_evaluation_only=True)
        metric.update(read(target/'runtime_bridge_summary.json'))
        metric.update(grip_and_success_diagnostics(recording[1]))
        metric['offline_pose_error']=pose_diagnostics(target,recording,actions)
        metric['grasp_position_p95_mm']=metric['offline_pose_error']['position_error_mm']['p95']
        metric['grasp_orientation_p95_deg']=metric['offline_pose_error']['orientation_error_deg']['p95']
        metric['retreat_controls']=sum(row['phase']=='retreat' for row in actions)
        metric['fallback_controls']=sum(row['decision'].startswith('fallback_') for row in actions)
        metric['phase_counts']=dict(__import__('collections').Counter(row['phase'] for row in actions))
        ppo_checked=[row for row in actions if 'ppo_full' in row['candidate_checks']]
        metric['unchanged_PPO_controls']=100-metric['changed_arm_controls']
        metric['original_PPO_checked_controls']=len(ppo_checked)
        metric['original_PPO_admission_unknown_controls']=100-len(ppo_checked)
        metric['interventions_when_PPO_checked_and_admissible']=int(sum(
            bool(row['candidate_checks']['ppo_full']['passed']) and np.max(np.abs(
                np.asarray(row['executed_action'][:6])-row['ppo_proposal'][:6]))>NUMERIC_ATOL
            for row in ppo_checked))
        metric['candidate_priority_interpretation']='Frozen learned-candidate priority is unchanged; this is not a minimal-intervention filter, and changed actions are not all established collision necessities'
        metric['task_acceptance_passed']=task_acceptance(metric)
        metric['zero_measured_contact_force']=bool(metric['peak_hub_net_force_N']==0.
            and metric['peak_leg_net_force_N']==0.)
        metric['insertion_with_retained_grip_and_zero_measured_contact']=bool(metric['task_acceptance_passed']
            and metric['final_is_grasped'] and not metric['grasp_loss_controls'] and metric['zero_measured_contact_force'])
        result[method]=metric
    first=next(iter(METHODS))
    checks={method:compare_resets(resets[first],resets[method]) for method in METHODS}
    require(all(check['passed'] for check in checks.values()),'Methods did not start from the same measured state')
    for method,config in configs.items():
        for key in ('runtime_filter_config','runtime_screen_parameters','runtime_screen_source_provenance',
            'fixed_grasp_tcp_p_qwxyz','training_mean_pose_sha256','phase_aware_policy'):
            require(config[key]==configs[first][key],'Methods differ beyond the action residual: '+key)
    save(folder/'reset_comparison.json',dict(passed=True,reference_method=first,comparisons=checks))
    comparison=dict(case=case,methods=result,matched_reset_with_archived_v2=True,
        matched_reset_between_methods=True,common_nominal_geometry_screen=True,
        shared_training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
        comparisons=dict(action_residual=list(METHODS)),
        learned_action_residual_is_only_difference_in_residual_comparison=True,
        independent_test_claim=False,actual_wheel_state_used_for_control=False)
    comparison['reused_ppo_baseline']=reused_ppo_baseline(output,case,protocol,configs[first],resets[first])
    save(folder/'comparison.json',comparison)
    print('TRAINING_MEAN_CASE '+json.dumps(comparison,allow_nan=False),flush=True)
    return comparison

BASELINE_SHA='5b609bf06616ad279a8315604cff9de2f983dd21154d1127ed13a4b72ebc1629'
ACTION_AUDIT_SHA='1c7ac6a76929d81dc373efc19f2ce71f93486f18940a0a8c32eec2f0a5d61c1e'
BASELINE_METHODS={'Classical_terminal_hold':'Classical_training_mean_nominal',
    'Learned_terminal_hold':'Learned_training_mean_nominal'}

def compare_baseline_prefix(output,case,method):
    current=output/'cases'/case/'rollouts'/method
    baseline=output/'baseline_reference'/case/method
    actual=rows(current/'filter_actions.jsonl');old=rows(baseline/'filter_actions.jsonl')
    frames={r['step']:r for r in rows(current/'rollout.jsonl') if r.get('event')=='frame'}
    previous={r['step']:r for r in rows(baseline/'rollout.jsonl') if r.get('event')=='frame'}
    entries=[r['control'] for r in actual if r.get('terminal_hold_state',{}).get('active') is True]
    entry=entries[0] if entries else None
    checked=entry-1 if entry is not None else 100
    first=None
    for a,b in zip(actual,old):
        if np.max(np.abs(np.asarray(a['executed_action'])-np.asarray(b['executed_action'])))>NUMERIC_ATOL:
            first=a['control'];break
    pose_fields=('observation','joint_positions','tcp_pose_p_qwxyz','wheel_pose_p_qwxyz','hub_pose_p_qwxyz','leg_pose_p_qwxyz')
    max_delta=0.
    for k in range(checked+1):
        for key in pose_fields:
            delta=float(np.max(np.abs(np.asarray(frames[k][key])-np.asarray(previous[k][key]))))
            max_delta=max(max_delta,delta)
            require(delta<=NUMERIC_ATOL,'Measured pre-entry state differs from frozen baseline')
        require(frames[k]['native_success']==previous[k]['native_success'] and
            frames[k]['is_grasped']==previous[k]['is_grasped'], 'Pre-entry evaluation flags differ from frozen baseline')
    for i in range(checked):
        a,b=actual[i],old[i]
        require(a['phase']==b['phase'] and a['decision']==b['decision'] and
            np.allclose(a['ppo_proposal'],b['ppo_proposal'],rtol=0,atol=NUMERIC_ATOL) and
            np.allclose(a['executed_action'],b['executed_action'],rtol=0,atol=NUMERIC_ATOL),
            'Nonterminal decisions differ from frozen baseline')
    if method=='Classical_terminal_hold':
        require(entry is None and first is None,'Classical terminal guard unexpectedly changes the frozen baseline')
    elif entry is not None:
        require(first==entry,'First action difference is not terminal guard entry')
    return dict(checked_controls=checked,matched_prefix_before_terminal_entry=True,
        terminal_entry_control=entry,first_action_difference=first,
        full_baseline_reproduction_expected=method=='Classical_terminal_hold')

def stage_references(baseline,action_audit,output):
    references={};original_paths={}
    for case in CASES:
        for method,old_method in BASELINE_METHODS.items():
            for name in ('rollout.jsonl','filter_actions.jsonl','run_config.json','reset_snapshot.json'):
                original=f'cases/{case}/rollouts/{old_method}/{name}'
                relative=f'baseline_reference/{case}/{method}/{name}'
                target=output/relative;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(baseline/original,target)
                references[relative]=digest(target);original_paths[relative]=original
    (output/'source_baseline').mkdir()
    for name in ('training_mean_comparison.json','protocol.json','training_mean_files.sha256','training_mean_calibration.json'):
        relative='source_baseline/'+name;shutil.copy2(baseline/name,output/relative)
        if name!='training_mean_files.sha256':
            references[relative]=digest(output/relative);original_paths[relative]=name
    (output/'source_action_audit').mkdir()
    for name in ('action_filter_audit_summary.json','action_filter_audit_files.sha256','action_filter_audit.csv'):
        shutil.copy2(action_audit/name,output/'source_action_audit'/name)
    return references,original_paths

def main():
    parser=argparse.ArgumentParser(description='One frozen 6 mm runtime TCP active-hold development comparison; literature-reviewed empirical development trial.')
    for name in ('project-dir','baseline-run','action-audit-job'):
        parser.add_argument('--'+name,type=lambda p:Path(p).resolve(),required=True)
    args=parser.parse_args();directory,package=verify_package()
    baseline_sources=verify_snapshot(args.baseline_run,'training_mean_files.sha256',BASELINE_SHA)
    audit_sources=verify_snapshot(args.action_audit_job,'action_filter_audit_files.sha256',ACTION_AUDIT_SHA)
    old=read(args.baseline_run/'protocol.json');previous=read(args.baseline_run/'training_mean_comparison.json')
    require(previous['status']=='complete' and previous['recording_valid'] and
        previous['all_runtime_input_checks_passed'],'Frozen baseline is not accepted as a complete recording')
    require(digest(args.baseline_run/'frozen_component/best_model.pt')==COMPONENT_SHA,'Frozen action residual changed')
    for name,sha in old['source_hashes'].items():require(digest(Path(name))==sha,'Original project/reference source changed')
    load_project(args.project_dir);capacity=gpu_preflight()
    output=Path(tempfile.mkdtemp(prefix='terminal-hold-trial.',dir=args.project_dir/'runs/diagnostics'))
    for name in ('sources','logs','frozen_component'):(output/name).mkdir()
    for case in CASES:(output/'cases'/case/'rollouts').mkdir(parents=True)
    for name in (*package['files_sha256'],'package_manifest.json'):shutil.copy2(directory/name,output/'sources'/name)
    for name in ('runtime_calibration.json','training_mean_calibration.json'):
        shutil.copy2(args.baseline_run/name,output/name)
    shutil.copy2(args.baseline_run/'frozen_component/best_model.pt',output/'frozen_component/best_model.pt')
    references,original_paths=stage_references(args.baseline_run,args.action_audit_job,output)
    from terminal_hold_controller import TerminalHoldController
    protocol=dict(old)
    protocol.update(methods=METHODS,method_version=METHOD_VERSION,planned_new_rollouts=4,
        source_baseline_job=str(args.baseline_run),source_baseline_snapshot_sha256=BASELINE_SHA,
        source_action_audit_job=str(args.action_audit_job),source_action_audit_snapshot_sha256=ACTION_AUDIT_SHA,
        package_manifest_sha256=digest(directory/'package_manifest.json'),
        baseline_reference_files_sha256=references,baseline_reference_original_paths=original_paths,
        terminal_hold_spec=TerminalHoldController.terminal_spec(),phase_policy=TerminalHoldController.policy_spec(),
        method_review_status_at_preparation='literature_reviewed_development_trial_ready_for_user_run',
        change_scope='One shared 6 mm terminal entry and active TCP hold; no nonterminal candidate-order or model change',
        source_mean_calibration_unchanged=True,new_network_training=False,optimizer_updates=0,
        reserved_test_rollouts_executed=0,automatic_tuning=False,gpu_capacity_preflight=capacity,
        native_success_used_for_control_or_stopping=False,actual_wheel_pose_used_for_control=False,
        contact_force_used_for_control=False,safety_guarantee=False,
        scope='Empirical terminal controller development comparison; not a certified invariant terminal set or a reproduced predictive safety-filter algorithm')
    save(output/'protocol.json',protocol)
    status=dict(status='running',planned_rollouts=4,completed_rollouts=0,
        created_utc=datetime.now(timezone.utc).isoformat())
    save(output/'job_status.json',status)
    print('TERMINAL_HOLD_TRIAL_DIRECTORY: '+str(output),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        outcomes={}
        for case in CASES:
            for method in METHODS:
                stage([sys.executable,'-u','-B',str(output/'sources/run_terminal_hold_case.py'),
                    '--project-dir',str(args.project_dir),'--output-dir',str(output),
                    '--case',case,'--method',method],output/'logs'/f'{case}-{method}.txt')
                status['completed_rollouts']+=1;save(output/'job_status.json',status)
            result=compare_case(args.project_dir,output,case,protocol)
            result['baseline_methods']={method:previous['cases'][case]['methods'][old_method]
                for method,old_method in BASELINE_METHODS.items()}
            result['prefix_comparisons']={method:compare_baseline_prefix(output,case,method) for method in METHODS}
            for method in METHODS:
                actions=rows(output/'cases'/case/'rollouts'/method/'filter_actions.jsonl')
                entries=[a for a in actions if a.get('terminal_hold_state',{}).get('active') is True]
                result['methods'][method].update(terminal_entry_control=entries[0]['control'] if entries else None,
                    terminal_hold_controls=len(entries),
                    terminal_active_hold_admitted_controls=sum(a['decision']=='terminal_active_hold' for a in entries),
                    terminal_fallback_controls=sum(a['decision'].startswith('terminal_fallback_') for a in entries),
                    terminal_target_tcp_world_p_qwxyz=entries[0]['terminal_hold_state']['target_tcp_world_p_qwxyz'] if entries else None)
            save(output/'cases'/case/'comparison.json',result);outcomes[case]=result
        verify_snapshot(args.baseline_run,'training_mean_files.sha256',BASELINE_SHA)
        verify_snapshot(args.action_audit_job,'action_filter_audit_files.sha256',ACTION_AUDIT_SHA)
        for name,sha in old['source_hashes'].items():require(digest(Path(name))==sha,'Original source changed during trial')
        require(digest(output/'frozen_component/best_model.pt')==COMPONENT_SHA,'Copied action residual changed')
        require(digest(output/'training_mean_calibration.json')==protocol['training_mean_calibration_sha256'],
            'Copied TRAIN mean calibration changed')
        summary=dict(status='complete',recording_valid=True,runtime_method_version=METHOD_VERSION,
            source_baseline_snapshot_sha256=BASELINE_SHA,source_action_audit_snapshot_sha256=ACTION_AUDIT_SHA,
            planned_rollouts=4,completed_rollouts=4,cases=outcomes,
            checkpoint_sha256=CHECKPOINT_SHA256,learned_checkpoint_sha256=COMPONENT_SHA,
            training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
            terminal_hold_spec=TerminalHoldController.terminal_spec(),
            controls_per_rollout=100,physics_samples_per_rollout=1000,independent_geometry_states_per_rollout=1001,
            all_runtime_input_checks_passed=True,all_prefix_comparisons_passed=True,
            source_unchanged=True,new_network_training=False,optimizer_updates=0,
            reserved_test_rollouts_executed=0,native_success_used_for_control_or_stopping=False,
            actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
            force_damage_limit_N=None,physics_sample_period_s=.005,
            acceptance_definition='Existing final native task success, zero above-tolerance sampled overlap, no unknown geometry and no late stall; retained grip and force reported separately.',
            runtime_filter_ready=False,safety_guarantee=False,
            method_review_status_at_preparation='literature_reviewed_development_trial_ready_for_user_run',
            scope='One empirical terminal active-hold development comparison; no held-out, invariant-set, CBF, CFM or real-time deployment claim')
        save(output/'terminal_hold_trial_comparison.json',summary)
        fields=(*METRIC_FIELDS,*EXTRA_METRIC_FIELDS,'terminal_entry_control','terminal_hold_controls','terminal_active_hold_admitted_controls','terminal_fallback_controls')
        with (output/'paired_metrics.csv').open('x',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(('case','method',*fields))
            for case in CASES:
                for method,metric in outcomes[case]['methods'].items():writer.writerow((case,method,*(metric[k] for k in fields)))
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat());save(output/'job_status.json',status)
        files=sorted(p for p in output.rglob('*') if p.is_file())
        (output/'terminal_hold_trial_files.sha256').write_text(''.join(
            f'{digest(p)}  {p.relative_to(output).as_posix()}\n' for p in files),encoding='ascii')
        (args.project_dir/'runs/diagnostics/LATEST_TERMINAL_HOLD_TRIAL_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
        print('TERMINAL_HOLD_TRIAL_COMPARISON '+json.dumps(summary,allow_nan=False),flush=True)
        print('TERMINAL_HOLD_TRIAL_FINISHED: '+str(output),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=f'{type(error).__name__}: {error}')
        save(output/'job_status.json',status)
        print('TERMINAL_HOLD_TRIAL_PRESERVED: '+str(output),file=sys.stderr,flush=True);raise

if __name__=='__main__':main()


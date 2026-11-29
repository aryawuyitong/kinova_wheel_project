#!/usr/bin/env python3
"""One fixed 110-control development sensitivity; retain original 100 failures."""
from __future__ import annotations
import argparse
from collections import Counter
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
from audit_far_guard import verify_source
from freeze_method import digest,freeze_index,read,require,save
from run_runtime_baseline import GeometryLog,NUMERIC_ATOL,load_project,rows
from run_validation_case import CASES
from run_validation_job import gpu_preflight,stage
from run_action_target_case import METHODS,COMPONENT_SHA,DATASET_SHA,METHOD_VERSION
from horizon_recording_checks import load_recording
from horizon_metrics import describe_horizon

HORIZON=110
VERSION='action_target_110_control_horizon_v1'
SOURCE_SHA='1f08f047d2050ca9fba41661d8736cb2aed7b96a69852de35afe9a054e2279b9'
INDEX='action_target_horizon_files.sha256'


def verify_package():
    folder=Path(__file__).resolve().parent;manifest=read(folder/'package_manifest.json')
    for name,sha in manifest['files_sha256'].items():
        require(Path(name).name==name and digest(folder/name)==sha
            and (folder/name).read_bytes().isascii(),'Horizon package source changed: '+name)
    return folder,manifest


def grip(frames):
    require([f['step'] for f in frames]==list(range(HORIZON+1)),'Incomplete horizon grasp sequence')
    first=None;losses=[];streak=0
    for f in frames:
        require(type(f['is_grasped']) is bool and type(f['native_success']) is bool,'Missing evaluation flags')
        if f['is_grasped'] and first is None:first=f['step']
        elif not f['is_grasped'] and first is not None:losses.append(f['step'])
    for f in reversed(frames[1:]):
        if not f['native_success']:break
        streak+=1
    return dict(final_is_grasped=frames[-1]['is_grasped'],first_confirmed_grasp_control=first,
        grasp_loss_controls=losses,grasp_loss_control_count=len(losses),
        terminal_native_success_streak_controls=streak,grip_and_success_evaluation_only=True)


def near(a,b,label,tolerance=2e-6):
    left,right=np.asarray(a),np.asarray(b)
    require(left.shape==right.shape and np.isfinite(left).all() and np.isfinite(right).all()
        and np.allclose(left,right,rtol=0,atol=tolerance),'100-control physical prefix differs: '+label)


def prefix_check(source,run,recording,actions):
    oldframes=[f for f in rows(source/'rollout.jsonl') if f.get('event')=='frame']
    oldactions=rows(source/'filter_actions.jsonl')
    oldtargets=rows(source/'learned_action_targets.jsonl');targets=rows(run/'learned_action_targets.jsonl')
    fields=('observation','joint_positions','robot_pose_p_qwxyz','tcp_pose_p_qwxyz',
        'wheel_pose_p_qwxyz','hub_pose_p_qwxyz','leg_pose_p_qwxyz','worst_depth_mm','worst_align_dist_mm')
    for i,(old,new) in enumerate(zip(oldframes,recording[1])):
        require(old['step']==new['step']==i,'Prefix frame order differs')
        for key in fields:near(old[key],new[key],f'frame{i}/{key}')
        for key in ('native_success','is_grasped'):require(old[key] is new[key],'Prefix evaluation flag differs: '+key)
    for i,(old,new) in enumerate(zip(oldactions,actions)):
        for key in ('decision','phase'):require(old[key]==new[key],'Prefix decision differs: '+key)
        for key in ('ppo_proposal','executed_action','runtime_features_90','learned_residual_arm'):
            near(old[key],new[key],f'action{i+1}/{key}')
        for key in ('feature84','current_proposal6','pre_clip_target6','bounded_target6','residual6'):
            near(oldtargets[i][key],targets[i][key],f'target{i+1}/{key}')
    raw=[];folder=source/'measurements/evaluation';manifest=read(folder/'manifest.json')
    for entry in manifest['chunks']:raw.append(np.load(folder/entry['file'],allow_pickle=False)[:,0,:])
    raw=np.concatenate(raw)
    near(raw[:,:21],recording[2][:1000,:21],'1000 object-pose samples')
    near(raw[:,21:],recording[2][:1000,21:],'1000 force samples',tolerance=.001)
    return dict(passed=True,checked_controls=100,checked_control_states=101,checked_physics_samples=1000,
        component_atol=2e-6,force_component_atol_N=.001,
        excluded_budget_flags=['done','native_truncated'],
        exclusion_reason='Episode horizon is the sole declared change; physical actions, observations and measurements must reproduce')


def compare_case(project,output,case,protocol):
    from heldout_session import compare_resets
    from probe_lateral_priority import load_geometry
    geometry=load_geometry(project);model=geometry.build_reference_model(project)
    fixture=protocol['fixtures'][case];axis=Rotation.from_quat(fixture[3:],scalar_first=True).apply([0.,0.,1.])
    oldsummary=read(output/'source_closed_loop/action_target_closed_loop_comparison.json')
    metrics={};prefixes={};resets={};curves=[]
    for method in METHODS:
        run=output/'cases'/case/'rollouts'/method
        recording,actions=load_recording(run,method,protocol,protocol['conditions'][case])
        original=output/'source_closed_loop/cases'/case/'rollouts'/method
        resets[method]=read(run/'reset_snapshot.json')
        require(compare_resets(read(original/'reset_snapshot.json'),resets[method])['passed'],'Archived reset differs')
        prefixes[method]=prefix_check(original,run,recording,actions)
        config,frames,raw,_=recording
        require(config['horizon_sensitivity_version']==VERSION and config['control_horizon']==HORIZON,
            'Child horizon metadata differs')
        if method==METHODS[1]:
            draws=rows(run/'cfm_actor_inputs.jsonl');old=rows(original/'cfm_actor_inputs.jsonl')
            require(len(draws)==HORIZON and all(d['noise_seed']==785000+k for k,d in enumerate(draws,1))
                and all(a['initial_noise7']==b['initial_noise7'] for a,b in zip(draws,old)),
                'CFM sampling schedule changed')
        log=GeometryLog(run/'reference_geometry.jsonl',case+'/'+method)
        try:metric=describe_horizon(method,recording,geometry,model,axis,log)
        finally:log.close()
        require(log.count==1101,'Incomplete horizon geometry coverage')
        metric.update(read(run/'runtime_bridge_summary.json'));metric.update(grip(frames))
        metric.update(control_horizon=HORIZON,original100_native_success_at_end=frames[100]['native_success'],
            original100_worst_depth_at_end_mm=frames[100]['worst_depth_mm'],
            changed_arm_controls=int(sum(np.max(np.abs(np.asarray(a['executed_action'][:6])-a['ppo_proposal'][:6]))>NUMERIC_ATOL for a in actions)),
            physics_sample_period_s=.005,force_damage_limit_N=None,force_metrics_are_evaluation_only=True,
            native_success_without_sampled_overlap=(False if not metric['native_success_at_end']
                or metric['reference_overlap_above_tol_frames'] else None if metric['unknown_geometry_frames'] else True),
            task_failure_at_budget=not metric['native_success_at_end'])
        metric['task_acceptance_passed']=bool(metric['native_success_at_end'] and
            metric['reference_overlap_above_tol_frames']==0 and metric['unknown_geometry_frames']==0 and not metric['late_stall_flag'])
        metric['zero_measured_contact_force']=metric['peak_hub_net_force_N']==metric['peak_leg_net_force_N']==0.
        metric['insertion_with_retained_grip_and_zero_measured_contact']=bool(metric['task_acceptance_passed']
            and metric['final_is_grasped'] and not metric['grasp_loss_controls'] and metric['zero_measured_contact_force'])
        metric['phase_counts']=dict(Counter(a['phase'] for a in actions))
        metric['retreat_controls']=sum(a['phase']=='retreat' for a in actions)
        terminal=[a for a in actions if isinstance(a.get('terminal_hold_state'),dict) and a['terminal_hold_state']['active']]
        metric['terminal_entry_control']=terminal[0]['control'] if terminal else None
        metric['terminal_hold_controls']=len(terminal)
        metrics[method]=metric
        for k,f in enumerate(frames):
            curves.append(dict(case=case,method=method,control=k,axial_error_mm=f['worst_depth_mm'],
                lateral_error_mm=f['worst_align_dist_mm'],native_success=f['native_success'],is_grasped=f['is_grasped'],
                hub_force_control_peak_N=None if k==0 else float(np.linalg.norm(raw[(k-1)*10:k*10,21:24],axis=1).max()),
                decision='initial' if k==0 else actions[k-1]['decision']))
    pair=compare_resets(resets[METHODS[0]],resets[METHODS[1]]);require(pair['passed'],'Paired reset differs')
    result=dict(case=case,methods=metrics,prefix_comparisons=prefixes,matched_reset=True,reset_comparison=pair,
        original100_control_results=oldsummary['cases'][case]['methods'],
        independent_test_claim=False,horizon_sensitivity_only=True)
    save(output/'cases'/case/'comparison.json',result)
    with (output/'cases'/case/'curves.csv').open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=lambda p:Path(p).resolve(),required=True)
    p.add_argument('--closed-loop-job',type=lambda p:Path(p).resolve())
    args=p.parse_args();project=args.project_dir;diag=project/'runs/diagnostics'
    source=args.closed_loop_job or diag/'action-target-closed-loop._jxdqa4a'
    require(source.is_relative_to(diag),'Use the verified project development archive')
    package,manifest=verify_package()
    require(verify_source(source,'action_target_closed_loop_files.sha256',SOURCE_SHA)==1851,'Original closed-loop archive differs')
    for name in ('runtime_filter.py','phase_aware_controller.py','estimated_pose_controller.py',
        'terminal_hold_controller.py','far_progress_controller.py','geometry_screen.py','fixed_mean_calibration.py',
        'runtime_grasp_estimator.py','target_model.py','action_target_adapter.py','cfm_model.py',
        'cfm_actor_adapter.py','training_reset_session.py','heldout_session.py'):
        require(digest(package/name)==digest(source/'sources'/name),'Frozen control or model helper changed: '+name)
    output=Path(tempfile.mkdtemp(prefix='action-target-horizon.',dir=diag))
    (output/'sources').mkdir();(output/'logs').mkdir()
    for name in (*manifest['files_sha256'],'package_manifest.json'):shutil.copy2(package/name,output/'sources'/name)
    status=dict(status='staging',completed_rollouts=0,created_utc=datetime.now(timezone.utc).isoformat())
    save(output/'job_status.json',status);print('ACTION_TARGET_HORIZON_DIRECTORY: '+str(output),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        shutil.copytree(source,output/'source_closed_loop')
        require(verify_source(output/'source_closed_loop','action_target_closed_loop_files.sha256',SOURCE_SHA)==1851,'Staged source differs')
        load_project(project);capacity=gpu_preflight()
        protocol=read(source/'protocol.json')
        protocol.update(horizon_sensitivity_version=VERSION,control_horizon=HORIZON,original_control_horizon=100,
            controls_per_rollout=HORIZON,physics_samples_per_rollout=HORIZON*10,
            learned_component_changed=False,proposals_changed=False,
            source_closed_loop_snapshot_sha256=SOURCE_SHA,primary100_control_results_retained=True,
            effective_terminal_control_budget=HORIZON,terminal_hold_behavior_changed=False,
            native_success_criterion_changed=False,models_changed=False,admission_rule_changed=False,
            new_training_runs=0,reserved_test_rollouts_executed=0,planned_new_rollouts=4,
            gpu_capacity_preflight=capacity,horizon_budget_flags_only_prefix_exclusions=['done','native_truncated'],
            future_final_comparison_requires_equal_horizon_for_all_methods=True)
        save(output/'protocol.json',protocol);status['status']='running';save(output/'job_status.json',status)
        outcomes={}
        for case in CASES:
            (output/'cases'/case/'rollouts').mkdir(parents=True)
            for method in METHODS:
                stage([sys.executable,'-u','-B',str(output/'sources/run_horizon_case.py'),
                    '--project-dir',str(project),'--output-dir',str(output),'--case',case,'--method',method],
                    output/'logs'/f'{case}-{method}.txt')
                status['completed_rollouts']+=1;save(output/'job_status.json',status)
            outcomes[case]=compare_case(project,output,case,protocol)
        require(verify_source(source,'action_target_closed_loop_files.sha256',SOURCE_SHA)==1851,'Source changed')
        require(verify_source(output/'source_closed_loop','action_target_closed_loop_files.sha256',SOURCE_SHA)==1851,'Staged source changed')
        verify_package()
        accepted=all(outcomes[c]['methods'][m]['insertion_with_retained_grip_and_zero_measured_contact'] for c in CASES for m in METHODS)
        summary=dict(status='complete',recording_valid=True,horizon_sensitivity_version=VERSION,
            source_closed_loop_snapshot_sha256=SOURCE_SHA,control_horizon=HORIZON,original_control_horizon=100,
            cases=outcomes,completed_rollouts=4,recorded_target_evaluations=440,models_changed=False,
            admission_rule_changed=False,all_prefix_comparisons_passed=True,all_runtime_input_checks_passed=True,
            primary100_control_results_retained=True,development_acceptance_at110_passed=bool(accepted),
            new_training_runs=0,reserved_test_rollouts_executed=0,source_unchanged=True,video_generated=False,
            independent_test_claim=False,force_damage_limit_N=None,
            scope='One prespecified 110-control horizon sensitivity with unchanged control behavior and retained original100 failures; any later comparison must use the same horizon for all methods.')
        save(output/'action_target_horizon_comparison.json',summary)
        fields=('control_horizon','original100_native_success_at_end','original100_worst_depth_at_end_mm',
            'native_success_at_end','first_native_success_control','worst_depth_at_end_mm','worst_lateral_at_end_mm',
            'reference_overlap_above_tol_frames','peak_reference_overlap_mm3','valid_geometry_frames','unknown_geometry_frames',
            'peak_hub_net_force_N','peak_leg_net_force_N','hub_force_magnitude_integral_Ns','late_stall_flag',
            'axial_advance_controls_91_110_mm','changed_arm_controls','final_is_grasped','grasp_loss_control_count',
            'terminal_native_success_streak_controls','retreat_controls','terminal_entry_control','terminal_hold_controls')
        with (output/'paired_metrics.csv').open('x',newline='') as stream:
            w=csv.writer(stream);w.writerow(('case','method',*fields))
            for case in CASES:
                for method,v in outcomes[case]['methods'].items():w.writerow((case,method,*(v[k] for k in fields)))
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat());save(output/'job_status.json',status)
        snapshot=freeze_index(output,INDEX)
        (diag/'LATEST_ACTION_TARGET_HORIZON_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
        print('ACTION_TARGET_HORIZON_COMPARISON '+json.dumps(summary,allow_nan=False),flush=True)
        print('ACTION_TARGET_HORIZON_SNAPSHOT: '+snapshot,flush=True)
        print('ACTION_TARGET_HORIZON_FINISHED: '+str(output),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=f'{type(error).__name__}: {error}')
        save(output/'job_status.json',status);print('ACTION_TARGET_HORIZON_PRESERVED: '+str(output),file=sys.stderr,flush=True);raise


if __name__=='__main__':main()

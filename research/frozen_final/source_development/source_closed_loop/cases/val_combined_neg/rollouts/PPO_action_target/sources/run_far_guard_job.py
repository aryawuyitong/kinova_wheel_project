#!/usr/bin/env python3
"""Audit one approach-progress repair, then run four user-started development cases."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from audit_far_guard import run_audit, verify_source, PPO_TERMINAL_SHA, CFM_DEVELOPMENT_SHA
from freeze_method import digest, freeze_index, read, require, save
from run_runtime_baseline import GeometryLog, NUMERIC_ATOL, load_project, rows
from run_validation_case import CASES, load_recording
from run_validation_job import METRIC_FIELDS, gpu_preflight, stage
from run_training_mean_job import grip_and_success_diagnostics, pose_diagnostics, task_acceptance
from cfm_recording_checks import load_cfm_recording
from run_cfm_closed_loop_job import verify_frozen_sources
from far_progress_controller import FarProgressController, GUARD_VERSION

METHODS = ('PPO_far_guard', 'CFM_far_guard')

def verify_package():
    folder = Path(__file__).resolve().parent
    manifest = read(folder/'package_manifest.json')
    for name, sha in manifest['files_sha256'].items():
        require(Path(name).name == name and digest(folder/name) == sha
            and (folder/name).read_bytes().isascii(), 'Far-progress package changed: '+name)
    return folder, manifest

def reference_run(output, case, method):
    if method == METHODS[0]:
        return output/'source_ppo_terminal/cases'/case/'rollouts/Learned_terminal_hold'
    return output/'source_cfm_development/cases'/case/'rollouts/CFM_frozen_filter'

def compare_prefix(output, case, method, audit):
    current = output/'cases'/case/'rollouts'/method
    reference = reference_run(output, case, method)
    actual, old = rows(current/'filter_actions.jsonl'), rows(reference/'filter_actions.jsonl')
    frames = [r for r in rows(current/'rollout.jsonl') if r.get('event') == 'frame']
    previous = [r for r in rows(reference/'rollout.jsonl') if r.get('event') == 'frame']
    proposer = 'PPO' if method == METHODS[0] else 'CFM'
    expected = audit['cases'][proposer][case]['first_old_action_would_change_control']
    checked = 100 if expected is None else expected-1
    first = next((a['control'] for a,b in zip(actual,old)
        if np.max(np.abs(np.asarray(a['executed_action'])-b['executed_action'])) > NUMERIC_ATOL), None)
    require(first == expected, 'First changed action differs from the saved-state repair audit')
    maximum = 0.
    for k in range(checked+1):
        for key in ('observation','joint_positions','tcp_pose_p_qwxyz',
                    'wheel_pose_p_qwxyz','hub_pose_p_qwxyz','leg_pose_p_qwxyz'):
            delta = float(np.max(np.abs(np.asarray(frames[k][key])-previous[k][key])))
            maximum = max(maximum, delta)
            require(delta <= NUMERIC_ATOL, 'Measured prefix differs from the archived reference: '+key)
        require(frames[k]['native_success'] == previous[k]['native_success']
            and frames[k]['is_grasped'] == previous[k]['is_grasped'], 'Prefix evaluation flags differ')
    for a,b in zip(actual[:checked],old[:checked]):
        require(a['decision'] == b['decision'] and a['phase'] == b['phase']
            and np.allclose(a['ppo_proposal'],b['ppo_proposal'],rtol=0,atol=NUMERIC_ATOL),
            'Prefix decisions or proposal policy differ')
    return dict(checked_controls=checked,matched_prefix=True,first_changed_control=first,
        expected_first_changed_control=expected,max_prefix_state_component_difference=maximum,
        reference_proposer=proposer,full_PPO_reproduction=(method == METHODS[0] and checked == 100))

def compare_case(project, output, case, protocol, audit):
    from heldout_session import compare_resets
    from probe_lateral_priority import describe, load_geometry
    geometry = load_geometry(project); model = geometry.build_reference_model(project)
    fixture = protocol['fixtures'][case]
    axis = Rotation.from_quat(fixture[3:],scalar_first=True).apply([0.,0.,1.])
    metrics, prefixes, resets, configs, curves = {}, {}, {}, {}, []
    for method in METHODS:
        run = output/'cases'/case/'rollouts'/method
        if method == METHODS[0]:
            recording, actions = load_recording(run,'Learned_runtime',protocol,protocol['conditions'][case])
        else:
            recording, actions = load_cfm_recording(run,'CFM_frozen_filter',protocol,protocol['conditions'][case])
        config, frames, raw, _ = recording
        configs[method] = config; resets[method] = read(run/'reset_snapshot.json')
        require(config['primary_method'] == method
            and config['far_progress_method_version'] == GUARD_VERSION
            and config['progress_guard_spec'] == FarProgressController.guard_spec(), 'Repair identity differs')
        if method == METHODS[1]:
            current_draws = rows(run/'cfm_actor_inputs.jsonl')
            reference_draws = rows(output/'source_cfm_development/cases'/case/'rollouts/CFM_only/cfm_actor_inputs.jsonl')
            require(len(current_draws) == len(reference_draws) == 100 and all(
                a['noise_seed'] == b['noise_seed'] and a['initial_noise7'] == b['initial_noise7']
                for a,b in zip(current_draws,reference_draws)), 'CFM noise differs from its unfiltered reference')
        old_reset = read(reference_run(output,case,method)/'reset_snapshot.json')
        require(compare_resets(old_reset,resets[method])['passed'], 'Archived development reset differs')
        log = GeometryLog(run/'reference_geometry.jsonl',case+'/'+method)
        try: metric = describe(method,recording,geometry,model,axis,log)
        finally: log.close()
        require(log.count == 1001, 'Incomplete measured reference geometry')
        metric.update(read(run/'runtime_bridge_summary.json'))
        metric.update(grip_and_success_diagnostics(frames))
        metric.update(native_success_without_sampled_overlap=(False if not metric['native_success_at_end']
            or metric['reference_overlap_above_tol_frames'] else None if metric['unknown_geometry_frames'] else True),
            changed_arm_controls=int(sum(np.max(np.abs(np.asarray(a['executed_action'][:6])-a['ppo_proposal'][:6]))
                > NUMERIC_ATOL for a in actions)), force_damage_limit_N=None,
            physics_sample_period_s=.005,force_integral_dt_source='canonical 1/sim_freq',
            task_failure_at_budget=not metric['native_success_at_end'])
        metric['task_acceptance_passed'] = task_acceptance(metric)
        metric['zero_measured_contact_force'] = metric['peak_hub_net_force_N'] == metric['peak_leg_net_force_N'] == 0.
        metric['insertion_with_retained_grip_and_zero_measured_contact'] = bool(metric['task_acceptance_passed']
            and metric['final_is_grasped'] and not metric['grasp_loss_controls'] and metric['zero_measured_contact_force'])
        metric['retreat_controls'] = sum(a['phase']=='retreat' for a in actions)
        metric['fallback_controls'] = sum(a['decision'].startswith(('fallback_','terminal_fallback_')) for a in actions)
        metric['phase_counts'] = dict(Counter(a['phase'] for a in actions))
        checks = [a['candidate_checks'].get('learned_candidate',{}) for a in actions]
        metric['approach_progress_guard_evaluations'] = sum(c.get('approach_progress_guard_applied') is True for c in checks)
        metric['approach_progress_guard_rejections'] = sum(c.get('approach_progress_guard_applied') is True
            and c.get('approach_progress_guard_passed') is False for c in checks)
        terminal = [a for a in actions if isinstance(a.get('terminal_hold_state'),dict) and a['terminal_hold_state']['active']]
        metric['terminal_entry_control'] = terminal[0]['control'] if terminal else None
        metric['terminal_hold_controls'] = len(terminal)
        metric['offline_pose_error'] = pose_diagnostics(run,recording,actions)
        for k, frame in enumerate(frames):
            peak = None if k == 0 else float(np.linalg.norm(raw[(k-1)*10:k*10,21:24],axis=1).max())
            curves.append(dict(case=case,method=method,control=k,axial_error_mm=frame['worst_depth_mm'],
                lateral_error_mm=frame['worst_align_dist_mm'],native_success=frame['native_success'],
                is_grasped=frame['is_grasped'],hub_force_control_peak_N=peak,
                decision='initial' if k==0 else actions[k-1]['decision']))
        metrics[method] = metric
        prefixes[method] = compare_prefix(output,case,method,audit)
    pair = compare_resets(resets[METHODS[0]],resets[METHODS[1]])
    require(pair['passed'], 'The proposal policies did not start from matched measured states')
    for key in ('effective_env_kwargs','live_semantics','seeds','sim_freq','control_freq','control_horizon'):
        require(configs[METHODS[0]][key] == configs[METHODS[1]][key], 'Paired native setup differs: '+key)
    archived_cfm = read(output/'source_cfm_development/cfm_closed_loop_development_comparison.json')
    result = dict(case=case,methods=metrics,prefix_comparisons=prefixes,matched_reset=True,
        reset_comparison=pair,reused_unfiltered_CFM=archived_cfm['cases'][case]['methods']['CFM_only'],
        reused_failed_filtered_CFM=archived_cfm['cases'][case]['methods']['CFM_frozen_filter'],
        independent_test_claim=False)
    save(output/'cases'/case/'comparison.json',result)
    with (output/'cases'/case/'curves.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--ppo-terminal-run',type=lambda x:Path(x).resolve())
    p.add_argument('--cfm-development-run',type=lambda x:Path(x).resolve())
    args = p.parse_args(); project = args.project_dir; diag = project/'runs/diagnostics'
    ppo = args.ppo_terminal_run or diag/'terminal-hold-trial.pabczhnz'
    cfm = args.cfm_development_run or diag/'cfm-closed-loop-development.2zwgzf3b'
    require(all(s.is_relative_to(diag) for s in (ppo,cfm)), 'Use the verified project source archives')
    package, manifest = verify_package()
    require(verify_source(ppo,'terminal_hold_trial_files.sha256',PPO_TERMINAL_SHA)==355, 'PPO archive differs')
    require(verify_source(cfm,'cfm_closed_loop_files.sha256',CFM_DEVELOPMENT_SHA)==470, 'CFM archive differs')
    verify_frozen_sources(package,cfm/'source_cfm_start')
    output = Path(tempfile.mkdtemp(prefix='far-progress-guard.',dir=diag))
    (output/'sources').mkdir(); (output/'logs').mkdir()
    for name in (*manifest['files_sha256'],'package_manifest.json'): shutil.copy2(package/name,output/'sources'/name)
    shutil.copytree(ppo,output/'source_ppo_terminal');shutil.copytree(cfm,output/'source_cfm_development')
    status = dict(status='offline_audit',completed_rollouts=0,created_utc=datetime.now(timezone.utc).isoformat())
    save(output/'job_status.json',status);print('FAR_PROGRESS_GUARD_DIRECTORY: '+str(output),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        audit = run_audit(project,output/'source_ppo_terminal',output/'source_cfm_development',output/'offline_audit')
        print('FAR_GUARD_OFFLINE_AUDIT_COMPLETE '+json.dumps(dict(tested_saved_states=400,
            old_PPO_recorded_decisions_preserved=audit['old_PPO_recorded_decisions_preserved'],
            first_CFM_change_controls={c:audit['cases']['CFM'][c]['first_old_action_would_change_control'] for c in CASES})),flush=True)
        load_project(project); capacity = gpu_preflight()
        protocol = read(ppo/'protocol.json')
        protocol.update(methods=list(METHODS),primary_method_version=GUARD_VERSION,
            progress_guard_spec=FarProgressController.guard_spec(),source_ppo_terminal_snapshot_sha256=PPO_TERMINAL_SHA,
            source_cfm_development_snapshot_sha256=CFM_DEVELOPMENT_SHA,gpu_capacity_preflight=capacity,
            new_training_runs=0,reserved_test_rollouts_executed=0,planned_new_rollouts=4)
        save(output/'protocol.json',protocol); status['status']='running'; save(output/'job_status.json',status)
        outcomes = {}
        for case in CASES:
            (output/'cases'/case/'rollouts').mkdir(parents=True)
            for method in METHODS:
                stage([sys.executable,'-u','-B',str(output/'sources/run_far_guard_case.py'),
                    '--project-dir',str(project),'--output-dir',str(output),'--case',case,'--method',method],
                    output/'logs'/f'{case}-{method}.txt')
                status['completed_rollouts']+=1; save(output/'job_status.json',status)
            outcomes[case] = compare_case(project,output,case,protocol,audit)
        verify_source(ppo,'terminal_hold_trial_files.sha256',PPO_TERMINAL_SHA)
        verify_source(cfm,'cfm_closed_loop_files.sha256',CFM_DEVELOPMENT_SHA)
        verify_source(output/'source_ppo_terminal','terminal_hold_trial_files.sha256',PPO_TERMINAL_SHA)
        verify_source(output/'source_cfm_development','cfm_closed_loop_files.sha256',CFM_DEVELOPMENT_SHA)
        verify_package()
        ready = all(outcomes[c]['methods'][m]['insertion_with_retained_grip_and_zero_measured_contact'] for c in CASES for m in METHODS)
        summary = dict(status='complete',recording_valid=True,far_progress_method_version=GUARD_VERSION,
            cases=outcomes,completed_rollouts=4,source_ppo_terminal_snapshot_sha256=PPO_TERMINAL_SHA,
            source_cfm_development_snapshot_sha256=CFM_DEVELOPMENT_SHA,old_PPO_full_reproduction_passed=True,
            CFM_prefix_before_first_guard_change_passed=True,all_runtime_input_checks_passed=True,
            development_acceptance_passed=bool(ready),new_training_runs=0,models_changed=False,
            admission_rule_changed=True,
            reserved_test_rollouts_executed=0,source_unchanged=True,video_generated=False,
            independent_test_claim=False,scope='One approach-stage progress guard; four development rollouts with all outcomes retained.')
        save(output/'far_progress_guard_comparison.json',summary)
        extra = ('task_acceptance_passed','final_is_grasped','grasp_loss_control_count',
            'terminal_native_success_streak_controls','retreat_controls','fallback_controls',
            'approach_progress_guard_evaluations','approach_progress_guard_rejections',
            'terminal_entry_control','terminal_hold_controls')
        with (output/'paired_metrics.csv').open('x',newline='') as stream:
            writer = csv.writer(stream);writer.writerow(('case','method',*METRIC_FIELDS,*extra))
            for case in CASES:
                for method,metric in outcomes[case]['methods'].items():
                    writer.writerow((case,method,*(metric[k] for k in (*METRIC_FIELDS,*extra))))
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat());save(output/'job_status.json',status)
        freeze_index(output,'far_progress_guard_files.sha256')
        (diag/'LATEST_FAR_PROGRESS_GUARD_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
        print('FAR_PROGRESS_GUARD_COMPARISON '+json.dumps(summary,allow_nan=False),flush=True)
        print('FAR_PROGRESS_GUARD_FINISHED: '+str(output),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=f'{type(error).__name__}: {error}')
        save(output/'job_status.json',status);print('FAR_PROGRESS_GUARD_PRESERVED: '+str(output),file=sys.stderr,flush=True);raise

if __name__ == '__main__': main()

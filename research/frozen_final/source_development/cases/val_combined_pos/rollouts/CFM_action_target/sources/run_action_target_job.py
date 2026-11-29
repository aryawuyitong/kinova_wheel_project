#!/usr/bin/env python3
"""Evaluate one frozen shared action-target model on four development rollouts."""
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
from audit_far_guard import verify_source
from freeze_method import digest, freeze_index, read, require, save
from run_runtime_baseline import GeometryLog, NUMERIC_ATOL, load_project, rows
from run_validation_case import CASES
from run_validation_job import METRIC_FIELDS, gpu_preflight, stage
from run_training_mean_job import grip_and_success_diagnostics, pose_diagnostics, task_acceptance
from recording_checks import load_recording
from run_cfm_closed_loop_job import verify_frozen_sources
from far_progress_controller import FarProgressController, GUARD_VERSION
from action_target_adapter import ActionTargetResidualAdapter
from run_action_target_case import METHODS, METHOD_VERSION, COMPONENT_SHA, DATASET_SHA, TRAINING_SOURCE_SHA

FAR_SHA = 'a48133b7afee7a3358b14c6f298a4483689ff15179a383aa3ca5b2f2b57e0551'

def verify_package():
    folder = Path(__file__).resolve().parent
    manifest = read(folder/'package_manifest.json')
    for name, sha in manifest['files_sha256'].items():
        require(Path(name).name == name and digest(folder/name) == sha
            and (folder/name).read_bytes().isascii(), 'Shared-target runtime package changed: '+name)
    return folder, manifest

def reference_run(output, case, method):
    old_method = 'PPO_far_guard' if method == METHODS[0] else 'CFM_far_guard'
    return output/'source_far_guard/cases'/case/'rollouts'/old_method

def compare_case(project, output, case, protocol):
    from heldout_session import compare_resets
    from probe_lateral_priority import describe, load_geometry
    geometry = load_geometry(project); model = geometry.build_reference_model(project)
    fixture = protocol['fixtures'][case]
    axis = Rotation.from_quat(fixture[3:],scalar_first=True).apply([0.,0.,1.])
    metrics, resets, configs, curves = {}, {}, {}, []
    for method in METHODS:
        run = output/'cases'/case/'rollouts'/method
        recording, actions = load_recording(run,method,protocol,protocol['conditions'][case])
        config, frames, raw, _ = recording
        configs[method] = config; resets[method] = read(run/'reset_snapshot.json')
        require(config['primary_method'] == method
            and config['action_target_method_version'] == METHOD_VERSION
            and config['learned_component_checkpoint_sha256'] == COMPONENT_SHA
            and config['progress_guard_spec'] == FarProgressController.guard_spec(), 'Repair identity differs')
        if method == METHODS[1]:
            current_draws = rows(run/'cfm_actor_inputs.jsonl')
            reference_draws = rows(output/'source_far_guard/source_cfm_development/cases'/case/'rollouts/CFM_only/cfm_actor_inputs.jsonl')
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
        metric['unchanged_proposer_controls'] = 100-metric['changed_arm_controls']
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
    pair = compare_resets(resets[METHODS[0]],resets[METHODS[1]])
    require(pair['passed'], 'The proposal policies did not start from matched measured states')
    for key in ('effective_env_kwargs','live_semantics','seeds','sim_freq','control_freq','control_horizon'):
        require(configs[METHODS[0]][key] == configs[METHODS[1]][key], 'Paired native setup differs: '+key)
    archived_far = read(output/'source_far_guard/far_progress_guard_comparison.json')
    archived_cfm = read(output/'source_far_guard/source_cfm_development/cfm_closed_loop_development_comparison.json')
    result = dict(case=case,methods=metrics,matched_reset=True,reset_comparison=pair,
        previous_component_results=archived_far['cases'][case]['methods'],
        reused_unfiltered_CFM=archived_cfm['cases'][case]['methods']['CFM_only'],
        old_action_prefix_reproduction_required=False,component_changed=True,
        independent_test_claim=False)
    save(output/'cases'/case/'comparison.json',result)
    with (output/'cases'/case/'curves.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    return result

def verify_archives(training, far):
    require(verify_source(training,'action_target_training_job_files.sha256',TRAINING_SOURCE_SHA)==57,
        'Action-target training archive differs')
    require(verify_source(far,'far_progress_guard_files.sha256',FAR_SHA)==1271,
        'Frozen far-guard archive differs')
    require(digest(training/'training/best_model.pt')==COMPONENT_SHA
        and digest(training/'dataset/action_target_dataset_files.sha256')==DATASET_SHA,
        'Action-target checkpoint or training dataset changed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--action-target-job',type=lambda x:Path(x).resolve())
    p.add_argument('--far-guard-job',type=lambda x:Path(x).resolve())
    args=p.parse_args();project=args.project_dir;diag=project/'runs/diagnostics'
    training=args.action_target_job or diag/'action-target-training.xkim9b6y'
    far=args.far_guard_job or diag/'far-progress-guard.lgvofh8c'
    require(all(s.is_relative_to(diag) for s in (training,far)),
        'Use the verified archives inside the project diagnostics tree')
    package,manifest=verify_package();verify_archives(training,far)
    verify_frozen_sources(package,far/'source_cfm_development/source_cfm_start')
    require(digest(package/'target_model.py')==digest(training/'training/sources/target_model.py')
        and digest(package/'action_target_adapter.py')==digest(training/'sources/action_target_adapter.py'),
        'Shared-target model or adapter source differs from its frozen training kit')
    output=Path(tempfile.mkdtemp(prefix='action-target-closed-loop.',dir=diag))
    (output/'sources').mkdir();(output/'logs').mkdir()
    for name in (*manifest['files_sha256'],'package_manifest.json'):
        shutil.copy2(package/name,output/'sources'/name)
    status=dict(status='staging',completed_rollouts=0,created_utc=datetime.now(timezone.utc).isoformat())
    save(output/'job_status.json',status)
    print('ACTION_TARGET_CLOSED_LOOP_DIRECTORY: '+str(output),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        shutil.copytree(training,output/'source_action_target_training')
        shutil.copytree(far,output/'source_far_guard')
        verify_archives(output/'source_action_target_training',output/'source_far_guard')
        load_project(project);capacity=gpu_preflight()
        protocol=read(far/'protocol.json')
        protocol.update(methods=list(METHODS),primary_method_version=METHOD_VERSION,
            method_version=METHOD_VERSION,learned_checkpoint_sha256=COMPONENT_SHA,
            historical_parent_method_version=protocol['method_version'],
            historical_parent_learned_checkpoint_sha256=protocol['learned_checkpoint_sha256'],
            uncertainty_margin_changed=False,
            action_target_method_version=METHOD_VERSION,
            action_target_checkpoint_sha256=COMPONENT_SHA,
            action_target_dataset_sha256=DATASET_SHA,
            action_target_dataset_snapshot_sha256=DATASET_SHA,
            source_action_target_training_snapshot_sha256=TRAINING_SOURCE_SHA,
            source_far_guard_snapshot_sha256=FAR_SHA,
            source_action_target_training_files=57,source_far_guard_files=1271,
            progress_guard_spec=FarProgressController.guard_spec(),
            action_target_adapter_spec=ActionTargetResidualAdapter.adapter_spec(),
            learned_component_selected_epoch=520,learned_neural_input_dimension=84,
            learned_wrapper_input_dimension=90,learned_output_dimension=6,
            current_proposal_in_neural_input=False,residual_clipped_before_reconstruction=False,
            proposals_changed=False,learned_component_changed=True,admission_rule_changed=False,
            old_action_prefix_reproduction_required=False,gpu_capacity_preflight=capacity,
            new_training_runs=0,reserved_test_rollouts_executed=0,planned_new_rollouts=4,
            independent_test_claim=False)
        save(output/'protocol.json',protocol)
        status['status']='running';save(output/'job_status.json',status)
        outcomes={}
        for case in CASES:
            (output/'cases'/case/'rollouts').mkdir(parents=True)
            for method in METHODS:
                stage([sys.executable,'-u','-B',str(output/'sources/run_action_target_case.py'),
                    '--project-dir',str(project),'--output-dir',str(output),
                    '--case',case,'--method',method],output/'logs'/f'{case}-{method}.txt')
                status['completed_rollouts']+=1;save(output/'job_status.json',status)
            outcomes[case]=compare_case(project,output,case,protocol)
        verify_archives(training,far)
        verify_archives(output/'source_action_target_training',output/'source_far_guard')
        verify_package()
        ready=all(outcomes[c]['methods'][m]['insertion_with_retained_grip_and_zero_measured_contact']
            for c in CASES for m in METHODS)
        summary=dict(status='complete',recording_valid=True,action_target_method_version=METHOD_VERSION,
            cases=outcomes,completed_rollouts=4,recorded_target_evaluations=400,
            action_target_checkpoint_sha256=COMPONENT_SHA,action_target_dataset_sha256=DATASET_SHA,
            source_action_target_training_snapshot_sha256=TRAINING_SOURCE_SHA,
            source_far_guard_snapshot_sha256=FAR_SHA,
            all_runtime_input_checks_passed=True,all_matched_reset_checks_passed=True,
            CFM_reference_noise_matched=True,old_action_prefix_reproduction_required=False,
            development_acceptance_passed=bool(ready),new_training_runs=0,models_changed=True,
            proposals_changed=False,learned_component_changed=True,admission_rule_changed=False,
            reserved_test_rollouts_executed=0,source_unchanged=True,video_generated=False,
            independent_test_claim=False,failures_preserved=True,
            force_damage_limit_N=None,
            scope='Four development trials of a shared absolute arm target with frozen proposers, calibration, checks and terminal hold; no independent-test or safety-guarantee claim.')
        save(output/'action_target_closed_loop_comparison.json',summary)
        extra=('task_acceptance_passed','final_is_grasped','grasp_loss_control_count',
            'terminal_native_success_streak_controls','retreat_controls','fallback_controls',
            'approach_progress_guard_evaluations','approach_progress_guard_rejections',
            'terminal_entry_control','terminal_hold_controls','learned_action_target_evaluations')
        with (output/'paired_metrics.csv').open('x',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(('case','method',*METRIC_FIELDS,*extra))
            for case in CASES:
                for method,metric in outcomes[case]['methods'].items():
                    writer.writerow((case,method,*(metric[k] for k in (*METRIC_FIELDS,*extra))))
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
        save(output/'job_status.json',status)
        snapshot=freeze_index(output,'action_target_closed_loop_files.sha256')
        (diag/'LATEST_ACTION_TARGET_CLOSED_LOOP_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
        print('ACTION_TARGET_CLOSED_LOOP_COMPARISON '+json.dumps(summary,allow_nan=False),flush=True)
        print('ACTION_TARGET_CLOSED_LOOP_SNAPSHOT: '+snapshot,flush=True)
        print('ACTION_TARGET_CLOSED_LOOP_FINISHED: '+str(output),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',
            error=f'{type(error).__name__}: {error}')
        save(output/'job_status.json',status)
        print('ACTION_TARGET_CLOSED_LOOP_PRESERVED: '+str(output),file=sys.stderr,flush=True)
        raise


if __name__=='__main__':main()

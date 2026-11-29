#!/usr/bin/env python3
"""Four matched CFM-only/frozen-filter development rollouts; no fitting or tests."""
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
from freeze_method import declarations,digest,freeze_index,read,require,save,verify_index
from run_runtime_baseline import GeometryLog,NUMERIC_ATOL,load_project,rows
from run_validation_case import CASES,COMPONENT_SHA
from run_validation_job import METRIC_FIELDS,gpu_preflight,stage
from run_training_mean_job import grip_and_success_diagnostics,pose_diagnostics,task_acceptance
from run_cfm_case import METHODS,VERSION,CFM_CHECKPOINT_SHA
from cfm_recording_checks import load_cfm_recording

SOURCE_SHA='a92723a5957df978b774ff79eb02f6fd0ddcb5fccada8bb13e9e82e2523ed4fc'
TERMINAL_SHA='c3af51036b45729ed3a2ff9392f638371b206720316489f8707344d47ea9468f'
FROZEN_PPO_SHA='cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'

def verify_package():
    root=Path(__file__).resolve().parent;manifest=read(root/'package_manifest.json')
    for name,sha in manifest['files_sha256'].items():
        require(Path(name).name==name and digest(root/name)==sha and (root/name).read_bytes().isascii(),
            'CFM development package changed: '+name)
    return root,manifest

def verify_frozen_sources(package,cfm_source):
    freeze=cfm_source/'freeze'
    for source in (freeze/'filter_sources').iterdir():
        if source.name in ('package_manifest.json','README_EN.txt','preparation_evidence.json'):continue
        require(source.is_file() and digest(package/source.name)==digest(source),'Frozen filter helper changed: '+source.name)
    require(digest(package/'cfm_model.py')==digest(cfm_source/'training/sources/cfm_model.py'),
        'Frozen CFM sampler/model source changed')

def stage_reset_references(project,cfm_source,output):
    freeze=read(cfm_source/'freeze/method_freeze.json')
    terminal=Path(freeze['sources']['terminal_trial']['directory']).resolve()
    require(terminal.is_relative_to(project/'runs/diagnostics'),'Reset reference is outside the project')
    original=cfm_source/'freeze/terminal_evidence/terminal_hold_trial_files.sha256'
    require(digest(original)==TERMINAL_SHA,'Original terminal reset index differs')
    declared=declarations(original);bindings={};(output/'reset_references').mkdir()
    for case in CASES:
        relative=f'cases/{case}/rollouts/Learned_terminal_hold/reset_snapshot.json'
        require(digest(terminal/relative)==declared[relative],'Archived development initial state changed')
        target=output/'reset_references'/(case+'.json');shutil.copy2(terminal/relative,target)
        bindings[case]=dict(original_relative_path=relative,sha256=digest(target),copied_relative_path=f'reset_references/{case}.json')
    return bindings

def compare_case(project,output,case,protocol):
    from heldout_session import compare_resets
    from probe_lateral_priority import describe,load_geometry
    geometry=load_geometry(project);model=geometry.build_reference_model(project)
    fixture=protocol['fixtures'][case];axis=Rotation.from_quat(fixture[3:],scalar_first=True).apply([0.,0.,1.])
    metrics={};resets={};configs={};curves=[]
    for method in METHODS:
        run=output/'cases'/case/'rollouts'/method
        recording,actions=load_cfm_recording(run,method,protocol,protocol['conditions'][case])
        config,frames,raw,_=recording;configs[method]=config;resets[method]=read(run/'reset_snapshot.json')
        require(config['proposal_policy']=='CFM' and config['proposal_checkpoint_sha256']==CFM_CHECKPOINT_SHA
            and config['legacy_PPO_actor_used_for_control'] is False,'Proposal policy identity differs')
        require(compare_resets(read(output/'reset_references'/(case+'.json')),resets[method])['passed'],
            'CFM rollout reset differs from the archived development state')
        draw=rows(run/'cfm_actor_inputs.jsonl')
        require([r['control'] for r in draw]==list(range(1,101)),'Incomplete CFM sampling log')
        for i,(sample,action) in enumerate(zip(draw,actions)):
            require(sample['native_observation7']==frames[i]['observation']
                and sample['native_clipped_proposal7']==action['proposal_action']==action['ppo_proposal']
                and action['proposer']=='CFM' and sample['noise_seed']==785001+i,
                'CFM proposal/observation/noise timing differs')
        log=GeometryLog(run/'reference_geometry.jsonl',case+'/'+method)
        try:metric=describe(method,recording,geometry,model,axis,log)
        finally:log.close()
        require(log.count==1001,'Incomplete measured geometry coverage')
        metric.update(read(run/'runtime_bridge_summary.json'));metric.update(grip_and_success_diagnostics(frames))
        metric.update(native_success_without_sampled_overlap=(False if not metric['native_success_at_end']
            or metric['reference_overlap_above_tol_frames'] else None if metric['unknown_geometry_frames'] else True),
            changed_arm_controls=int(sum(np.max(np.abs(np.asarray(r['executed_action'][:6])-r['proposal_action'][:6]))>NUMERIC_ATOL for r in actions)),
            force_damage_limit_N=None,physics_sample_period_s=.005,force_integral_dt_source='canonical 1/sim_freq',
            task_failure_at_budget=not metric['native_success_at_end'])
        metric['task_acceptance_passed']=task_acceptance(metric)
        metric['zero_measured_contact_force']=metric['peak_hub_net_force_N']==metric['peak_leg_net_force_N']==0.
        metric['insertion_with_retained_grip_and_zero_measured_contact']=bool(metric['task_acceptance_passed']
            and metric['final_is_grasped'] and not metric['grasp_loss_controls'] and metric['zero_measured_contact_force'])
        metric['unchanged_proposer_controls']=100-metric['changed_arm_controls']
        metric['retreat_controls']=sum(a['phase']=='retreat' for a in actions)
        metric['fallback_controls']=sum(a['decision'].startswith(('fallback_','terminal_fallback_')) for a in actions)
        metric['phase_counts']=dict(Counter(a['phase'] for a in actions))
        terminal=[a for a in actions if isinstance(a.get('terminal_hold_state'),dict) and a['terminal_hold_state']['active']]
        metric['terminal_entry_control']=terminal[0]['control'] if terminal else None
        metric['terminal_hold_controls']=len(terminal)
        if method=='CFM_frozen_filter':
            metric['offline_pose_error']=pose_diagnostics(run,recording,actions)
        for k,frame in enumerate(frames):
            peak=None if k==0 else float(np.linalg.norm(raw[(k-1)*10:k*10,21:24],axis=1).max())
            curves.append(dict(case=case,method=method,control=k,axial_error_mm=frame['worst_depth_mm'],
                lateral_error_mm=frame['worst_align_dist_mm'],native_success=frame['native_success'],is_grasped=frame['is_grasped'],
                hub_force_control_peak_N=peak,decision='initial' if k==0 else actions[k-1]['decision']))
        metrics[method]=metric
    pair=compare_resets(resets[METHODS[0]],resets[METHODS[1]])
    require(pair['passed'],'CFM variants did not start from the same measured state')
    for key in ('proposal_checkpoint_sha256','CFM_sampler_spec','CFM_normalization_sha256','native_action_low7',
        'native_action_high7','effective_env_kwargs','live_semantics','seeds','sim_freq','control_freq','control_horizon'):
        require(configs[METHODS[0]][key]==configs[METHODS[1]][key],'CFM pair differs beyond filter: '+key)
    a,b=(rows(output/'cases'/case/'rollouts'/m/'cfm_actor_inputs.jsonl') for m in METHODS)
    require(all(x['initial_noise7']==y['initial_noise7'] and x['noise_seed']==y['noise_seed'] for x,y in zip(a,b)),
        'CFM variants do not share the exact per-control noise schedule')
    result=dict(case=case,methods=metrics,matched_reset_between_methods=True,reset_comparison=pair,
        same_CFM_checkpoint=True,same_CFM_noise_schedule=True,native_success_used_for_control_or_stopping=False,
        independent_test_claim=False,only_between_method_difference='Apply the already frozen learned terminal filter or bypass it',
        pose_observations_may_diverge_after_different_executed_actions=True)
    save(output/'cases'/case/'comparison.json',result)
    with (output/'cases'/case/'curves.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=lambda x:Path(x).resolve(),required=True)
    parser.add_argument('--cfm-start-job',type=lambda x:Path(x).resolve(),required=True)
    args=parser.parse_args();package,manifest=verify_package()
    require(args.cfm_start_job.is_relative_to(args.project_dir/'runs/diagnostics'),'CFM source must be inside project diagnostics')
    source_info=verify_index(args.cfm_start_job,'cfm_policy_start_files.sha256',SOURCE_SHA)
    require(source_info['files_verified']==85,'CFM source archive coverage differs')
    verify_frozen_sources(package,args.cfm_start_job)
    require(digest(args.cfm_start_job/'training/best_model.pt')==CFM_CHECKPOINT_SHA,'CFM checkpoint changed')
    load_project(args.project_dir);capacity=gpu_preflight()
    output=Path(tempfile.mkdtemp(prefix='cfm-closed-loop-development.',dir=args.project_dir/'runs/diagnostics'))
    for name in ('sources','logs'):(output/name).mkdir()
    for name in (*manifest['files_sha256'],'package_manifest.json'):shutil.copy2(package/name,output/'sources'/name)
    shutil.copytree(args.cfm_start_job,output/'source_cfm_start')
    verify_index(output/'source_cfm_start','cfm_policy_start_files.sha256',SOURCE_SHA)
    reset_bindings=stage_reset_references(args.project_dir,args.cfm_start_job,output)
    terminal=read(output/'source_cfm_start/freeze/terminal_evidence/protocol.json')
    protocol=dict(terminal)
    protocol.update(methods=list(METHODS),method_version=VERSION,source_cfm_start_job=str(args.cfm_start_job),
        source_cfm_start_snapshot_sha256=SOURCE_SHA,staged_cfm_start_relative='source_cfm_start',
        proposal_checkpoint_sha256=CFM_CHECKPOINT_SHA,proposal_policy='CFM',
        legacy_harness_checkpoint_sha256=FROZEN_PPO_SHA,legacy_PPO_forward_calls_required=0,
        package_manifest_sha256=digest(package/'package_manifest.json'),reset_references=reset_bindings,
        gpu_capacity_preflight=capacity,planned_new_rollouts=4,new_training_runs=0,
        reserved_test_rollouts_executed=0,filter_retrained=False,CFM_retrained=False,
        action_coordinate_units='Arm6 normalized [-1,1]; native seventh gripper radians [0,0.8], then environment closure override',
        role_clarification='CFM is the sole action proposer; PPO fields retained by unchanged helpers are legacy names only',
        scope='Two development starts, CFM only versus CFM plus frozen filter; no tuning or independent-test claim')
    save(output/'protocol.json',protocol)
    status=dict(status='running',planned_rollouts=4,completed_rollouts=0,created_utc=datetime.now(timezone.utc).isoformat())
    save(output/'job_status.json',status);print('CFM_CLOSED_LOOP_DIRECTORY: '+str(output),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        outcomes={}
        for case in CASES:
            (output/'cases'/case/'rollouts').mkdir(parents=True)
            for method in METHODS:
                stage([sys.executable,'-u','-B',str(output/'sources/run_cfm_case.py'),'--project-dir',str(args.project_dir),
                    '--output-dir',str(output),'--case',case,'--method',method],output/'logs'/f'{case}-{method}.txt')
                status['completed_rollouts']+=1;save(output/'job_status.json',status)
            outcomes[case]=compare_case(args.project_dir,output,case,protocol)
        verify_index(args.cfm_start_job,'cfm_policy_start_files.sha256',SOURCE_SHA)
        verify_index(output/'source_cfm_start','cfm_policy_start_files.sha256',SOURCE_SHA)
        verify_frozen_sources(package,args.cfm_start_job)
        summary=dict(status='complete',recording_valid=True,runtime_method_version=VERSION,cases=outcomes,
            completed_rollouts=4,planned_rollouts=4,source_cfm_start_snapshot_sha256=SOURCE_SHA,
            proposal_policy='CFM',proposal_checkpoint_sha256=CFM_CHECKPOINT_SHA,
            legacy_harness_checkpoint_sha256=FROZEN_PPO_SHA,legacy_PPO_forward_calls=0,CFM_actor_forward_calls=400,
            filter_checkpoint_sha256=COMPONENT_SHA,filter_source_unchanged=True,source_unchanged=True,
            CFM_retrained=False,filter_retrained=False,new_training_runs=0,reserved_test_rollouts_executed=0,
            native_success_used_for_control_or_stopping=False,actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
            controls_per_rollout=100,physics_samples_per_rollout=1000,independent_geometry_states_per_rollout=1001,
            force_damage_limit_N=None,physics_sample_period_s=.005,video_generated=False,
            all_runtime_input_checks_passed=True,all_pair_resets_matched=True,
            independent_test_claim=False,hardware_safety_guarantee=False,
            scope='Four finite development CFM closed-loop rollouts. Successful and failed insertion outcomes are retained; no independent new-start guarantee.')
        save(output/'cfm_closed_loop_development_comparison.json',summary)
        extra=('task_acceptance_passed','final_is_grasped','grasp_loss_control_count','terminal_native_success_streak_controls',
            'retreat_controls','fallback_controls','unchanged_proposer_controls','terminal_entry_control','terminal_hold_controls',
            'CFM_sampler_wall_ms_p95','CFM_actor_forward_calls','legacy_PPO_forward_calls')
        with (output/'paired_metrics.csv').open('x',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(('case','method',*METRIC_FIELDS,*extra))
            for case in CASES:
                for method,metric in outcomes[case]['methods'].items():writer.writerow((case,method,*(metric[k] for k in (*METRIC_FIELDS,*extra))))
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat());save(output/'job_status.json',status)
        freeze_index(output,'cfm_closed_loop_files.sha256')
        (args.project_dir/'runs/diagnostics/LATEST_CFM_CLOSED_LOOP_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
        print('CFM_CLOSED_LOOP_DEVELOPMENT_COMPARISON '+json.dumps(summary,allow_nan=False),flush=True)
        print('CFM_CLOSED_LOOP_DEVELOPMENT_FINISHED: '+str(output),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=f'{type(error).__name__}: {error}')
        save(output/'job_status.json',status);print('CFM_CLOSED_LOOP_PRESERVED: '+str(output),file=sys.stderr,flush=True);raise

if __name__=='__main__':main()

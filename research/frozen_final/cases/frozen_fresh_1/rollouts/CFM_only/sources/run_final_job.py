#!/usr/bin/env python3
"""Freeze the accepted110-control method before24 predefined fresh-start trials."""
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
from run_validation_job import gpu_preflight,stage
from horizon_metrics import describe_horizon
from run_horizon_job import grip
from final_execution import METHODS,VERSION,method_roles
from verify_action_target_final import validate_plan,verify_run,aggregate_metrics,metric_acceptance

SOURCE_SHA='19b41a8fd4a30bea9ce46356741e750a30837c678e5fb43254143b67bdacbfcf'
PLAN_SHA='63e60434d9bba1430d814980f646df5f16c2a57507ff606d24eab23069c88208'
PPO_SHA='cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'
CFM_SHA='9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea'
COMPONENT_SHA='799d0c4e394e6bbb3b5f53d41d9f30232ba8119592bdac22c57d8f62adf380b4'
DATASET_SHA='43852d9a97deb5d08babaa23e7cafd83252db212b6bcf2384d9efae5cbfd9b7a'
HORIZON=110
INDEX='action_target_final_files.sha256'
FROZEN_HELPERS=('runtime_filter.py','phase_aware_controller.py','estimated_pose_controller.py',
    'terminal_hold_controller.py','geometry_screen.py','fixed_mean_calibration.py','runtime_grasp_estimator.py',
    'far_progress_controller.py','target_model.py','action_target_adapter.py','cfm_model.py','cfm_actor_adapter.py',
    'horizon_cfm_actor.py','horizon_session.py','training_reset_session.py','heldout_session.py')


def verify_package():
    root=Path(__file__).resolve().parent;manifest=read(root/'package_manifest.json')
    for name,sha in manifest['files_sha256'].items():
        require(Path(name).name==name and digest(root/name)==sha and (root/name).read_bytes().isascii(),
            'Final evaluation source changed: '+name)
    require(digest(root/'final_test_plan.json')==PLAN_SHA,'Final case plan differs from the predeclared matrix')
    return root,manifest


def freeze_method(project,output,protocol,package):
    source=output/'source_development';training=source/'source_closed_loop/source_action_target_training'
    old=source/'source_closed_loop/source_far_guard/source_ppo_terminal'
    cfm=source/'source_closed_loop/source_far_guard/source_cfm_development/source_cfm_start'
    frozen=output/'frozen_method';frozen.mkdir()
    for sub in ('models','normalization','calibration','sources'):(frozen/sub).mkdir()
    ppo=project/'runs/gripper-ppo-order2-baseline-1048576-20261102T173918.353732Z/final_ckpt.pt'
    models=(('PPO.pt',ppo,PPO_SHA),('CFM.pt',cfm/'training/best_model.pt',CFM_SHA),
        ('action_target.pt',training/'training/best_model.pt',COMPONENT_SHA))
    for name,path,sha in models:
        require(digest(path)==sha,'Frozen checkpoint differs: '+name)
        shutil.copy2(path,frozen/'models'/name)
    for path,name in ((training/'training/normalization.json','action_target_normalization.json'),
        (cfm/'training/normalization.json','CFM_normalization.json')):
        shutil.copy2(path,frozen/'normalization'/name)
    for name in ('runtime_calibration.json','training_mean_calibration.json'):
        shutil.copy2(old/name,frozen/'calibration'/name)
    for name in (*FROZEN_HELPERS,'run_final_case.py','final_execution.py','run_final_job.py',
        'final_test_plan.json','historical_teacher_plan.json','repair_notes_EN.json'):
        shutil.copy2(package/name,frozen/'sources'/name)
    save(frozen/'protocol_template.json',protocol)
    contract=dict(proposer_input='Native fixture-relative TCP pose7, unchanged for PPO and CFM',
        runtime_packet=['TCP world pose7','joint positions13','previous actual arm6','current proposal arm6'],
        wrapper_dimension=90,neural_history_dimension=84,output_dimension=6,
        neural_history='Three causal28D states: native TCP7, joint13, previous executed arm6, two validity masks',
        current_proposal_in_neural_input=False,
        learned_output='Absolute arm6 target bounded to[-1,1]; residual=target-current_proposal without residual clipping',
        residual_possible_range=[-2.,2.],native_gripper='Unchanged native coordinate7 radians[0,0.8], followed by existing closure override',
        estimator='Frozen all-TRAIN mean grasp7, not a live wheel-pose sensor',
        fixture='One fixed pre-control TCP/native-observation calibration per case; shared across all six methods',
        candidate_priority='Learned first when supplied, eligible native full/half, classical fallback, checked hold',
        minimal_intervention_guarantee=False,
        forbidden_control_fields=['actual wheel pose','contact force','native success','grasp flags','future states'],
        evaluation='Native insertion at110, sampled CAD overlap, net contact forces, stalling and retained grasp',
        safety_scope='Finite nominal point-estimate checks, not a robust uncertainty or hardware damage guarantee')
    save(frozen/'runtime_contract.json',contract)
    record=dict(final_method_version=VERSION,control_horizon=HORIZON,
        source_development_snapshot_sha256=SOURCE_SHA,action_target_checkpoint_sha256=COMPONENT_SHA,
        action_target_dataset_sha256=DATASET_SHA,PPO_checkpoint_sha256=PPO_SHA,CFM_checkpoint_sha256=CFM_SHA,
        plan_sha256=PLAN_SHA,new_training_runs=0,frozen_before_final_rollouts=True,
        frozen_utc=datetime.now(timezone.utc).isoformat(),planned_rollouts=24,
        original100_control_failures_retained_in_source=True,
        runner_revision='r2_logging_metadata_merge_only',
        logging_repair_changed_control_behavior=False,
        prior_interrupted_final_attempt=read(package/'repair_notes_EN.json')['original_interrupted_job'],
        prior_interrupted_final_freeze_sha256=read(package/'repair_notes_EN.json')['original_freeze_snapshot_sha256'],
        runtime_contract_file='runtime_contract.json',new_test_outcomes_observed=False,
        selection_scope='Accepted development checkpoint and fixed parameters before any of the four fresh test conditions is executed')
    save(frozen/'method_freeze.json',record)
    sha=freeze_index(frozen,'freeze_files.sha256')
    return record,sha


def load_saved(run):
    config=read(run/'run_config.json');summary=read(run/'evaluation_summary.json')
    require(summary['status']=='complete' and summary['verification']['passed'] and not summary['errors']
        and summary['controls_completed']==110 and summary['physics_samples']==1100,'Incomplete final recording')
    frames=[r for r in rows(run/'rollout.jsonl') if r.get('event')=='frame']
    actions=rows(run/'filter_actions.jsonl')
    require([f['step'] for f in frames]==list(range(111)) and [a['control'] for a in actions]==list(range(1,111)),
        'Final recording sequence differs')
    folder=run/'measurements/evaluation';manifest=read(folder/'manifest.json');chunks=[]
    require(manifest['closed'] and not manifest['errors'] and manifest['physics_batches']==1100,
        'Incomplete final physics manifest')
    for entry in manifest['chunks']:
        require(Path(entry['file']).name==entry['file'] and digest(folder/entry['file'])==entry['sha256'],'Physics chunk identity differs')
        a=np.load(folder/entry['file'],allow_pickle=False)
        require(a.shape==(entry['batches'],1,27) and np.isfinite(a).all(),'Invalid final physics array')
        chunks.append(a[:,0,:])
    raw=np.concatenate(chunks).astype(float);require(raw.shape==(1100,27),'Incomplete raw final samples')
    reset_records=rows(folder/'resets.jsonl');require(len(reset_records)==1,'Expected one final reset')
    reset=np.asarray(reset_records[0]['poses_p_qwxyz'][0],dtype=float)
    return (config,frames,raw,reset),actions


def compare_case(project,output,case,protocol,frozen):
    from heldout_session import compare_resets
    from probe_lateral_priority import load_geometry
    geometry=load_geometry(project);model=geometry.build_reference_model(project)
    fixture=read(output/'cases'/case/'case_fixture.json')['fixture_world_p_qwxyz']
    protocol['fixtures'][case]=fixture;save(output/'protocol.json',protocol)
    axis=Rotation.from_quat(fixture[3:],scalar_first=True).apply([0.,0.,1.])
    metrics={};curves=[];reset0=None;reset_comparisons={};source_configs=[];cfm_noise=None
    for method in METHODS:
        run=output/'cases'/case/'rollouts'/method
        recording,actions=load_saved(run);config,frames,raw,_=recording;source_configs.append(config)
        reset=read(run/'reset_snapshot.json')
        if reset0 is None:reset0=reset
        paired=compare_resets(reset0,reset);require(paired['passed'],'Final paired reset differs')
        reset_comparisons[method]=paired
        log=GeometryLog(run/'reference_geometry.jsonl',case+'/'+method)
        try:metric=describe_horizon(method,recording,geometry,model,axis,log)
        finally:log.close()
        require(log.count==1101,'Incomplete final geometric measurements')
        metric.update(read(run/'runtime_bridge_summary.json'));metric.update(grip(frames))
        metric.update(control_horizon=110,physics_sample_period_s=.005,force_damage_limit_N=None,
            changed_arm_controls=int(sum(np.max(np.abs(np.asarray(a['executed_action'][:6])-a['ppo_proposal'][:6]))>NUMERIC_ATOL for a in actions)),
            mean_arm_action_change=float(np.mean([np.linalg.norm(np.asarray(a['executed_action'][:6])-a['ppo_proposal'][:6]) for a in actions])),
            task_failure_at_budget=not metric['native_success_at_end'],
            force_metrics_are_evaluation_only=True)
        accepted,zero,retained,sampled=metric_acceptance(metric)
        metric.update(task_acceptance_passed=accepted,zero_measured_contact_force=zero,
            insertion_with_retained_grip_and_zero_measured_contact=retained,native_success_without_sampled_overlap=sampled,
            unchanged_proposer_controls=110-metric['changed_arm_controls'])
        metric['phase_counts']=dict(Counter(a['phase'] for a in actions))
        metric['retreat_controls']=sum(a['phase']=='retreat' for a in actions)
        terminal=[a for a in actions if isinstance(a.get('terminal_hold_state'),dict) and a['terminal_hold_state']['active']]
        metric['terminal_entry_control']=terminal[0]['control'] if terminal else None;metric['terminal_hold_controls']=len(terminal)
        verify_run(output,case,method,metric,protocol,frozen)
        if method.startswith('CFM'):
            draws=rows(run/'cfm_actor_inputs.jsonl');schedule=[(d['noise_seed'],d['initial_noise7']) for d in draws]
            if cfm_noise is None:cfm_noise=schedule
            require(schedule==cfm_noise,'Paired CFM seeds or noise differ')
        metrics[method]=metric
        for k,f in enumerate(frames):
            curves.append(dict(case=case,method=method,control=k,axial_error_mm=f['worst_depth_mm'],
                lateral_error_mm=f['worst_align_dist_mm'],native_success=f['native_success'],is_grasped=f['is_grasped'],
                hub_force_control_peak_N=None if k==0 else float(np.linalg.norm(raw[(k-1)*10:k*10,21:24],axis=1).max()),
                decision='initial' if k==0 else actions[k-1]['decision']))
    for config in source_configs[1:]:
        for key in ('effective_env_kwargs','live_semantics','seeds','sim_freq','control_freq','control_horizon'):
            require(config[key]==source_configs[0][key],'Final paired native protocol differs: '+key)
    result=dict(case=case,condition=protocol['conditions'][case],methods=metrics,matched_reset=True,
        reset_comparisons=reset_comparisons,CFM_sampling_noise_matched=True,control_horizon=110)
    save(output/'cases'/case/'comparison.json',result)
    with (output/'cases'/case/'curves.csv').open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
    return result,reset0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=lambda p:Path(p).resolve(),required=True)
    p.add_argument('--development-job',type=lambda p:Path(p).resolve())
    args=p.parse_args();project=args.project_dir;diag=project/'runs/diagnostics'
    source=args.development_job or diag/'action-target-horizon.e4_38bs5'
    package,manifest=verify_package();plan=read(package/'final_test_plan.json');conditions=validate_plan(plan)
    require(source.is_relative_to(diag) and verify_source(source,'action_target_horizon_files.sha256',SOURCE_SHA)==2443,
        'Accepted development archive differs')
    require(read(source/'action_target_horizon_comparison.json')['development_acceptance_at110_passed'] is True,
        'Development acceptance did not pass')
    require(digest(package/'historical_teacher_plan.json')==plan['original_teacher_plan_sha256']
        and read(package/'historical_teacher_plan.json')['conditions']==plan['historical_reset_conditions'],
        'Historical plan does not bind the final condition deduplication')
    for name in FROZEN_HELPERS:require(digest(package/name)==digest(source/'sources'/name),'Frozen helper changed: '+name)
    output=Path(tempfile.mkdtemp(prefix='action-target-final.',dir=diag))
    (output/'sources').mkdir();(output/'logs').mkdir()
    for name in (*manifest['files_sha256'],'package_manifest.json'):shutil.copy2(package/name,output/'sources'/name)
    shutil.copy2(package/'final_test_plan.json',output/'final_test_plan.json')
    status=dict(status='staging_and_freezing',runner_revision='r2_logging_metadata_merge_only',completed_rollouts=0,planned_rollouts=24,
        created_utc=datetime.now(timezone.utc).isoformat())
    save(output/'job_status.json',status);print('ACTION_TARGET_FINAL_DIRECTORY: '+str(output),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        shutil.copytree(source,output/'source_development')
        require(verify_source(output/'source_development','action_target_horizon_files.sha256',SOURCE_SHA)==2443,'Staged development changed')
        load_project(project);capacity=gpu_preflight()
        accepted_protocol=read(source/'protocol.json')
        declaration_fields=('controller_config','calibration_sha256','training_mean_calibration_sha256',
            'terminal_hold_spec','progress_guard_spec','feature_contract_sha256','ppo_checkpoint_sha256',
            'action_target_checkpoint_sha256','action_target_dataset_sha256','action_target_adapter_spec')
        require(all(k in accepted_protocol for k in declaration_fields),'Accepted method declarations are incomplete')
        protocol={k:accepted_protocol[k] for k in declaration_fields}
        protocol.update(final_evaluation_version=VERSION,final_method_version=VERSION,methods=list(METHODS),
            conditions=conditions,fixtures={},control_horizon=110,controls_per_rollout=110,physics_samples_per_rollout=1100,
            source_development_snapshot_sha256=SOURCE_SHA,final_test_plan_sha256=PLAN_SHA,
            runner_revision='r2_logging_metadata_merge_only',logging_repair_changed_control_behavior=False,
            models_changed=False,admission_rule_changed=False,new_training_runs=0,
            planned_rollouts=24,planned_new_rollouts=24,planned_test_conditions=4,frozen_before_final_rollouts=True,
            final_scope='Four prespecified new near-nominal parameter combinations; not a random population or robust bound',
            accepted_development_controls_per_rollout=110,accepted_development_successes=4,
            source_development_reserved_test_rollouts_executed=0,final_test_rollouts_planned=24,
            effective_terminal_control_budget=110,original100_failures_preserved_in_source=True,
            native_success_criterion_changed=False,force_damage_limit_N=None,
            actual_wheel_pose_used_for_control=False,contact_force_used_for_control=False,
            current_proposal_in_neural_input=False,test_conditions_used_for_fitting=False,
            fixture_calibration_policy='Each case calibrates a shared fixed fixture from its first pre-control TCP/native observations',
            gpu_capacity_preflight=capacity)
        frozen,freeze_sha=freeze_method(project,output,protocol,package)
        protocol['freeze_snapshot_sha256']=freeze_sha;save(output/'protocol.json',protocol)
        print('ACTION_TARGET_METHOD_FROZEN '+json.dumps(dict(freeze_snapshot_sha256=freeze_sha,
            control_horizon=110,planned_cases=4,planned_rollouts=24,new_training_runs=0)),flush=True)
        status.update(status='running',freeze_snapshot_sha256=freeze_sha);save(output/'job_status.json',status)
        outcomes={};initial=[]
        for case in conditions:
            (output/'cases'/case/'rollouts').mkdir(parents=True)
            for method in METHODS:
                require(digest(output/'frozen_method/freeze_files.sha256')==freeze_sha,'Freeze index changed before a final rollout')
                stage([sys.executable,'-u','-B',str(output/'sources/run_final_case.py'),
                    '--project-dir',str(project),'--output-dir',str(output),'--case',case,'--method',method],
                    output/'logs'/f'{case}-{method}.txt')
                status['completed_rollouts']+=1;save(output/'job_status.json',status)
            outcomes[case],reset=compare_case(project,output,case,protocol,frozen)
            vector=reset['actor_states']['wheel_pose_p_qwxyz']+reset['robot_state']['qpos']
            require(all(not np.allclose(vector,v,rtol=0,atol=2e-6) for v in initial),'New cases produced duplicate physical resets')
            initial.append(vector);print('ACTION_TARGET_FINAL_CASE_COMPLETE: '+case,flush=True)
        require(verify_source(source,'action_target_horizon_files.sha256',SOURCE_SHA)==2443,'Accepted source changed')
        require(verify_source(output/'source_development','action_target_horizon_files.sha256',SOURCE_SHA)==2443,'Staged source changed')
        verify_source(output/'frozen_method','freeze_files.sha256',freeze_sha);verify_package()
        aggregates=aggregate_metrics(outcomes)
        learned_ok=all(metric_acceptance(data['methods'][method])[2] for data in outcomes.values() for method in METHODS if '_learned_' in method)
        summary=dict(status='complete',recording_valid=True,final_method_version=VERSION,control_horizon=110,
            source_development_snapshot_sha256=SOURCE_SHA,freeze_snapshot_sha256=freeze_sha,
            completed_rollouts=24,planned_rollouts=24,final_test_rollouts_executed=24,frozen_before_final_rollouts=True,
            runner_revision='r2_logging_metadata_merge_only',logging_repair_changed_control_behavior=False,
            cases=outcomes,aggregates_by_method=aggregates,learned_empirical_target_passed=bool(learned_ok),
            all_paired_resets_passed=True,all_initial_conditions_distinct=True,all_runtime_input_checks_passed=True,
            CFM_common_noise_schedule_matched=True,new_training_runs=0,models_changed=False,admission_rule_changed=False,
            source_unchanged=True,failures_preserved=True,video_generated=False,
            force_damage_limit_N=None,test_scope='Four fixed new condition families, each tested once per method; no automatic reruns or outcome-driven changes')
        save(output/'action_target_final_comparison.json',summary)
        fields=('control_horizon','native_success_at_end','native_success_without_sampled_overlap','first_native_success_control',
            'worst_depth_at_end_mm','worst_lateral_at_end_mm','reference_overlap_above_tol_frames','peak_reference_overlap_mm3',
            'valid_geometry_frames','unknown_geometry_frames','peak_hub_net_force_N','peak_leg_net_force_N',
            'hub_force_magnitude_integral_Ns','late_stall_flag','axial_advance_controls_91_110_mm',
            'changed_arm_controls','mean_arm_action_change','final_is_grasped','grasp_loss_control_count',
            'terminal_native_success_streak_controls','retreat_controls','terminal_entry_control','terminal_hold_controls')
        with (output/'paired_metrics.csv').open('x',newline='') as stream:
            w=csv.writer(stream);w.writerow(('case','method',*fields))
            for case in conditions:
                for method,v in outcomes[case]['methods'].items():w.writerow((case,method,*(v[k] for k in fields)))
        save(output/'aggregate_metrics.json',aggregates)
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat());save(output/'job_status.json',status)
        snapshot=freeze_index(output,INDEX)
        (diag/'LATEST_ACTION_TARGET_FINAL_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
        print('ACTION_TARGET_FINAL_COMPARISON '+json.dumps(summary,allow_nan=False),flush=True)
        print('ACTION_TARGET_FINAL_SNAPSHOT: '+snapshot,flush=True)
        print('ACTION_TARGET_FINAL_FINISHED: '+str(output),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=f'{type(error).__name__}: {error}')
        save(output/'job_status.json',status);print('ACTION_TARGET_FINAL_PRESERVED: '+str(output),file=sys.stderr,flush=True);raise


if __name__=='__main__':main()

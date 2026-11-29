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
from run_training_mean_case import METHODS,METHOD_VERSION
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('project-dir','v2-job','pose-job'):
        parser.add_argument('--'+name,type=lambda path:Path(path).resolve(),required=True)
    args=parser.parse_args();directory,package=verify_package()
    sources=verify_snapshot(args.v2_job,'repair_job_files.sha256',V2_SHA)
    sources.update(verify_snapshot(args.pose_job,'full_budget_files.sha256',POSE_JOB_SHA))
    old=read(args.v2_job/'protocol.json')
    require(set(old['conditions'])==set(CASES) and old['controls_per_rollout']==100,
        'Original development protocol differs')
    native_config=read(args.v2_job/'cases'/CASES[0]/'rollouts/Learned_runtime/run_config.json')
    require((native_config['sim_freq'],native_config['control_freq'],native_config['control_horizon'])==(200,20,100),
        'Archived native frequencies or budget differ')
    sources.update(old['source_hashes'])
    for name,sha in sources.items():require(digest(Path(name))==sha,'Frozen source differs: '+name)
    require(digest(args.v2_job/'frozen_component/best_model.pt')==COMPONENT_SHA,
        'Frozen action residual identity differs')
    mean_calibration=recover_training_mean(args.pose_job)
    # No new model is trained or pose checkpoint loaded. These are saved-label
    # arithmetic and source checks before the user-run project is loaded.
    load_project(args.project_dir)
    capacity=gpu_preflight()
    output=Path(tempfile.mkdtemp(prefix='training-mean-test.',dir=args.project_dir/'runs/diagnostics'))
    for name in ('sources','logs','frozen_component','calibration_sources'):(output/name).mkdir()
    for case in CASES:(output/'cases'/case/'rollouts').mkdir(parents=True)
    for name in (*package['files_sha256'],'package_manifest.json'):
        shutil.copy2(directory/name,output/'sources'/name)
    shutil.copy2(args.v2_job/'frozen_component/best_model.pt',output/'frozen_component/best_model.pt')
    shutil.copy2(args.v2_job/'runtime_calibration.json',output/'runtime_calibration.json')
    for name in CALIBRATION_SOURCE_NAMES:
        shutil.copy2(args.pose_job/'fit'/name,output/'calibration_sources'/name)
    shutil.copy2(args.pose_job/'full_budget_files.sha256',output/'calibration_sources/full_budget_files.sha256')
    save(output/'training_mean_calibration.json',mean_calibration)
    protocol=dict(old)
    from estimated_pose_controller import EstimatedPoseController
    protocol.update(source_v2_job=str(args.v2_job),pose_job=str(args.pose_job),
        source_v2_snapshot_sha256=V2_SHA,source_pose_snapshot_sha256=POSE_JOB_SHA,
        source_hashes=sources,pose_checkpoint_sha256=None,
        training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
        training_mean_calibration_sha256=digest(output/'training_mean_calibration.json'),
        fixed_training_mean_p_qwxyz=TRAINING_MEAN7,
        package_manifest_sha256=digest(directory/'package_manifest.json'),
        methods=METHODS,method_version=METHOD_VERSION,planned_new_rollouts=4,
        empirical_envelope_ignored_for_estimation_branch=True,
        geometry_scenario_count=1,geometry_sweep_fractions=[0.,.25,.5,.75,1.],
        reference_v2_screen_parameters=old['screen_parameters'],
        screen_parameters=dict(screen_type='learned_pose_nominal_geometry_diagnostic',scenario_count=1,
            sampled_states_planned=5,sweep_fractions=[0.,.25,.5,.75,1.],overlap_tolerance_mm3=.001,
            uncertainty_scope='Fixed TRAIN mean point only; no bounded-range robustness'),
        uncertainty_margin_changed=True,
        uncertainty_change_scope='Prespecified TRAIN mean nominal baseline; same one-scenario five-fraction screen as estimated-pose diagnostic',
        phase_policy=EstimatedPoseController.policy_spec(),phase_admission_rules_changed=False,
        overlap_tolerance_mm3=.001,controls_per_rollout=100,
        source_development_cases_unchanged=True,gpu_capacity_preflight=capacity,
        baseline_description='Same exact TRAIN mean for classical and learned action correction; frozen action residual is the only between-method difference',
        scope='One bounded missing strong baseline test toward insertion; not an insertion success promise or automatic controller installation',
        native_success_definition='Existing native depth <= 8 mm and not-penetrating heuristic; 2 degrees is only the frozen filter gate',
        native_success_criterion_changed=False,model_input_grasp_assumption='One all-TRAIN mean constant; no live grasp measurement',
        actual_wheel_pose_used_for_control=False,native_success_used_for_control_or_stopping=False,
        sim_freq=native_config['sim_freq'],control_freq=native_config['control_freq'],
        force_damage_limit_N=None,physics_sample_period_s=1./native_config['sim_freq'],force_integral_dt_source='canonical 1/sim_freq',
        optimizer_updates=0,new_network_training=False,reserved_test_rollouts_executed=0,automatic_tuning=False)
    save(output/'protocol.json',protocol)
    status=dict(status='running',created_utc=datetime.now(timezone.utc).isoformat(),
        planned_rollouts=4,completed_rollouts=0,runtime_filter_ready=False)
    save(output/'job_status.json',status)
    pointer=args.project_dir/'runs/diagnostics/LATEST_TRAINING_MEAN_TEST_JOB.txt'
    pointer.write_text(str(output)+'\n',encoding='ascii')
    print('TRAINING_MEAN_TEST_DIRECTORY: '+str(output),flush=True)
    print('TRAINING_MEAN_METHOD_DECLARED '+json.dumps({key:protocol[key] for key in
        ('methods','training_mean_pose_sha256','learned_checkpoint_sha256','planned_new_rollouts',
        'geometry_scenario_count','native_success_definition','scope')}),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        outcomes={}
        for case in CASES:
            for method in METHODS:
                stage([sys.executable,'-u','-B',str(output/'sources/run_training_mean_case.py'),
                    '--project-dir',str(args.project_dir),'--output-dir',str(output),'--case',case,'--method',method],
                    output/'logs'/f'{case}_{method}.txt')
                status['completed_rollouts']+=1;save(output/'job_status.json',status)
            outcomes[case]=compare_case(args.project_dir,output,case,protocol)
        for name,sha in sources.items():require(digest(Path(name))==sha,'Frozen source changed during test: '+name)
        require(digest(output/'frozen_component/best_model.pt')==COMPONENT_SHA,'Frozen residual copy changed')
        require(digest(output/'training_mean_calibration.json')==protocol['training_mean_calibration_sha256'],
            'Fixed TRAIN mean changed during test')
        for name,sha in mean_calibration['source_files_sha256'].items():
            require(digest(output/'calibration_sources'/name)==sha,'Copied TRAIN source changed: '+name)
        verify_package()
        summary=dict(status='complete',recording_valid=True,runtime_method_version=METHOD_VERSION,
            planned_rollouts=4,completed_rollouts=4,cases=outcomes,
            checkpoint_sha256=CHECKPOINT_SHA256,learned_checkpoint_sha256=COMPONENT_SHA,pose_checkpoint_sha256=None,
            training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
            training_mean_calibration_sha256=protocol['training_mean_calibration_sha256'],
            training_mean_calibration=mean_calibration,
            all_runtime_input_checks_passed=True,all_frozen_source_hashes_unchanged=True,source_unchanged=True,
            all_resets_matched_archived_v2=True,common_nominal_geometry_screen=True,
            shared_fixed_training_mean_in_residual_comparison=True,
            learned_action_residual_is_only_between_method_difference=True,
            native_success_used_for_control_or_stopping=False,native_success_criterion_changed=False,
            native_success_definition=protocol['native_success_definition'],
            optimizer_updates=0,new_network_training=False,reserved_test_rollouts_executed=0,
            empirical_envelope_ignored_for_estimation_branch=True,reference_overlap_tolerance_mm3=.001,
            controls_per_rollout=100,control_frames_per_rollout=101,physics_samples_per_rollout=1000,
            independent_geometry_states_per_rollout=1001,force_damage_limit_N=None,
            physics_sample_period_s=protocol['physics_sample_period_s'],force_integral_dt_source='canonical 1/sim_freq',
            runtime_filter_ready=False,robust_range_claim=False,final_test_claim=False,hardware_safety_guarantee=False,
            uncertainty_claim='Fixed training mean nominal finite screening; one empirical insertion baseline test only',
            acceptance_definition='Existing task acceptance: final native success, zero above-tolerance sampled overlap, zero unknown geometry states and no late-stall flag. Force and retained grip are additionally reported; no hardware damage threshold. Stopping without insertion remains task failure.',
            operational_target='Insertion with task acceptance, retained grip and zero measured hub/leg contact force; report actual outcomes without changing native success',
            success_streak_definition='Consecutive native_success True frames ending at control 100, among controls 1 through 100; reported without an invented threshold')
        summary['reused_ppo_baseline']={case:outcomes[case]['reused_ppo_baseline'] for case in CASES}
        summary['new_PPO_only_rollouts']=0
        save(output/'training_mean_comparison.json',summary)
        with (output/'paired_metrics.csv').open('x',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(('case','method',*METRIC_FIELDS,*EXTRA_METRIC_FIELDS))
            for case in CASES:
                for method,metric in outcomes[case]['methods'].items():
                    writer.writerow((case,method,*(metric[key] for key in (*METRIC_FIELDS,*EXTRA_METRIC_FIELDS))))
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
        save(output/'job_status.json',status)
        files=sorted(path for path in output.rglob('*') if path.is_file())
        require(not any(path.is_symlink() for path in output.rglob('*')),'Unexpected output symlink')
        (output/'training_mean_files.sha256').write_text(''.join(
            f'{digest(path)}  {path.relative_to(output).as_posix()}\n' for path in files),encoding='ascii')
        print('TRAINING_MEAN_COMPARISON '+json.dumps(summary,allow_nan=False),flush=True)
        print('TRAINING_MEAN_TEST_FINISHED: '+str(output),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',
            error=f'{type(error).__name__}: {error}',finished_utc=datetime.now(timezone.utc).isoformat())
        save(output/'job_status.json',status)
        print('TRAINING_MEAN_TEST_PRESERVED: '+str(output),file=sys.stderr,flush=True)
        raise


if __name__=='__main__':main()


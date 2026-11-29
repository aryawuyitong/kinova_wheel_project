#!/usr/bin/env python3
"""User-run fixed validation suite: two conditions, three methods, no retuning.

Every attempted rollout is preserved. Reserved tests and PPO weights remain
untouched. Validation outcomes may be failures and are never selection gates.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from importlib.metadata import version

from run_runtime_baseline import (CHECKPOINT_SHA256,NUMERIC_ATOL,OVERLAP_TOLERANCE_MM3,
    REFERENCE_NAME,digest,fixture_from_observables,load_project,read,require,rows,save)
from run_validation_case import CASES,COMPONENT_SHA,VARIANTS,load_recording

TEACHER_SNAPSHOT_SHA='236b13da6072a77b163e6081dac67b28b732d8094c84c0c79f68c1e7d6f85524'
STEP3_PAIR_SHA='d06addf31e2ba0144e0c4ebb9507f2529e3258f17ae806524f4e4e770e1950d0'
CALIBRATION_SHA='aa33647a39dbebc09a1ab2400afefc17675ceee00b875fc6162dc0fe3574b857'
METRIC_FIELDS=('native_success_at_end','native_success_without_sampled_overlap','first_native_success_control',
    'worst_depth_at_end_mm','worst_lateral_at_end_mm','reference_overlap_above_tol_frames',
    'peak_reference_overlap_mm3','valid_geometry_frames','unknown_geometry_frames',
    'peak_hub_net_force_N','peak_leg_net_force_N','hub_force_magnitude_integral_Ns',
    'late_stall_flag','axial_advance_controls_81_100_mm','changed_arm_controls',
    'decision_wall_ms_p95','simulated_control_wall_ms_p95','learned_model_inference_ms_p95',
    'learned_model_evaluations','learned_candidate_considered_controls',
    'learned_candidate_accepted_controls','learned_candidate_rejected_controls')


def verify_package():
    folder=Path(__file__).resolve().parent
    manifest=read(folder/'package_manifest.json')
    for name,expected in manifest['files_sha256'].items():
        require(Path(name).name==name and digest(folder/name)==expected,'Validation package changed: '+name)
        require((folder/name).read_bytes().isascii(),'Validation package text must be ASCII English: '+name)
    return folder,manifest


def stage(command,log_path,cpu_only=False):
    environment=dict(os.environ)
    environment.pop('PYTHONHOME',None);environment.pop('PYTHONPATH',None)
    environment.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if cpu_only:environment['CUDA_VISIBLE_DEVICES']=''
    with log_path.open('x',buffering=1) as log:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,bufsize=1,env=environment,start_new_session=True)
        try:
            for line in process.stdout:log.write(line);print(line,end='',flush=True)
            code=process.wait()
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGINT)
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=15)
            raise
    require(code==0,f'Validation stage exited {code}; preserve log {log_path}')


def source_preflight(project,teacher_job,training_job,step3_job):
    import numpy as np
    import torch
    from learned_residual_runtime import load_component
    from training_data import load_training_data,snapshot_declarations,verify_manifest
    from verify_training_results import verify
    require(digest(teacher_job/'collection_files.sha256')==TEACHER_SNAPSHOT_SHA,
            'Teacher collection differs from the frozen data')
    data=load_training_data(project,teacher_job,np)
    bindings=dict(data['source_hashes'])
    training_snapshot=training_job/'training_job_files.sha256'
    training_sha=digest(training_snapshot)
    captured=io.StringIO()
    with contextlib.redirect_stdout(captured):report=verify(training_job,training_sha)
    summary=read(training_job/'fit/training_summary.json')
    require(summary['checkpoint_sha256']==COMPONENT_SHA and summary['selected_epoch']==654 and
            summary['source_checkpoint_sha256']==CHECKPOINT_SHA256 and
            summary['source_teacher_job']==str(teacher_job) and
            summary['selected_output_head_changed'] is True and
            summary['checkpoint_reload_predictions_identical'] is True,
            'Selected trained component/provenance differs')
    feature_sha=digest(teacher_job/'dataset/feature_contract.json')
    component,payload=load_component(training_job/'fit/best_model.pt',feature_sha)
    require(payload['selected_epoch']==654,'The actual learned payload has a different selected epoch')
    torch.set_num_threads(1)
    indices=[int(group[position]) for group in data['validation']['family_indices'].values()
             for position in (0,-1)]
    smoke_x=torch.from_numpy(data['validation']['X'][indices].copy())
    with torch.inference_mode():prediction=component(smoke_x)
    require(prediction.shape==(len(indices),6) and bool(torch.isfinite(prediction).all()) and
            any(bool(tensor.count_nonzero()) for tensor in
                (component.network[-1].weight,component.network[-1].bias)),
            'Actual trained component CPU API/nonzero-output-head preflight failed')
    bindings.update(verify_manifest(training_job,snapshot_declarations(training_snapshot),
                                   excluded=('training_job_files.sha256',)))
    bindings[str(training_snapshot)]=training_sha
    pair=step3_job/'nominal_pair';pair_snapshot=pair/'runtime_baseline_files.sha256'
    require(digest(pair_snapshot)==STEP3_PAIR_SHA,'The reviewed Step 3 baseline pair differs')
    bindings.update(verify_manifest(pair,snapshot_declarations(pair_snapshot),
                                   excluded=('runtime_baseline_files.sha256',)))
    bindings[str(pair_snapshot)]=STEP3_PAIR_SHA
    calibration=pair/'runtime_calibration.json'
    require(digest(calibration)==CALIBRATION_SHA,'Train-only grasp calibration changed')
    conditions={c['id']:c for c in data['plan']['conditions'] if c['split']=='validation'}
    require(set(conditions)==set(CASES),'Expected exactly the two frozen validation conditions')
    fixtures={}
    for case in CASES:
        snap=read(teacher_job/'collection/cases'/case/'rollout/reset_snapshot.json')
        require(snap['training_condition']==conditions[case] and snap['relative_reset_validation']['passed'] is True,
                'Archived validation reset differs')
        fixtures[case]=fixture_from_observables(snap['robot_state']['tcp_pose_p_qwxyz'],snap['observation'])
    helper=Path(__file__).with_name('prepare_runtime_learning_data.py')
    require(digest(helper)==data['summary']['feature_helper_sha256'],
            'Online feature equivalence helper differs from the frozen data export')
    frozen,_=load_project(project)
    reference=project/'runs'/REFERENCE_NAME
    reviewed_protocol=read(pair/'runtime_pair_protocol.json')
    reviewed_screen=read(pair/'Classical_runtime/run_config.json')['runtime_screen_source_provenance']
    require(digest(reference/'run_config.json')==reviewed_protocol['reference_configuration_sha256'] and
            digest(reference/'evaluation_summary.json')==reviewed_screen['robot_root_calibration_sha256'],
            'Reference run configuration or fixed robot-root calibration changed since Step 3')
    for path in (reference/'run_config.json',reference/'evaluation_summary.json'):
        bindings[str(path)]=digest(path)
    return dict(data_readiness=data['coverage'],training_verification=report,
        teacher_snapshot_sha256=TEACHER_SNAPSHOT_SHA,training_job_snapshot_sha256=training_sha,
        step3_pair_snapshot_sha256=STEP3_PAIR_SHA,calibration_sha256=CALIBRATION_SHA,
        feature_contract_sha256=feature_sha,
        actual_component_api_check=dict(status='passed',device='cpu',inference_rows=len(indices),
            input_dimension=90,output_dimension=6,finite_predictions=True,nonzero_trained_head=True,
            optimizer_updates=0,simulation_started=False),
        conditions=conditions,fixtures=fixtures,source_hashes=bindings,
        reference_evaluation=str(reference),frozen_source_sha256=frozen.SOURCE_HASHES,
        packages=dict(python=sys.version.split()[0],torch=version('torch'),sapien=version('sapien'),
                      numpy=version('numpy'),mani_skill=version('mani-skill')))


def gpu_preflight():
    result=subprocess.run(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],
        capture_output=True,text=True,check=True,timeout=15)
    values=result.stdout.strip().splitlines()
    require(len(values)==1,'Expected a single selected GPU 0 memory result')
    free=int(values[0].strip())
    print(f'RUNTIME_VALIDATION_GPU_FREE_MIB: {free}',flush=True)
    require(free>=6144,'GPU 0 has less than 6144 MiB free; wait for capacity, then run a fresh job. No process was stopped.')
    return dict(device=0,free_memory_mib=free,minimum_required_free_mib=6144,other_processes_stopped=False)


def compare_prefix(left,right,decisions,np):
    changed=[r['control'] for r in decisions if np.max(np.abs(
        np.asarray(r['executed_action'][:6])-r['ppo_proposal'][:6]))>NUMERIC_ATOL]
    prefix=changed[0]-1 if changed else 100
    matched=bool(np.allclose(left[2][:prefix*10,:21],right[2][:prefix*10,:21],rtol=0,atol=NUMERIC_ATOL))
    for k in range(prefix+1):
        for field in ('observation','tcp_pose_p_qwxyz','joint_positions'):
            matched=matched and bool(np.allclose(left[1][k][field],right[1][k][field],rtol=0,atol=NUMERIC_ATOL))
    require(matched,'States diverged before the first changed arm command')
    return dict(matched_prefix=True,matched_prefix_controls=prefix,first_changed_control=changed[0] if changed else None)


def compare_case(project,output,case,protocol):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from heldout_session import compare_resets
    from probe_lateral_priority import describe,load_geometry
    from run_runtime_baseline import GeometryLog
    folder=output/'cases'/case
    recording={variant:load_recording(folder/'rollouts'/variant,variant,protocol,protocol['conditions'][case])
               for variant in VARIANTS}
    runs={variant:item[0] for variant,item in recording.items()}
    left=runs[VARIANTS[0]]
    reset_left=read(folder/'rollouts'/VARIANTS[0]/'reset_snapshot.json')
    reset_checks={};prefix_checks={}
    for variant in VARIANTS[1:]:
        right=runs[variant]
        check=compare_resets(reset_left,read(folder/'rollouts'/variant/'reset_snapshot.json'))
        require(check['passed'],'Measured validation reset differs between methods')
        reset_checks[variant]=check
        for key in ('checkpoint_sha256','source_run_config_sha256','effective_env_kwargs','live_semantics',
                    'asset_sha256','reset_override_options','seeds','sim_freq','control_freq','control_horizon',
                    'training_condition','runtime_calibration_sha256','effective_ignore_terminations',
                    'heldout_session_sha256','reset_extension_source_sha256','shared_worker_source_sha256'):
            require(left[0][key]==right[0][key],'Matched method configuration differs: '+key)
        prefix_checks[variant]=compare_prefix(left,right,recording[variant][1],np)
    for field in ('runtime_filter_config','runtime_screen_parameters','runtime_screen_source_provenance'):
        require(runs[VARIANTS[1]][0][field]==runs[VARIANTS[2]][0][field],
                'Classical and learned variants use different shared checks/fallback: '+field)
    save(folder/'reset_comparison.json',dict(passed=True,comparisons=reset_checks))
    geometry=load_geometry(project);model=geometry.build_reference_model(project)
    axis=Rotation.from_quat(protocol['fixtures'][case][3:],scalar_first=True).apply([0.,0.,1.])
    metrics={};pose_bias=[]
    for variant,(run,decisions) in recording.items():
        log=GeometryLog(folder/'rollouts'/variant/'reference_geometry.jsonl',case+'/'+variant)
        try:measured=describe(variant,run,geometry,model,axis,log)
        finally:log.close()
        require(log.count==1001,'Incomplete sampled reference geometry')
        clear_success=(False if not measured['native_success_at_end'] or measured['reference_overlap_above_tol_frames']
                       else None if measured['unknown_geometry_frames'] else True)
        measured.update(native_success_without_sampled_overlap=clear_success,
            task_failure_at_budget=not measured['native_success_at_end'],
            changed_arm_controls=sum(np.max(np.abs(np.asarray(r['executed_action'][:6])-r['ppo_proposal'][:6]))>NUMERIC_ATOL for r in decisions))
        measured['changed_arm_controls']=int(measured['changed_arm_controls'])
        measured.update(read(folder/'rollouts'/variant/'runtime_bridge_summary.json'))
        metrics[variant]=measured
        for before,decision in zip(run[1][:-1],decisions):
            state=decision['estimated_state']
            if state is None:continue
            predicted=np.asarray(state['wheel_world_p_qwxyz']);truth=np.asarray(before['wheel_pose_p_qwxyz'])
            angle=np.degrees((Rotation.from_quat(predicted[3:],scalar_first=True).inv()*
                              Rotation.from_quat(truth[3:],scalar_first=True)).magnitude())
            pose_bias.append(dict(case=case,variant=variant,control=decision['control'],
                translation_error_mm=float(1000*np.linalg.norm(predicted[:3]-truth[:3])),orientation_error_deg=float(angle),
                estimated_lateral_mm=state['estimated_worst_lateral_mm'],
                measured_lateral_mm=before['worst_align_dist_mm'],scope='Evaluation only; not a controller input'))
    with (folder/'evaluation_pose_bias.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(pose_bias[0]) if pose_bias else ['case','variant','control'])
        writer.writeheader();writer.writerows(pose_bias)
    result=dict(case=case,condition=protocol['conditions'][case],matched_reset=True,
        matched_before_first_changed_action=True,prefix_comparisons=prefix_checks,methods=metrics,
        controls_per_rollout=100,physics_samples_per_rollout=1000,
        all_runtime_input_checks_passed=True,shared_check_and_fallback_identical=True)
    save(folder/'comparison.json',result)
    print('RUNTIME_VALIDATION_CASE '+json.dumps(result,allow_nan=False),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--teacher-job',type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--training-job',type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--step3-job',type=lambda p:Path(p).resolve(),required=True)
    args=parser.parse_args()
    directory,package=verify_package()
    inputs=source_preflight(args.project_dir,args.teacher_job,args.training_job,args.step3_job)
    capacity=gpu_preflight()
    print('RUNTIME_VALIDATION_PREFLIGHT '+json.dumps(dict(status='passed',planned_rollouts=6,
        validation_cases=list(CASES),reserved_test_rollouts_executed=0,
        learned_checkpoint_sha256=COMPONENT_SHA,selected_epoch=654,shared_check_and_fallback_changed=False,
        gpu_free_mib=capacity['free_memory_mib'],actual_component_api_check=inputs['actual_component_api_check'])),flush=True)
    diagnostics=args.project_dir/'runs/diagnostics'
    output=Path(tempfile.mkdtemp(prefix='runtime-validation-job.',dir=diagnostics))
    (output/'logs').mkdir();(output/'sources').mkdir();(output/'frozen_component').mkdir();(output/'cases').mkdir()
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.environ['MPLCONFIGDIR']=str(output/'plot_cache')
    for case in CASES:(output/'cases'/case/'rollouts').mkdir(parents=True)
    for name in (*package['files_sha256'],'package_manifest.json'):shutil.copy2(directory/name,output/'sources'/name)
    shutil.copy2(args.training_job/'fit/best_model.pt',output/'frozen_component/best_model.pt')
    shutil.copy2(args.step3_job/'nominal_pair/runtime_calibration.json',output/'runtime_calibration.json')
    protocol=dict(schema_version=1,created_utc=datetime.now(timezone.utc).isoformat(),
        scope='Predeclared validation only; no parameter changes, retries, PPO training or reserved tests',
        validation_cases=list(CASES),methods=list(VARIANTS),controls_per_rollout=100,
        sim_freq=200,control_freq=20,seed=0,checkpoint_sha256=CHECKPOINT_SHA256,
        learned_checkpoint_sha256=COMPONENT_SHA,teacher_job=str(args.teacher_job),training_job=str(args.training_job),
        step3_job=str(args.step3_job),package_manifest_sha256=digest(directory/'package_manifest.json'),
        fixture_calibration_source='Archived validation reset TCP/world and native TCP-in-fixture observation only; known fixed fixture assumption',
        no_true_wheel_pose_to_controller=True,grasp_calibration_refitted=False,screen_and_fallback_changed=False,
        reserved_test_rollouts_executed=0,gpu_capacity_preflight=capacity,**inputs)
    save(output/'protocol.json',protocol)
    status=dict(status='running',created_utc=datetime.now(timezone.utc).isoformat(),learner_trained=True,
        learned_closed_loop_executed=False,runtime_filter_ready=False,reserved_test_rollouts_executed=0)
    save(output/'job_status.json',status)
    (diagnostics/'LATEST_RUNTIME_VALIDATION_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
    print('RUNTIME_VALIDATION_JOB_DIRECTORY: '+str(output),flush=True)
    command=[sys.executable,'-u','-B']
    try:
        stage(command+[str(output/'sources/test_validation_integration.py'),'-v'],output/'logs/synthetic_preflight.txt',cpu_only=True)
        outcomes={}
        for case in CASES:
            for variant in VARIANTS:
                stage(command+[str(output/'sources/run_validation_case.py'),'--project-dir',str(args.project_dir),
                    '--output-dir',str(output),'--case',case,'--variant',variant],output/'logs'/f'{case}-{variant}.txt')
            outcomes[case]=compare_case(args.project_dir,output,case,protocol)
        for path,expected in protocol['source_hashes'].items():
            require(digest(path)==expected,'Frozen source changed during validation: '+path)
        require(digest(output/'frozen_component/best_model.pt')==COMPONENT_SHA,'Selected component changed')
        verify_package()
        summary=dict(status='complete',validation_cases=list(CASES),methods=list(VARIANTS),
            controls_per_rollout=100,physics_samples_per_rollout=1000,completed_rollouts=6,
            checkpoint_sha256=CHECKPOINT_SHA256,learned_checkpoint_sha256=COMPONENT_SHA,
            teacher_snapshot_sha256=TEACHER_SNAPSHOT_SHA,training_job_snapshot_sha256=protocol['training_job_snapshot_sha256'],
            calibration_sha256=CALIBRATION_SHA,all_runtime_input_checks_passed=True,
            all_measured_resets_matched=True,shared_check_and_fallback_identical=True,
            all_frozen_source_hashes_unchanged=True,reserved_test_rollouts_executed=0,
            learner_trained=True,learned_closed_loop_executed=True,runtime_filter_ready=False,
            reference_overlap_tolerance_mm3=OVERLAP_TOLERANCE_MM3,force_damage_limit_N=None,
            cases=outcomes,final_test_claim=False,parameters_retuned=False,
            limitations=['Two validation conditions were used for offline checkpoint selection; these are not held-out test results.',
                'The finite empirical geometry screen is unchanged and is not a robust safety certificate.',
                'Failures are retained. Success, sampled overlap, contact force, stalling and decision time are separate outcomes.',
                'Known fixture and noiseless simulation proprioception are assumptions; hardware sensing is not validated.'])
        save(output/'validation_summary.json',summary)
        with (output/'paired_metrics.csv').open('x',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(('case','variant',*METRIC_FIELDS))
            for case in CASES:
                for variant in VARIANTS:writer.writerow((case,variant,*(outcomes[case]['methods'][variant][k] for k in METRIC_FIELDS)))
        from export_validation_assets import export
        export(output)
        if (output/'plot_cache').is_dir():shutil.rmtree(output/'plot_cache')
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat(),learned_closed_loop_executed=True)
        save(output/'job_status.json',status)
        files=sorted(p for p in output.rglob('*') if p.is_file())
        require(not any(p.is_symlink() for p in output.rglob('*')),'Unexpected evidence symlink')
        (output/'validation_job_files.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(output).as_posix()}\n' for p in files),encoding='ascii')
        print('RUNTIME_VALIDATION_COMPARISON '+json.dumps(summary,allow_nan=False),flush=True)
        print('RUNTIME_VALIDATION_JOB_FINISHED: '+str(output),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',
            error=f'{type(error).__name__}: {error}',finished_utc=datetime.now(timezone.utc).isoformat())
        save(output/'job_status.json',status)
        print('RUNTIME_VALIDATION_JOB_PRESERVED: '+str(output),file=sys.stderr,flush=True)
        raise


if __name__=='__main__':main()

#!/usr/bin/env python3
"""User-run freeze/export/train start for a CFM proposer; no physical rollouts."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from freeze_method import (ACTION_AUDIT_SHA,BASELINE_SHA,TERMINAL_SHA,digest,
    freeze_index,read,require,save,verify_index)

def stage(command,log):
    with Path(log).open('x',buffering=1) as stream:
        child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in child.stdout:stream.write(line);print(line,end='',flush=True)
            code=child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
    require(code==0,'CFM start stage failed; preserve its logs: '+str(log))

def verify_package(folder):
    manifest=read(folder/'package_manifest.json')
    for name,sha in manifest['files_sha256'].items():
        require(Path(name).name==name and digest(folder/name)==sha and (folder/name).read_bytes().isascii(),
            'Prepared CFM package changed: '+name)
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=Path,default=Path('/home/yitongw/kinova-work/kinova_wheel_project'))
    parser.add_argument('--terminal-trial',type=Path)
    parser.add_argument('--baseline-run',type=Path)
    parser.add_argument('--action-audit-job',type=Path)
    args=parser.parse_args();project=args.project_dir.resolve();diagnostics=project/'runs/diagnostics'
    terminal=(args.terminal_trial or diagnostics/'terminal-hold-trial.pabczhnz').resolve()
    baseline=(args.baseline_run or diagnostics/'training-mean-test.mhdgtuj3').resolve()
    audit=(args.action_audit_job or diagnostics/'action-filter-audit.653klk1m').resolve()
    require(project.is_dir() and diagnostics.is_dir(),'Restored project diagnostics are missing')
    require(all(path.is_relative_to(diagnostics) for path in (terminal,baseline,audit)),
        'Use the pinned source archives inside this project')
    folder=Path(__file__).resolve().parent;package=verify_package(folder)
    output=Path(tempfile.mkdtemp(prefix='cfm-policy-start.',dir=diagnostics))
    (output/'sources').mkdir();(output/'logs').mkdir()
    for name in (*package['files_sha256'],'package_manifest.json'):shutil.copy2(folder/name,output/'sources'/name)
    status=dict(status='running',created_utc=datetime.now(timezone.utc).isoformat(),
        stages_completed=[],new_physics_rollouts=0,CFM_closed_loop_rollouts=0)
    save(output/'job_status.json',status)
    print('CFM_POLICY_START_DIRECTORY: '+str(output),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        stage([sys.executable,'-u','-B',str(output/'sources/freeze_method.py'),
            '--project-dir',str(project),'--terminal-trial',str(terminal),
            '--baseline-run',str(baseline),'--action-audit-job',str(audit),
            '--output-dir',str(output/'freeze')],output/'logs/freeze.txt')
        status['stages_completed'].append('freeze');save(output/'job_status.json',status)
        freeze=read(output/'freeze/method_freeze.json')
        stage([sys.executable,'-u','-B',str(output/'sources/data_export.py'),
            '--teacher-job',freeze['teacher_job'],'--output-dir',str(output/'dataset')],output/'logs/export.txt')
        status['stages_completed'].append('dataset');save(output/'job_status.json',status)
        stage([sys.executable,'-u','-B',str(output/'sources/train_cfm.py'),
            '--dataset-dir',str(output/'dataset'),'--output-dir',str(output/'training')],output/'logs/train.txt')
        status['stages_completed'].append('training');save(output/'job_status.json',status)
        for path,name,sha in ((terminal,'terminal_hold_trial_files.sha256',TERMINAL_SHA),
            (baseline,'training_mean_files.sha256',BASELINE_SHA),(audit,'action_filter_audit_files.sha256',ACTION_AUDIT_SHA)):
            verify_index(path,name,sha)
        training=read(output/'training/summary.json');dataset=read(output/'dataset/dataset_manifest.json')
        summary=dict(status='offline_CFM_start_complete',method_frozen=True,
            source_terminal_snapshot_sha256=TERMINAL_SHA,source_baseline_snapshot_sha256=BASELINE_SHA,
            source_action_audit_snapshot_sha256=ACTION_AUDIT_SHA,
            method_freeze_index_sha256=digest(output/'freeze/method_freeze_files.sha256'),
            dataset_index_sha256=digest(output/'dataset/cfm_dataset_files.sha256'),
            training_index_sha256=digest(output/'training/training_files.sha256'),
            CFM_condition_dimension=7,CFM_action_dimension=7,
            CFM_training_status=training.get('status'),CFM_dataset_status=dataset.get('status'),
            training_summary_sha256=digest(output/'training/summary.json'),
            dataset_manifest_sha256=digest(output/'dataset/dataset_manifest.json'),
            existing_PPO_or_filter_retrained=False,new_physics_rollouts=0,
            CFM_closed_loop_rollouts=0,held_out_test_rollouts_executed=0,
            CFM_insertion_success_claim=False,runtime_filter_ready=False,
            visual_motion_video_generated=False,
            scope='Accepted development filter frozen; absolute-action CFM proposer trained/evaluated offline. No CFM physical execution or insertion evidence yet.')
        save(output/'cfm_policy_start_summary.json',summary)
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat());save(output/'job_status.json',status)
        freeze_index(output,'cfm_policy_start_files.sha256')
        (diagnostics/'LATEST_CFM_POLICY_START_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
        print('CFM_POLICY_START_COMPLETE '+__import__('json').dumps(summary),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=f'{type(error).__name__}: {error}')
        save(output/'job_status.json',status)
        print('CFM_POLICY_START_PRESERVED: '+str(output),file=sys.stderr,flush=True);raise

if __name__=='__main__':main()

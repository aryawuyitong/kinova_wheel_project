#!/usr/bin/env python3
"""User-run source binding, causal target export and one offline training job."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile

FAR_SHA='a48133b7afee7a3358b14c6f298a4483689ff15179a383aa3ca5b2f2b57e0551'

def require(condition,message):
    if not condition:raise ValueError(message)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='ascii'))
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='ascii')

def declarations(index):
    result={}
    for line in Path(index).read_text(encoding='ascii').splitlines():
        sha,name=line[:64],line[66:];p=PurePosixPath(name)
        require(line[64:66]=='  ' and len(sha)==64 and all(c in '0123456789abcdef' for c in sha)
            and name and p.as_posix()==name and not p.is_absolute() and '..' not in p.parts
            and '\\' not in name and name not in result,'Unsafe source index entry')
        result[name]=sha
    require(result,'Empty source index');return result

def verify_source(root):
    root=Path(root).resolve();index=root/'far_progress_guard_files.sha256'
    require(digest(index)==FAR_SHA,'Far-progress reference identity differs')
    files=declarations(index)
    require(len(files)==1271,'Far-progress reference file count differs')
    actual=set()
    for p in root.rglob('*'):
        require(not p.is_symlink(),'Symlink in reference archive')
        if p.is_file():actual.add(p.relative_to(root).as_posix())
    require(actual==set(files)|{index.name},'Reference archive file coverage differs')
    for name,sha in files.items():require(digest(root/name)==sha,'Reference file changed: '+name)
    return files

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
    require(code==0,'Offline training stage failed; preserve log: '+str(log))

def index_output(root):
    name='action_target_training_job_files.sha256'
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.name!=name)
    (root/name).write_text(''.join(digest(p)+'  '+p.relative_to(root).as_posix()+'\n' for p in files),encoding='ascii')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--teacher-job',type=lambda s:Path(s).resolve())
    p.add_argument('--far-guard-job',type=lambda s:Path(s).resolve())
    args=p.parse_args();project=args.project_dir;diag=project/'runs/diagnostics'
    teacher=args.teacher_job or diag/'teacher-data.i0j9tzx8'
    reference=args.far_guard_job or diag/'far-progress-guard.lgvofh8c'
    require(project.is_dir() and all(s.is_relative_to(diag) for s in (teacher,reference)),
        'Use the verified source jobs inside this project')
    source=Path(__file__).resolve().parent;package=read(source/'package_manifest.json')
    for name,sha in package['files_sha256'].items():
        require(Path(name).name==name and digest(source/name)==sha and (source/name).read_bytes().isascii(),
            'Prepared English training package changed: '+name)
    original=verify_source(reference)
    output=Path(tempfile.mkdtemp(prefix='action-target-training.',dir=diag))
    for name in ('sources','logs','source_far_guard'):(output/name).mkdir()
    for name in (*package['files_sha256'],'package_manifest.json'):shutil.copy2(source/name,output/'sources'/name)
    bound={}
    for name in ('far_progress_guard_comparison.json','paired_metrics.csv','protocol.json','far_progress_guard_files.sha256'):
        shutil.copy2(reference/name,output/'source_far_guard'/name)
        expected=FAR_SHA if name.endswith('files.sha256') else original[name]
        require(digest(output/'source_far_guard'/name)==expected,'Reference copy changed')
        bound[name]=expected
    save(output/'source_far_guard/source_binding.json',dict(source_directory=str(reference),
        source_index_sha256=FAR_SHA,remote_source_files_verified=1271,copied_files_sha256=bound,
        used_for_training_or_normalization=False))
    status=dict(status='running',created_utc=datetime.now(timezone.utc).isoformat(),stages_completed=[])
    save(output/'job_status.json',status)
    print('ACTION_TARGET_TRAINING_DIRECTORY: '+str(output),flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    try:
        stage([sys.executable,'-u','-B',str(output/'sources/export_action_targets.py'),
            '--project-dir',str(project),'--teacher-job',str(teacher),'--output-dir',str(output/'dataset')],
            output/'logs/export.txt')
        status['stages_completed'].append('export');save(output/'job_status.json',status)
        stage([sys.executable,'-u','-B',str(output/'sources/train_action_target.py'),
            '--dataset-dir',str(output/'dataset'),'--output-dir',str(output/'training')],output/'logs/training.txt')
        status['stages_completed'].append('training');save(output/'job_status.json',status)
        verify_source(reference)
        training=read(output/'training/summary.json')
        summary=dict(status='offline_action_target_training_complete',source_far_guard_snapshot_sha256=FAR_SHA,
            teacher_collection_index_sha256='236b13da6072a77b163e6081dac67b28b732d8094c84c0c79f68c1e7d6f85524',
            dataset_index_sha256=digest(output/'dataset/action_target_dataset_files.sha256'),
            training_index_sha256=digest(output/'training/training_files.sha256'),
            training_summary_sha256=digest(output/'training/summary.json'),
            training_status=training['status'],neural_input_dimension=84,wrapper_feature_dimension=90,
            arm_target_dimension=6,train_rows=300,validation_rows=200,training_families=3,validation_families=2,
            current_proposal_used_as_neural_input=False,
            new_component_closed_loop_validated=False,existing_PPO_or_CFM_retrained=False,
            old_successful_PPO_reference_unchanged=True,source_far_guard_used_for_fit=False,
            new_physics_rollouts=0,reserved_test_rollouts_executed=0,video_generated=False,
            scope='One offline proposal-independent learned action candidate. No new closed-loop insertion or safety evidence.')
        save(output/'action_target_training_job_summary.json',summary)
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat());save(output/'job_status.json',status)
        index_output(output)
        (diag/'LATEST_ACTION_TARGET_TRAINING_JOB.txt').write_text(str(output)+'\n',encoding='ascii')
        print('ACTION_TARGET_TRAINING_JOB_COMPLETE '+json.dumps(summary,allow_nan=False),flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=f'{type(error).__name__}: {error}')
        save(output/'job_status.json',status);print('ACTION_TARGET_TRAINING_PRESERVED: '+str(output),file=sys.stderr,flush=True);raise

if __name__=='__main__':main()

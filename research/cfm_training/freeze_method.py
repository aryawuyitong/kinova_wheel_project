#!/usr/bin/env python3
"""Freeze the accepted development filter without changing any project source.

This file uses only the Python standard library. It reads recorded evidence and
copies checkpoints/code; it never loads a tensor, scene, policy or optimizer.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil

TERMINAL_SHA='c3af51036b45729ed3a2ff9392f638371b206720316489f8707344d47ea9468f'
BASELINE_SHA='5b609bf06616ad279a8315604cff9de2f983dd21154d1127ed13a4b72ebc1629'
ACTION_AUDIT_SHA='1c7ac6a76929d81dc373efc19f2ce71f93486f18940a0a8c32eec2f0a5d61c1e'
PPO_SHA='cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'
RESIDUAL_SHA='a7ae5f878be1002bcd20093fe3b5980b4ccfd36c97727f8a0a8536595d9d6ab9'
MEAN_SHA='1c6952acff464360d2b93ccbf849a7a72d92a901a791360e52ab0bacdc711327'
CASES=('val_combined_neg','val_combined_pos')

def require(condition,message):
    if not condition:raise ValueError(message)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(path):
    def invalid(value):raise ValueError('Nonfinite JSON constant: '+value)
    return json.loads(Path(path).read_text(encoding='ascii'),parse_constant=invalid)

def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='ascii')

def declarations(index):
    result={}
    for line in Path(index).read_text(encoding='ascii').splitlines():
        sha,name=line.split('  ',1);relative=PurePosixPath(name)
        require(len(sha)==64 and all(c in '0123456789abcdef' for c in sha)
            and name not in result and name and not relative.is_absolute() and '..' not in relative.parts
            and relative.as_posix()==name and '\\' not in name,'Unsafe snapshot entry')
        result[name]=sha
    require(result,'Empty evidence index');return result

def verify_index(root,name,expected):
    root=Path(root).absolute();require(root.is_dir() and not root.is_symlink(),'Invalid source archive')
    root=root.resolve();index=root/name
    require(digest(index)==expected,'Source archive anchor differs: '+name)
    listed=declarations(index);actual=set()
    for path in root.rglob('*'):
        require(not path.is_symlink(),'Symlink in source archive')
        if path.is_file():actual.add(path.relative_to(root).as_posix())
    require(actual==set(listed)|{name},'Source archive coverage differs: '+name)
    for relative,sha in listed.items():require(digest(root/relative)==sha,'Changed source file: '+relative)
    return dict(directory=str(root),index_file=name,index_sha256=expected,files_verified=len(listed))

def freeze_index(root,name):
    root=Path(root)
    files=sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!=name)
    (root/name).write_text(''.join(digest(root/n)+'  '+n+'\n' for n in files),encoding='ascii')
    return digest(root/name)

def copy_bound(source,root,relative,expected=None):
    source=Path(source);target=Path(root)/relative
    require(source.is_file() and not source.is_symlink(),'Missing or symlinked frozen source')
    sha=digest(source);require(expected is None or sha==expected,'Frozen copy input differs: '+str(source))
    require(not target.exists(),'Frozen output must be fresh')
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    require(digest(target)==sha and digest(source)==sha,'Frozen copy/source changed')
    return dict(source=str(source),relative_output=relative,sha256=sha)

def accepted_learned_outcomes(summary):
    require(summary['status']=='complete' and summary['recording_valid'] is True
        and summary['completed_rollouts']==4 and summary['all_runtime_input_checks_passed'] is True
        and summary['all_prefix_comparisons_passed'] is True and summary['source_unchanged'] is True,
        'Terminal development evidence is incomplete')
    outcomes={}
    for case in CASES:
        metric=summary['cases'][case]['methods']['Learned_terminal_hold']
        require(metric['native_success_at_end'] is True and metric['final_is_grasped'] is True
            and metric['grasp_loss_controls']==[] and metric['reference_overlap_above_tol_frames']==0
            and metric['unknown_geometry_frames']==0 and metric['valid_geometry_frames']==1001
            and metric['peak_hub_net_force_N']==0. and metric['peak_leg_net_force_N']==0.
            and metric['late_stall_flag'] is False
            and metric['insertion_with_retained_grip_and_zero_measured_contact'] is True,
            'The selected development filter does not pass the declared empirical target: '+case)
        outcomes[case]=metric
    return outcomes

def create_freeze(project,terminal,baseline,action_audit,output):
    project=Path(project).resolve();output=Path(output).absolute()
    require(not output.exists() and not output.is_symlink() and output.is_relative_to(project/'runs/diagnostics'),
        'Use a fresh freeze folder inside the project diagnostics tree')
    archives={
        'terminal_trial':verify_index(terminal,'terminal_hold_trial_files.sha256',TERMINAL_SHA),
        'training_mean_baseline':verify_index(baseline,'training_mean_files.sha256',BASELINE_SHA),
        'action_audit':verify_index(action_audit,'action_filter_audit_files.sha256',ACTION_AUDIT_SHA)}
    require([archives[k]['files_verified'] for k in archives]==[355,307,21],'Frozen source file counts differ')
    terminal=Path(terminal).resolve();baseline=Path(baseline).resolve();action_audit=Path(action_audit).resolve()
    summary=read(terminal/'terminal_hold_trial_comparison.json');outcomes=accepted_learned_outcomes(summary)
    protocol=read(terminal/'protocol.json')
    require(protocol['source_baseline_snapshot_sha256']==BASELINE_SHA
        and protocol['source_action_audit_snapshot_sha256']==ACTION_AUDIT_SHA
        and protocol['ppo_checkpoint_sha256']==PPO_SHA and protocol['learned_checkpoint_sha256']==RESIDUAL_SHA
        and protocol['training_mean_pose_sha256']==MEAN_SHA
        and protocol['native_success_used_for_control_or_stopping'] is False
        and protocol['actual_wheel_pose_used_for_control'] is False
        and protocol['contact_force_used_for_control'] is False,
        'Method identity or runtime-input isolation differs')
    spec=protocol['terminal_hold_spec']
    require(spec['entry_estimated_worst_depth_mm']==6. and spec['entry_lateral_gate_mm']==2.
        and spec['entry_orientation_gate_deg']==2.,'Terminal method changed before freeze')
    config=read(terminal/'cases/val_combined_neg/rollouts/Learned_terminal_hold/run_config.json')
    dimensions=config['live_semantics']['model_dimensions']
    require(dimensions['actor_obs_dim']==dimensions['action_dim']==7
        and config['actor_input_mode']=='native_TCP' and config['privileged_wheel_pose_used'] is False,
        'The accepted PPO interface is not the declared native seven-dimensional interface')
    ppo=Path(config['checkpoint']).resolve()
    require(ppo.is_relative_to(project),'PPO checkpoint must belong to this project')
    output.mkdir(parents=True)
    copies=[]
    copies.append(copy_bound(ppo,output,'models/ppo_final_ckpt.pt',PPO_SHA))
    copies.append(copy_bound(terminal/'frozen_component/best_model.pt',output,'models/action_residual_best.pt',RESIDUAL_SHA))
    copies.append(copy_bound(terminal/'training_mean_calibration.json',output,'training_mean_calibration.json',
        protocol['training_mean_calibration_sha256']))
    copies.append(copy_bound(terminal/'runtime_calibration.json',output,'runtime_calibration.json',protocol['calibration_sha256']))
    for name in ('protocol.json','terminal_hold_trial_comparison.json','paired_metrics.csv','terminal_hold_trial_files.sha256'):
        copies.append(copy_bound(terminal/name,output,'terminal_evidence/'+name))
    for source_key,path in [('training_mean_baseline',baseline),('action_audit',action_audit)]:
        copies.append(copy_bound(path/archives[source_key]['index_file'],output,'source_indexes/'+archives[source_key]['index_file'],
            archives[source_key]['index_sha256']))
    for path in sorted((terminal/'sources').iterdir()):
        if path.is_file():copies.append(copy_bound(path,output,'filter_sources/'+path.name))
    save(output/'terminal_hold_spec.json',spec)
    contract=dict(condition_dimension=7,action_dimension=7,
        observation='Exact native TCP observation in fixture coordinates: position metres followed by unit quaternion wxyz',
        action='Normalized seven-dimensional environment-wrapper command: six arm coordinates and one gripper command',
        cfm_condition_fields=['native_TCP_observation_7'],
        excluded_condition_fields=['PPO proposal','PPO residual target','true wheel pose','case ID','split ID','native success','force'],
        teacher_target='Absolute actually executed seven-dimensional wrapper action; not action residual',
        gripper_semantics='The environment retains its existing forced-closed gripper override; the seventh wrapper coordinate is not evidence of learned physical grasp control',
        shared_proposal_interface_with_frozen_PPO=True,
        future_common_filter='The frozen filter may consume its existing declared proprioceptive history and the current proposer arm action for either policy',
        filter_unchanged_for_this_start=True)
    save(output/'policy_interface.json',contract)
    manifest=dict(status='frozen_development_filter',freeze_version='terminal_filter_before_cfm_v1',
        project_dir=str(project),sources=archives,teacher_job=protocol['teacher_job'],
        selected_filter='Learned_terminal_hold',ppo_checkpoint_sha256=PPO_SHA,
        action_residual_checkpoint_sha256=RESIDUAL_SHA,training_mean_pose_sha256=MEAN_SHA,
        training_mean_calibration_sha256=protocol['training_mean_calibration_sha256'],
        terminal_hold_spec=spec,policy_interface=contract,copied_files=copies,
        selected_development_outcomes=outcomes,native_success_threshold_mm=8.,
        native_success_is_not_zero_gap_seating=True,
        observed_terminal_hold_controls={case:outcomes[case]['terminal_hold_controls'] for case in CASES},
        estimated_alignment_gate_is_not_an_actual_alignment_acceptance_threshold=True,
        source_mean_calibration_unchanged=True,new_source_rollouts_executed=0,
        held_out_test_rollouts_executed=0,new_training_runs=0,
        future_policy_training='New CFM proposer only; freeze does not train or execute it',
        limitations=['Two development starts only; no independent new-start claim',
            'Finite nominal geometry and empirical terminal hold, not a safety certificate',
            'Negative final actual lateral error is about 2.467 mm; the 2 mm filter gate applies to the estimate, not a newly imposed actual-state success criterion',
            'Terminal hold was observed for four controls in the negative case and one control in the positive case; long-duration stability is untested',
            'Zero measured net contact force is not a hardware force-safety guarantee'],
        source_project_modified=False)
    save(output/'method_freeze.json',manifest)
    for descriptor in archives.values():verify_index(descriptor['directory'],descriptor['index_file'],descriptor['index_sha256'])
    freeze_index(output,'method_freeze_files.sha256')
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project-dir','terminal-trial','baseline-run','action-audit-job','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();result=create_freeze(a.project_dir,a.terminal_trial,a.baseline_run,a.action_audit_job,a.output_dir)
    print('METHOD_FREEZE_COMPLETE '+json.dumps(dict(directory=str(a.output_dir),status=result['status'],
        files_verified={k:v['files_verified'] for k,v in result['sources'].items()},
        selected_filter=result['selected_filter'],new_source_rollouts_executed=0)),flush=True)

if __name__=='__main__':main()

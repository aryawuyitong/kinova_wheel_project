#!/usr/bin/env python3
"""Verify a downloaded six-rollout validation job using the standard library."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil

CASES = ('val_combined_neg', 'val_combined_pos')
METHODS = ('PPO_only_runtime', 'Classical_runtime', 'Learned_runtime')
PPO_SHA = 'cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'
LEARNED_SHA = 'a7ae5f878be1002bcd20093fe3b5980b4ccfd36c97727f8a0a8536595d9d6ab9'
HEX = re.compile(r'^[0-9a-f]{64}$')


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    def invalid(value):
        raise ValueError('Nonfinite JSON constant: '+value)
    return json.loads(Path(path).read_text(encoding='ascii'), parse_constant=invalid)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='ascii').splitlines() if line.strip()]


def verify_snapshot(root, expected):
    root = Path(root).absolute()
    require(root.is_dir() and not root.is_symlink(), 'Invalid local validation directory')
    root = root.resolve()
    index = root/'validation_job_files.sha256'
    require(HEX.fullmatch(expected) and index.is_file() and not index.is_symlink()
            and digest(index) == expected, 'Validation snapshot differs from remote anchor')
    declared = {}
    for line in index.read_text(encoding='ascii').splitlines():
        require(len(line)>66 and line[64:66]=='  ' and HEX.fullmatch(line[:64]), 'Invalid validation snapshot line')
        name = line[66:]
        relative = PurePosixPath(name)
        require(name and not relative.is_absolute() and '..' not in relative.parts and '\\' not in name
                and relative.as_posix()==name and name not in declared and name!=index.name,
                'Unsafe or duplicate validation snapshot path')
        declared[name] = line[:64]
    actual = set()
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'Symlink in validation backup')
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    require(actual==set(declared)|{index.name}, 'Validation file coverage differs')
    for name, sha in declared.items():
        require(digest(root/name)==sha, 'Validation file SHA differs: '+name)
    return declared


def verify(root, expected):
    root = Path(root).absolute()
    declared = verify_snapshot(root, expected)
    root = root.resolve()
    summary = read(root/'validation_summary.json')
    require(read(root/'job_status.json')['status']=='complete' and summary['status']=='complete', 'Validation job is incomplete')
    require(summary['validation_cases']==list(CASES) and summary['methods']==list(METHODS)
            and summary['controls_per_rollout']==100 and summary['physics_samples_per_rollout']==1000,
            'Expected exactly two validation cases and three methods')
    require(summary['checkpoint_sha256']==PPO_SHA and summary['learned_checkpoint_sha256']==LEARNED_SHA
            and summary['all_runtime_input_checks_passed'] is True
            and summary['all_frozen_source_hashes_unchanged'] is True
            and summary['reserved_test_rollouts_executed']==0, 'Frozen source or runtime boundary checks differ')
    require(digest(root/'frozen_component/best_model.pt')==LEARNED_SHA, 'Frozen component file differs')
    with (root/'paired_metrics.csv').open(newline='') as stream:
        metric_rows = list(csv.DictReader(stream))
    require(len(metric_rows)==6 and {(r['case'],r['variant']) for r in metric_rows}=={(c,m) for c in CASES for m in METHODS},
            'Validation metric-row coverage differs')
    for case in CASES:
        result = summary['cases'][case]
        require(read(root/'cases'/case/'comparison.json')==result
                and result['condition']['id']==case and result['condition']['split']=='validation'
                and result['matched_reset'] is True and result['matched_before_first_changed_action'] is True,
                'Case reset, prefix or summary binding differs: '+case)
        configs = {}
        for method in METHODS:
            folder = root/'cases'/case/'rollouts'/method
            frames = [r for r in rows(folder/'rollout.jsonl') if r.get('event')=='frame']
            actions = rows(folder/'filter_actions.jsonl')
            actors = rows(folder/'actor_inputs.jsonl')
            applied = rows(folder/'measurements/evaluation/controls.jsonl')
            require([r['step'] for r in frames]==list(range(101)) and
                    [r['control'] for r in actions]==[r['control'] for r in actors]==
                    [r['control_id'] for r in applied]==list(range(1,101)),
                    'Incomplete action/state coverage: '+method)
            config = read(folder/'run_config.json')
            require(config['runtime_variant']==method and config['privileged_wheel_pose_used'] is False
                    and config['actor_input_mode']=='native_TCP', 'Runtime input declaration differs')
            configs[method] = config
            previous = [0.]*6
            for k, (action, actor) in enumerate(zip(actions,actors)):
                require(actor['input_unchanged'] is True and actor['actor_input']==actor['environment_observation']==frames[k]['observation'],
                        'Native actor input differs from the pre-action state')
                packet = action['runtime_observation']
                require(set(packet)=={'tcp_world_p_qwxyz','joint_positions','previous_arm','ppo_arm'}
                        and packet['tcp_world_p_qwxyz']==frames[k]['tcp_pose_p_qwxyz']
                        and packet['joint_positions']==frames[k]['joint_positions']
                        and packet['previous_arm']==previous and packet['ppo_arm']==action['ppo_proposal'][:6],
                        'Observable state or student-executed command history differs')
                wrapped = applied[k]['action_at_wrapper']
                while isinstance(wrapped,list) and len(wrapped)==1 and isinstance(wrapped[0],list):
                    wrapped = wrapped[0]
                require(action['executed_action']==wrapped and action['ppo_proposal']==frames[k+1]['action']
                        and action['executed_action'][6]==action['ppo_proposal'][6],
                        'Executed-command, proposal or gripper binding differs')
                previous = action['executed_action'][:6]
            metric = result['methods'][method]
            require(metric['native_success_at_end'] is frames[-1]['native_success'], 'Final outcome differs from saved control100')
            require(metric['valid_geometry_frames']+metric['unknown_geometry_frames']==1001,
                    'Invalid evaluation geometry coverage')
            row = next(r for r in metric_rows if (r['case'],r['variant'])==(case,method))
            for key in ('native_success_at_end','late_stall_flag'):
                require(row[key]==str(metric[key]), 'Boolean metric binding differs: '+key)
            for key in ('worst_depth_at_end_mm','worst_lateral_at_end_mm','peak_hub_net_force_N',
                        'reference_overlap_above_tol_frames','unknown_geometry_frames'):
                require(math.isclose(float(row[key]),float(metric[key]),rel_tol=1e-12,abs_tol=1e-12),
                        'Numeric metric binding differs: '+key)
        for key in ('runtime_filter_config','runtime_screen_parameters'):
            require(configs['Classical_runtime'][key]==configs['Learned_runtime'][key],
                    'Classical and learned methods did not share the same check/fallback settings')
    assets = read(root/'report_assets/assets_manifest.json')
    require(assets['closed_loop'] is True and assets['validation_cases']==list(CASES)
            and assets['methods']==list(METHODS), 'Report assets reference another experiment')
    for name,sha in assets['files_sha256'].items():
        require(Path(name).name==name and digest(root/'report_assets'/name)==sha, 'Report-asset binding differs')
    return dict(status='verified', verified_utc=datetime.now(timezone.utc).isoformat(), directory=str(root),
        files_verified=len(declared), exact_file_set=True, validation_conditions=2, rollouts=6,
        learned_checkpoint_sha256=LEARNED_SHA, reserved_test_rollouts_executed=0,
        outcomes={case:{method:summary['cases'][case]['methods'][method]['native_success_at_end'] for method in METHODS} for case in CASES},
        scope='Integrity and matched runtime validation checks; outcomes are retained even when all methods fail.')


def presentation_copy(root, output, expected):
    root, output = Path(root).resolve(), Path(output).absolute()
    require(not output.exists() and not output.is_relative_to(root) and not root.is_relative_to(output),
            'Presentation output must be fresh and outside the immutable archive')
    output.mkdir(parents=True)
    names = ['validation_summary.json','paired_metrics.csv','protocol.json',
             'report_assets/assets_manifest.json','report_assets/validation_task_progress.png',
             'report_assets/validation_force_and_overlap.png','report_assets/per_control_metrics.csv']
    copied = {}
    for name in names:
        destination = output/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/name, destination)
        require(digest(root/name)==digest(destination), 'Presentation copy differs')
        copied[name] = digest(destination)
    (output/'presentation_sources.json').write_text(json.dumps(dict(source_archive=str(root),
        source_snapshot_sha256=expected, copied_files_sha256=copied, visual_review='pending',
        report_section='Matched runtime-only closed-loop validation; all task outcomes retained'),indent=2)+'\n',encoding='ascii')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--expected-manifest-sha256', required=True)
    parser.add_argument('--presentation-dir', type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.expected_manifest_sha256)
    if args.presentation_dir:
        presentation_copy(args.root, args.presentation_dir, args.expected_manifest_sha256)
        report['presentation_directory'] = str(args.presentation_dir)
    print('MAC_RUNTIME_VALIDATION_BACKUP_OK '+json.dumps(report), flush=True)

#!/usr/bin/env python3
"""Independently verify archived terminal-hold trials using standard libraries.

This reads saved evidence only. It performs no physics, model inference,
training, checkpoint deserialization, geometry execution or network access.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil

import verify_training_mean as old

CASES = old.CASES
METHODS = ('Classical_terminal_hold', 'Learned_terminal_hold')
BASELINE_METHODS = dict(zip(METHODS, old.METHODS))
INDEX = 'terminal_hold_trial_files.sha256'
BASELINE_SHA = '5b609bf06616ad279a8315604cff9de2f983dd21154d1127ed13a4b72ebc1629'
ACTION_AUDIT_SHA = '1c7ac6a76929d81dc373efc19f2ce71f93486f18940a0a8c32eec2f0a5d61c1e'
VERSION = 'training_mean_terminal_active_hold_v1'
require, digest, read, rows = old.require, old.digest, old.read, old.rows


def declarations(path):
    result = {}
    for line in Path(path).read_text(encoding='ascii').splitlines():
        sha, name = line[:64], line[66:]
        rel = PurePosixPath(name)
        require(line[64:66] == '  ' and len(sha) == 64
                and all(c in '0123456789abcdef' for c in sha)
                and name and name not in result and rel.as_posix() == name
                and not rel.is_absolute() and '..' not in rel.parts
                and '\\' not in name, 'Invalid snapshot declaration')
        result[name] = sha
    require(result, 'Empty snapshot')
    return result


def verify_snapshot(root, expected):
    root = Path(root).absolute()
    require(root.is_dir() and not root.is_symlink(), 'Invalid archive root')
    root = root.resolve()
    index = root/INDEX
    require(index.is_file() and digest(index) == expected, 'New archive anchor differs')
    listed = declarations(index)
    actual = set()
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'Symlink inside archive')
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    require(actual == set(listed) | {INDEX}, 'Archive file-set coverage differs')
    for name, expected_sha in listed.items():
        require(digest(root/name) == expected_sha, 'Changed evidence file: '+name)
    return listed


def verify_baseline_sources(root):
    folder = root/'source_baseline'
    index = folder/'training_mean_files.sha256'
    require(digest(index) == BASELINE_SHA, 'Original four-run snapshot anchor differs')
    original = declarations(index)
    copied = {}
    for name in ('training_mean_comparison.json', 'protocol.json', 'training_mean_calibration.json'):
        require(digest(folder/name) == original.get(name), 'Copied baseline metadata differs: '+name)
        copied['source_baseline/'+name] = original[name]
    for case in CASES:
        for method in METHODS:
            previous = BASELINE_METHODS[method]
            for name in ('rollout.jsonl', 'filter_actions.jsonl', 'run_config.json', 'reset_snapshot.json'):
                relative = f'baseline_reference/{case}/{method}/{name}'
                source = f'cases/{case}/rollouts/{previous}/{name}'
                require(digest(root/relative) == original.get(source),
                        'Copied baseline is not bound to original index: '+relative)
                copied[relative] = original[source]
    calibration = read(folder/'training_mean_calibration.json')
    require(calibration['mean_grasp_tcp_p_qwxyz'] == old.TRAINING_MEAN7
            and calibration['training_mean_pose_sha256'] == old.TRAINING_MEAN_POSE_SHA
            and calibration['development_used_to_fit_mean'] is False,
            'Frozen training-mean identity differs')
    return read(folder/'training_mean_comparison.json'), copied, digest(folder/'training_mean_calibration.json')


def verify_action_audit_source(root):
    folder = root/'source_action_audit'
    indices = list(folder.glob('*.sha256'))
    require(len(indices) == 1 and digest(indices[0]) == ACTION_AUDIT_SHA,
            'Recorded-state action-audit snapshot anchor differs')
    original = declarations(indices[0])
    files = [p for p in folder.iterdir() if p.is_file() and p != indices[0]]
    require(files, 'Missing copied action-audit summary')
    for path in files:
        candidates = [name for name in original if PurePosixPath(name).name == path.name]
        require(len(candidates) == 1 and digest(path) == original[candidates[0]],
                'Copied action-audit metadata differs: '+path.name)


def numeric_equal(left, right, tolerance=2e-6):
    if isinstance(right, list):
        return (isinstance(left, list) and len(left) == len(right)
                and all(numeric_equal(a, b, tolerance) for a, b in zip(left, right)))
    if type(right) in (int, float) and not isinstance(right, bool):
        return type(left) in (int, float) and math.isfinite(left) and abs(left-right) <= tolerance
    return left == right


def independent_native_state(wheel, seated):
    """Recompute the existing five-hole native predicate from recorded poses.

    Constants match the pinned task: 30 mm bolt circle, 15 mm mid-thickness,
    8 mm depth success, and the 25 mm axial / 8 mm lateral penetration heuristic.
    Reference mesh overlap remains a separate saved evaluation measurement.
    """
    relative = old.compose(old.inverse(seated), wheel)
    target = [[.03*math.cos(math.radians(90+72*k)),
               .03*math.sin(math.radians(90+72*k)), .015] for k in range(5)]
    holes = [old.compose(relative, p+[1., 0., 0., 0.])[:3] for p in target]
    errors = []
    for hole in holes:
        peg = min(target, key=lambda p: sum((a-b)**2 for a, b in zip(hole, p)))
        errors.append([a-b for a, b in zip(hole, peg)])
    penetrating = any(abs(e[2]) < .025 and math.hypot(e[0], e[1]) > .008 for e in errors)
    depth = max(abs(e[2]) for e in errors)
    if penetrating:
        depth = max(depth, .040)
    return dict(worst_depth_mm=1000*depth,
                worst_align_dist_mm=1000*max(math.hypot(e[0], e[1]) for e in errors),
                native_success=depth <= .008 and not penetrating)


def verify_terminal_log(actions, config):
    spec = config['terminal_hold_spec']
    require(spec['entry_estimated_worst_depth_mm'] == 6.
            and spec['entry_lateral_gate_mm'] == 2.
            and spec['entry_orientation_gate_deg'] == 2., 'Predeclared terminal gates differ')
    entry, target, admitted, fallback = None, None, [], []
    for action in actions:
        k = action['control']; state = action['estimated_state']
        eligible = (state['estimated_worst_depth_mm'] <= 6.
                    and state['estimated_worst_lateral_mm'] <= 2.
                    and state['estimated_orientation_error_deg'] <= 2.)
        if entry is None and eligible:
            entry, target = k, action['runtime_observation']['tcp_world_p_qwxyz']
        terminal = action['terminal_hold_state']
        require(terminal['active'] is (entry is not None)
                and terminal['entry_control'] == entry
                and terminal['target_tcp_world_p_qwxyz'] == target,
                'Terminal latch timing or target differs from runtime state')
        if entry is None:
            require(action['phase'] != 'terminal_hold', 'Premature terminal phase')
        else:
            require(action['phase'] == 'terminal_hold'
                    and terminal['native_success_used'] is False
                    and terminal['actual_wheel_pose_used'] is False
                    and terminal['contact_force_used'] is False,
                    'Terminal latch released or used evaluation-only information')
            require(action['decision'] in ('terminal_active_hold', 'terminal_fallback_zero_checked',
                                           'terminal_fallback_zero_unresolved'),
                    'Undeclared terminal action choice')
            if action['decision'] == 'terminal_active_hold':
                require(terminal['active_hold_candidate_admitted'] is True
                        and action['selected_check']['passed'] is True,
                        'Active hold executed without a passing final check')
                admitted.append(k)
            else:
                require(terminal['active_hold_candidate_admitted'] is False,
                        'Rejected active hold was marked admitted')
                fallback.append(k)
    return dict(terminal_entry_control=entry, target_tcp_world_p_qwxyz=target,
                terminal_controls=list(range(entry, 101)) if entry is not None else [],
                admitted_active_hold_controls=admitted, terminal_fallback_controls=fallback)


def verify_prefix(old_frames, old_actions, frames, actions, entry, classical):
    checked = 100 if entry is None else entry-1
    frame_keys = ('observation', 'joint_positions', 'tcp_pose_p_qwxyz',
                  'wheel_pose_p_qwxyz', 'hub_pose_p_qwxyz', 'leg_pose_p_qwxyz')
    for k in range(checked+1):
        for key in frame_keys:
            require(numeric_equal(frames[k][key], old_frames[k][key]),
                    f'Measured prefix differs at frame {k}: {key}')
        require(frames[k]['native_success'] == old_frames[k]['native_success']
                and frames[k]['is_grasped'] == old_frames[k]['is_grasped'],
                'Prefix task or grip label differs')
    for k in range(checked):
        require(numeric_equal(actions[k]['executed_action'], old_actions[k]['executed_action'])
                and numeric_equal(actions[k]['ppo_proposal'], old_actions[k]['ppo_proposal'])
                and actions[k]['decision'] == old_actions[k]['decision']
                and actions[k]['phase'] == old_actions[k]['phase'],
                'Prefix proposal or executed action differs')
    first = next((k+1 for k, (a, b) in enumerate(zip(actions, old_actions))
                  if not numeric_equal(a['executed_action'], b['executed_action'])), None)
    require(first == entry, 'First action change does not equal runtime terminal entry')
    require(not classical or entry is None, 'Classical non-trigger regression unexpectedly entered hold')
    return dict(checked_controls=checked, matched_prefix_before_terminal_entry=True,
                terminal_entry_control=entry, first_action_difference=first,
                full_baseline_reproduction_expected=classical)


def verify_run(run, method, metric, baseline_folder, calibration_sha):
    config = read(run/'run_config.json'); previous = read(baseline_folder/'run_config.json')
    learned = method == METHODS[1]
    require(config['estimated_pose_method'] == method and config['runtime_method_version'] == VERSION
            and config['runtime_variant'] == ('Learned_runtime' if learned else 'Classical_runtime')
            and config['actor_input_mode'] == 'native_TCP'
            and config['privileged_wheel_pose_used'] is False
            and config['extra_actor_observations'] is False
            and config['runtime_decision_ground_truth_access'] is False
            and config['native_success_used_for_control_or_stopping'] is False
            and config['grasp_estimator_used_for_control'] is False
            and config['fixed_training_mean_used_for_control'] is True
            and config['learned_component_used_for_control'] is learned,
            'Runtime information contract or terminal variant differs')
    for key in ('checkpoint_sha256', 'learned_component_checkpoint_sha256', 'effective_env_kwargs',
                'runtime_variant', 'runtime_filter_config', 'runtime_fixture_world_p_qwxyz',
                'runtime_screen_parameters', 'training_mean_calibration_sha256',
                'training_mean_pose_sha256', 'fixed_grasp_tcp_p_qwxyz', 'reset_override_options',
                'asset_sha256', 'control_horizon', 'sim_freq', 'control_freq'):
        require(config[key] == previous[key], 'Frozen source/baseline configuration differs: '+key)
    require(config['checkpoint_sha256'] == old.PPO_SHA
            and config['learned_component_checkpoint_sha256'] == old.RESIDUAL_SHA
            and config['training_mean_calibration_sha256'] == calibration_sha
            and config['training_mean_pose_sha256'] == old.TRAINING_MEAN_POSE_SHA
            and config['fixed_grasp_tcp_p_qwxyz'] == old.TRAINING_MEAN7,
            'Frozen PPO, residual or mean changed')
    old.compare_reset_snapshots(read(baseline_folder/'reset_snapshot.json'), read(run/'reset_snapshot.json'))
    frames = [r for r in rows(run/'rollout.jsonl') if r.get('event') == 'frame']
    actions = rows(run/'filter_actions.jsonl'); actors = rows(run/'actor_inputs.jsonl')
    controls = rows(run/'measurements/evaluation/controls.jsonl')
    require([f['step'] for f in frames] == list(range(101))
            and [a['control'] for a in actions] == [a['control'] for a in actors]
            == [a['control_id'] for a in controls] == list(range(1, 101)), 'Incomplete control/frame recording')
    evaluation = read(run/'evaluation_summary.json')
    require(evaluation['status'] == 'complete' and evaluation['verification']['passed'] is True
            and not evaluation['errors'] and evaluation['controls_completed'] == 100
            and evaluation['physics_samples'] == 1000 and evaluation['completed_episodes'] == 1,
            'Incomplete closed-loop recording')
    previous_arm = [0.]*6
    for k, (action, actor, control) in enumerate(zip(actions, actors, controls)):
        packet = action['runtime_observation']
        require(set(packet) == {'tcp_world_p_qwxyz', 'joint_positions', 'previous_arm', 'ppo_arm'}
                and packet['tcp_world_p_qwxyz'] == frames[k]['tcp_pose_p_qwxyz']
                and packet['joint_positions'] == frames[k]['joint_positions']
                and packet['previous_arm'] == previous_arm
                and packet['ppo_arm'] == action['ppo_proposal'][:6], 'Runtime packet history/state differs')
        require(actor['input_unchanged'] is True
                and actor['actor_input'] == actor['environment_observation']
                == frames[k]['observation'] == action['native_actor_input'], 'Native PPO input differs')
        applied = old.flattened(control['action_at_wrapper'])
        require(applied == action['executed_action']
                and applied[6] == action['ppo_proposal'][6]
                and action['ppo_proposal'] == frames[k+1]['action'], 'Actual executed action/gripper differs')
        feature = []
        for lag in range(3):
            state = k-lag
            if state < 0:
                feature += [0.]*28
            else:
                feature += frames[state]['observation'] + frames[state]['joint_positions']
                feature += actions[state-1]['executed_action'][:6] if state else [0.]*6
                feature += [1., float(state >= 1)]
        expected = list(map(old.f32, feature+action['ppo_proposal'][:6]))
        require(action['runtime_features_90'] == expected, 'Causal feature history differs')
        estimate = action['runtime_grasp_estimate']
        require(estimate['estimator_kind'] == 'training_mean'
                and estimate['pose_features84'] == expected[:84]
                and estimate['grasp_p_qwxyz'] == old.TRAINING_MEAN7
                and estimate['ground_truth_used_for_estimation'] is False
                and estimate['pose_model_used_for_control'] is False,
                'Frozen runtime grasp prior differs')
        estimated_wheel = old.compose(packet['tcp_world_p_qwxyz'], old.TRAINING_MEAN7)
        stored = action['estimated_state']['wheel_world_p_qwxyz']
        require(numeric_equal(stored[:3], estimated_wheel[:3], 1e-7)
                and min(sum((a-b)**2 for a,b in zip(stored[3:],estimated_wheel[3:])),
                        sum((a+b)**2 for a,b in zip(stored[3:],estimated_wheel[3:]))) < 1e-12,
                'Estimated wheel is not composed from the runtime TCP and fixed TRAIN mean')
        previous_arm = applied[:6]
    terminal = verify_terminal_log(actions, config)
    old_frames = [r for r in rows(baseline_folder/'rollout.jsonl') if r.get('event') == 'frame']
    prefix = verify_prefix(old_frames, rows(baseline_folder/'filter_actions.jsonl'), frames, actions,
                           terminal['terminal_entry_control'], not learned)
    raw = old.physics_rows(run)
    resets = rows(run/'measurements/evaluation/resets.jsonl')
    require(len(resets) == 1, 'Expected one measured reset')
    reset_poses = old.flattened(resets[0]['poses_p_qwxyz'])
    require(len(reset_poses) == 21, 'Invalid measured initial actor poses')
    for j, name in enumerate(('wheel', 'hub', 'leg')):
        require(numeric_equal(frames[0][name+'_pose_p_qwxyz'], reset_poses[j*7:j*7+7]),
                'Initial replay pose differs from measured physics reset')
    for k, frame in enumerate(frames[1:], 1):
        for j, name in enumerate(('wheel', 'hub', 'leg')):
            require(frame[name+'_pose_p_qwxyz'] == list(raw[k*10-1][j*7:j*7+7]),
                    'Recorded actor pose differs from raw physics')
    fixture = config['runtime_fixture_world_p_qwxyz']
    for frame in frames:
        native = independent_native_state(frame['wheel_pose_p_qwxyz'], fixture)
        require(abs(frame['worst_depth_mm']-native['worst_depth_mm']) <= .0002
                and abs(frame['worst_align_dist_mm']-native['worst_align_dist_mm']) <= .0002,
                'Native depth/lateral metric differs from independent five-hole geometry')
        require(frame['native_success'] is native['native_success'], 'Native success predicate differs')
    recomputed = old.independent_metrics(frames, raw, rows(run/'reference_geometry.jsonl'), fixture)
    for key, value in recomputed.items():
        old.close(metric[key], value, key)
    accepted = bool(recomputed['native_success_at_end'] and not recomputed['reference_overlap_above_tol_frames']
                    and not recomputed['unknown_geometry_frames'] and not recomputed['late_stall_flag'])
    zero = recomputed['peak_hub_net_force_N'] == recomputed['peak_leg_net_force_N'] == 0.
    safe = False if not recomputed['native_success_at_end'] or recomputed['reference_overlap_above_tol_frames'] else (
        None if recomputed['unknown_geometry_frames'] else True)
    require(metric['native_success_without_sampled_overlap'] is safe,
            'Unknown geometry was promoted to successful clear insertion')
    require(metric['task_acceptance_passed'] is accepted
            and metric['zero_measured_contact_force'] is zero
            and metric['force_damage_limit_N'] is None
            and metric['insertion_with_retained_grip_and_zero_measured_contact'] is bool(accepted
                 and recomputed['final_is_grasped'] and not recomputed['grasp_loss_controls'] and zero),
            'Combined task/grip/force outcome differs')
    terminal_metrics = dict(terminal_entry_control=terminal['terminal_entry_control'],
        terminal_hold_controls=len(terminal['terminal_controls']),
        terminal_active_hold_admitted_controls=len(terminal['admitted_active_hold_controls']),
        terminal_fallback_controls=len(terminal['terminal_fallback_controls']),
        terminal_target_tcp_world_p_qwxyz=terminal['target_tcp_world_p_qwxyz'])
    for key, value in terminal_metrics.items():
        old.close(metric[key], value, key)
    recomputed.update(terminal_metrics)
    return config, recomputed, terminal, prefix


def verify(root, expected):
    root = Path(root).absolute(); listed = verify_snapshot(root, expected); root = root.resolve()
    baseline, copied, calibration_sha = verify_baseline_sources(root)
    verify_action_audit_source(root)
    protocol = read(root/'protocol.json'); summary = read(root/'terminal_hold_trial_comparison.json')
    require(protocol['baseline_reference_files_sha256'] == copied,
            'Copied baseline path/hash map differs from independently verified original index')
    require(summary['status'] == 'complete' and summary['completed_rollouts'] == 4
            and set(summary['cases']) == set(CASES), 'Incomplete four-rollout terminal comparison')
    require(summary['optimizer_updates'] == summary['reserved_test_rollouts_executed'] == 0
            and summary['native_success_used_for_control_or_stopping'] is False
            and summary['actual_wheel_pose_used_for_control'] is False
            and summary['contact_force_used_for_control'] is False
            and summary['all_runtime_input_checks_passed'] is True
            and summary['source_unchanged'] is True
            and summary['new_network_training'] is False
            and summary['force_damage_limit_N'] is None
            and summary['runtime_filter_ready'] is False
            and summary['safety_guarantee'] is False,
            'Training, prospective tests or native-success control scope differs')
    require(summary['source_baseline_snapshot_sha256'] == protocol['source_baseline_snapshot_sha256'] == BASELINE_SHA
            and summary['source_action_audit_snapshot_sha256'] == protocol['source_action_audit_snapshot_sha256'] == ACTION_AUDIT_SHA
            and summary['runtime_method_version'] == protocol['method_version'] == VERSION
            and summary['checkpoint_sha256'] == protocol['ppo_checkpoint_sha256'] == old.PPO_SHA
            and summary['learned_checkpoint_sha256'] == protocol['learned_checkpoint_sha256'] == old.RESIDUAL_SHA
            and summary['training_mean_pose_sha256'] == protocol['training_mean_pose_sha256'] == old.TRAINING_MEAN_POSE_SHA
            and digest(root/'frozen_component/best_model.pt') == old.RESIDUAL_SHA
            and protocol['optimizer_updates'] == protocol['reserved_test_rollouts_executed'] == 0
            and protocol['automatic_tuning'] is False
            and protocol['actual_wheel_pose_used_for_control'] is False
            and protocol['native_success_used_for_control_or_stopping'] is False
            and protocol['contact_force_used_for_control'] is False,
            'Source, method or model identity differs from the predeclared terminal comparison')
    table = list(csv.DictReader((root/'paired_metrics.csv').open(newline='')))
    require(len(table) == 4 and {(r['case'], r['method']) for r in table}
            == {(c, m) for c in CASES for m in METHODS}, 'Paired metrics CSV coverage differs')
    report = {}
    for case in CASES:
        case_summary = summary['cases'][case]
        report[case] = {}
        configs = []
        for method in METHODS:
            metric = case_summary['methods'][method]
            require(case_summary['baseline_methods'][method]
                    == baseline['cases'][case]['methods'][BASELINE_METHODS[method]],
                    'Reported original comparison metric differs from pinned baseline')
            config, values, terminal, prefix = verify_run(root/'cases'/case/'rollouts'/method, method, metric,
                root/'baseline_reference'/case/method, calibration_sha)
            configs.append(config)
            require(case_summary['prefix_comparisons'][method] == prefix,
                    'Reported prefix comparison differs from actual recorded states/actions')
            entry = next(r for r in table if (r['case'], r['method']) == (case, method))
            for key, value in values.items():
                if key not in entry:
                    continue
                if value is None:
                    require(entry[key] in ('', 'None', 'null'), 'CSV null outcome differs')
                elif type(value) is bool:
                    require(entry[key] == str(value), 'CSV Boolean outcome differs')
                elif isinstance(value, list):
                    require(json.loads(entry[key]) == value, 'CSV grasp losses differ')
                else:
                    old.close(float(entry[key]), value, 'CSV '+key)
            report[case][method] = dict(metrics=values, terminal=terminal, prefix=prefix)
        for key in ('terminal_hold_spec', 'runtime_filter_config', 'runtime_screen_parameters',
                    'fixed_grasp_tcp_p_qwxyz', 'runtime_fixture_world_p_qwxyz'):
            require(configs[0][key] == configs[1][key], 'Common terminal/check configuration differs: '+key)
        old.compare_reset_snapshots(read(root/'cases'/case/'rollouts'/METHODS[0]/'reset_snapshot.json'),
                                    read(root/'cases'/case/'rollouts'/METHODS[1]/'reset_snapshot.json'))
    return dict(status='verified', verified_utc=datetime.now(timezone.utc).isoformat(), directory=str(root),
                files_verified=len(listed), source_baseline_snapshot_sha256=BASELINE_SHA,
                source_action_audit_snapshot_sha256=ACTION_AUDIT_SHA,
                rollouts=4, controls_per_rollout=100, physics_samples_per_rollout=1000,
                geometry_states_per_rollout=1001, force_integral_sample_period_s=1./200,
                independently_recomputed_native_geometry=True, outcomes=report,
                reserved_test_rollouts_executed=0, video_recorded=False,
                scope='Integrity of one bounded development terminal-hold comparison; no video or general safety guarantee')


def presentation_copy(root, destination, report):
    root, destination = Path(root).resolve(), Path(destination).absolute()
    require(not destination.exists() and not destination.is_relative_to(root)
            and not root.is_relative_to(destination), 'Use a new independent presentation folder')
    destination.mkdir(parents=True)
    copied = {}
    for name in ('terminal_hold_trial_comparison.json', 'paired_metrics.csv', 'protocol.json'):
        target = destination/name; shutil.copy2(root/name, target)
        require(digest(target) == digest(root/name), 'Presentation copy differs')
        copied[name] = digest(target)
    (destination/'presentation_sources.json').write_text(json.dumps(dict(source_archive=str(root),
        copied_files_sha256=copied, numerical_verification=report), indent=2, allow_nan=False)+'\n', encoding='ascii')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--expected-manifest-sha256', required=True)
    parser.add_argument('--presentation-dir', type=Path)
    args = parser.parse_args()
    result = verify(args.root, args.expected_manifest_sha256)
    if args.presentation_dir:
        presentation_copy(args.root, args.presentation_dir, result)
        result['presentation_directory'] = str(args.presentation_dir)
    print('MAC_TERMINAL_HOLD_TRIAL_BACKUP_OK '+json.dumps(result), flush=True)

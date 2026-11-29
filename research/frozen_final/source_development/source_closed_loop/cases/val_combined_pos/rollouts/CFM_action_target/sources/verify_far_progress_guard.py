#!/usr/bin/env python3
"""Verify four far-approach guard trials from saved evidence, with no inference.

Uses the standard library only. It checks immutable source archives, actor input
and execution binding, the narrow 0.1 mm admission rule, measured task outcomes,
and recorded-state prefixes. It starts no physics, neural computation or CAD.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import saved_measurement_checks as measured
import verify_cfm_closed_loop as cfm_backup
from far_guard_checks import inward_mm

CASES = ('val_combined_neg', 'val_combined_pos')
METHODS = ('PPO_far_guard', 'CFM_far_guard')
PPO_SOURCE_SHA = 'c3af51036b45729ed3a2ff9392f638371b206720316489f8707344d47ea9468f'
CFM_SOURCE_SHA = '9d47b74d693cde3c58e92132ef4f4fa422c29647e9f3def528050965505d5c15'
PPO_SHA = cfm_backup.PPO_SHA
CFM_SHA = cfm_backup.CFM_SHA
RESIDUAL_SHA = cfm_backup.RESIDUAL_SHA
MEAN_SHA = cfm_backup.MEAN_SHA
MEAN7 = cfm_backup.MEAN7
INDEX = 'far_progress_guard_files.sha256'
require, digest, read, rows = measured.require, measured.digest, measured.read, measured.rows


def verify_ppo_execution(frames, actions, actors, trace, controls, config):
    expected = list(range(1, 101))
    require([f['step'] for f in frames] == list(range(101))
        and [a['control'] for a in actions] == [a['control'] for a in actors]
        == [t['control_id'] for t in trace] == [c['control_id'] for c in controls] == expected,
        'PPO control/frame coverage differs')
    low, high = config['native_action_low7'], config['native_action_high7']
    require(low[:6] == [-1.] * 6 and high[:6] == [1.] * 6 and low[6] == 0.
        and abs(high[6] - .8) < 1e-6, 'Native action bounds differ')
    previous = [0.] * 6
    changed = 0
    for k, (action, actor, transition, observer) in enumerate(zip(actions, actors, trace, controls)):
        native = frames[k]['observation']
        require(actor['input_unchanged'] is True and actor['actor_input'] == actor['environment_observation']
            == native == action['native_actor_input'], 'PPO actor input is not the native TCP observation')
        proposal = action.get('proposal_action', action['ppo_proposal'])
        raw = transition['raw_action']
        require(action.get('proposer', 'PPO') == 'PPO' and proposal == action['ppo_proposal']
            == transition['action'] == frames[k+1]['action']
            and proposal == [max(a, min(b, x)) for a,b,x in zip(low, high, raw)],
            'PPO proposal identity or native clipping differs')
        require(transition['observation_before'] == native
            and transition['observation_after'] == frames[k+1]['observation'], 'PPO transition timing differs')
        packet = action['runtime_observation']
        require(set(packet) == {'tcp_world_p_qwxyz', 'joint_positions', 'previous_arm', 'ppo_arm'}
            and packet['tcp_world_p_qwxyz'] == frames[k]['tcp_pose_p_qwxyz']
            and packet['joint_positions'] == frames[k]['joint_positions']
            and packet['previous_arm'] == previous and packet['ppo_arm'] == proposal[:6],
            'PPO filter packet is not causal')
        executed = action['executed_action']
        require(executed == measured.flattened(observer['action_at_wrapper'])
            and executed[6] == proposal[6]
            and measured.numeric_equal(action['executed_arm'], executed[:6], 1e-7), 'PPO actual execution differs')
        features = []
        for lag in range(3):
            state = k-lag
            if state < 0:
                features += [0.] * 28
            else:
                features += frames[state]['observation'] + frames[state]['joint_positions']
                features += actions[state-1]['executed_action'][:6] if state else [0.] * 6
                features += [1., float(state >= 1)]
        require(action['runtime_features_90'] == list(map(measured.f32, features + proposal[:6])),
            'PPO filter features do not match own executed history')
        changed += int(max(abs(a-b) for a,b in zip(executed[:6], proposal[:6])) > 2e-6)
        previous = executed[:6]
    return dict(changed_arm_controls=changed)


def verify_far_admission(actions, frames, fixture):
    """Recompute progress only where the new approach-phase gate is applicable."""
    tested, rejected = [], []
    robot_root = frames[0]['robot_pose_p_qwxyz']
    for action in actions:
        check = action.get('candidate_checks', {}).get('learned_candidate')
        if check is None:
            continue
        applicable = (action['phase'] == 'ppo' and check.get('alignment_release_required') is False
            and check.get('geometry_passed') is True
            and check.get('geometry_status', check.get('status')) == 'clear'
            and check.get('unknown_geometry_states', 0) == 0)
        if not applicable:
            continue
        proposal = action.get('proposal_action', action['ppo_proposal'])[:6]
        residual = action['learned_residual_arm']
        candidate = [max(-1., min(1., x+y)) for x,y in zip(proposal, residual)]
        progress = inward_mm(action['runtime_observation']['tcp_world_p_qwxyz'], candidate, MEAN7, fixture, robot_root)
        expected = progress >= .1
        require(check['passed'] is expected, 'Far learned candidate violates the existing 0.1 mm progress gate')
        if 'predicted_inward_mm' in check:
            measured.close(check['predicted_inward_mm'], progress, 'far_guard_predicted_inward_mm')
        require(check.get('approach_progress_guard_applied') is True
            and check.get('approach_progress_guard_passed') is expected
            and check.get('admission_rule') == 'approach_learned_minimum_inward'
            and check.get('minimum_predicted_inward_mm') == .1, 'Approach guard metadata or scope differs')
        if expected:
            require(action['decision'] == 'learned_candidate', 'Passing first candidate was not selected')
        else:
            require(action['decision'] != 'learned_candidate', 'Rejected far learned candidate was executed')
            rejected.append(action['control'])
        tested.append(action['control'])
    return dict(tested_far_approach_learned_controls=tested, rejected_far_approach_learned_controls=rejected,
        independent_minimum_inward_mm=.1)


def verify_prefix(old_run, new_run, proposer):
    old_frames = [r for r in rows(old_run / 'rollout.jsonl') if r.get('event') == 'frame']
    new_frames = [r for r in rows(new_run / 'rollout.jsonl') if r.get('event') == 'frame']
    old_actions, new_actions = rows(old_run / 'filter_actions.jsonl'), rows(new_run / 'filter_actions.jsonl')
    checked = 100 if proposer == 'PPO' else 11
    first = next((a['control'] for a,b in zip(new_actions, old_actions)
        if max(abs(x-y) for x,y in zip(a['executed_action'], b['executed_action'])) > 2e-6), None)
    require(first is None if proposer == 'PPO' else first == 12, 'First measured action difference violates the offline prediction')
    fields = ('observation', 'joint_positions', 'tcp_pose_p_qwxyz', 'wheel_pose_p_qwxyz', 'hub_pose_p_qwxyz', 'leg_pose_p_qwxyz')
    for k in range(checked+1):
        for field in fields:
            require(measured.numeric_equal(old_frames[k][field], new_frames[k][field], 2e-6),
                'Measured preserved-prefix state differs: ' + field)
        require(old_frames[k]['native_success'] is new_frames[k]['native_success']
            and old_frames[k]['is_grasped'] is new_frames[k]['is_grasped'], 'Preserved-prefix evaluation flags differ')
    for a,b in zip(new_actions[:checked], old_actions[:checked]):
        require(a['phase'] == b['phase'] and a['decision'] == b['decision']
            and measured.numeric_equal(a['executed_action'], b['executed_action'], 2e-6)
            and measured.numeric_equal(a['proposal_action'] if 'proposal_action' in a else a['ppo_proposal'],
                b['proposal_action'] if 'proposal_action' in b else b['ppo_proposal'], 2e-6),
            'Preserved-prefix action/phase/decision differs')
    return dict(checked_controls=checked, matched_recorded_prefix=True, first_action_difference=first,
        full_100_control_preservation=proposer == 'PPO')


def verify_run(root, case, method, metric, protocol, ppo_source, cfm_source):
    proposer = 'PPO' if method == METHODS[0] else 'CFM'
    run = root / 'cases' / case / 'rollouts' / method
    config = read(run / 'run_config.json')
    require(config['primary_method'] == method and config['controller'] == method and config['proposer'] == proposer
        and config['proposal_policy'] == proposer
        and config['proposal_checkpoint_sha256'] == (PPO_SHA if proposer == 'PPO' else CFM_SHA)
        and config['far_progress_method_version'] == 'approach_stage_learned_progress_guard_v1'
        and config['progress_guard_spec'] == protocol['progress_guard_spec']
        and config['runtime_method_version'] == ('training_mean_terminal_active_hold_v1' if proposer == 'PPO'
            else 'cfm_frozen_terminal_filter_development_v1'), 'New proposer/method identity differs')
    require(config['actor_input_mode'] == 'native_TCP' and config['privileged_wheel_pose_used'] is False
        and config['extra_actor_observations'] is False
        and config['runtime_decision_ground_truth_access'] is False
        and config['native_success_used_for_control_or_stopping'] is False,
        'Far-guard method used undeclared execution information')
    require(config['learned_component_checkpoint_sha256'] == RESIDUAL_SHA
        and config['training_mean_pose_sha256'] == MEAN_SHA and config['fixed_grasp_tcp_p_qwxyz'] == MEAN7
        and config['runtime_filter_config']['minimum_release_inward_mm'] == .1
        and config['terminal_hold_spec']['entry_estimated_worst_depth_mm'] == 6., 'Frozen model, mean or existing gates changed')
    evaluation = read(run / 'evaluation_summary.json')
    require(evaluation['status'] == 'complete' and evaluation['verification']['passed'] is True
        and not evaluation['errors'] and evaluation['controls_completed'] == 100
        and evaluation['physics_samples'] == 1000 and evaluation['completed_episodes'] == 1,
        'Incomplete far-guard rollout')
    frames = [r for r in rows(run / 'rollout.jsonl') if r.get('event') == 'frame']
    actions, actors, trace, controls = (rows(run / name) for name in
        ('filter_actions.jsonl', 'actor_inputs.jsonl', 'action_state_trace.jsonl', 'measurements/evaluation/controls.jsonl'))
    if proposer == 'CFM':
        samples = rows(run / 'cfm_actor_inputs.jsonl')
        binding = cfm_backup.verify_actor_execution(frames, actions, actors, samples, trace, controls, cfm_backup.METHODS[1])
        old_run = cfm_source / 'cases' / case / 'rollouts/CFM_frozen_filter'
        old_samples = rows(old_run / 'cfm_actor_inputs.jsonl')
        require(all(a['noise_seed'] == b['noise_seed'] and a['initial_noise7'] == b['initial_noise7']
            for a,b in zip(samples, old_samples)), 'The frozen CFM noise schedule changed')
    else:
        binding = verify_ppo_execution(frames, actions, actors, trace, controls, config)
        old_run = ppo_source / 'cases' / case / 'rollouts/Learned_terminal_hold'
    measured.compare_reset_snapshots(read(old_run / 'reset_snapshot.json'), read(run / 'reset_snapshot.json'))
    bridge = read(run / 'runtime_bridge_summary.json')
    require(bridge['PPO_actor_forward_calls'] == (100 if proposer == 'PPO' else 0)
        and bridge['CFM_actor_forward_calls'] == (100 if proposer == 'CFM' else 0)
        and bridge['legacy_PPO_forward_calls'] == 0
        and bridge['primary_method'] == method
        and bridge['progress_guard_spec'] == config['progress_guard_spec'], 'Actual proposal-network call counts differ')
    for action in actions:
        require(action['estimated_pose_method'] == ('Learned_terminal_hold' if proposer == 'PPO' else 'CFM_frozen_filter')
            and action['runtime_method_version'] == config['runtime_method_version'], 'Legacy bridge labels differ from their declared meaning')
        estimate = action['runtime_grasp_estimate']
        require(estimate['grasp_p_qwxyz'] == MEAN7 and estimate['estimator_kind'] == 'training_mean'
            and estimate['pose_model_used_for_control'] is False
            and estimate['ground_truth_used_for_estimation'] is False
            and estimate['pose_features84'] == action['runtime_features_90'][:84], 'Fixed runtime estimator contract differs')
        check = action['selected_check']
        if check.get('passed') is True:
            require(check.get('geometry_status', check.get('status')) == 'clear'
                and check.get('unknown_geometry_states', 0) == 0, 'Candidate lacks a known-clear final geometry check')
        else:
            require(action['fallback_not_guaranteed_safe'] is True and all(abs(v) <= 1e-12 for v in action['executed_arm']),
                'Unknown/rejected candidate lacks an explicit zero fallback')
    fixture = config['runtime_fixture_world_p_qwxyz']
    guard = verify_far_admission(actions, frames, fixture)
    terminal = measured.verify_terminal_log(actions, config)
    prefix = verify_prefix(old_run, run, proposer)
    metrics = cfm_backup.verify_metrics(run, frames, metric, fixture)
    measured.close(metric['changed_arm_controls'], binding['changed_arm_controls'], 'changed_arm_controls')
    measured.close(metric['approach_progress_guard_evaluations'], len(guard['tested_far_approach_learned_controls']), 'guard evaluation count')
    measured.close(metric['approach_progress_guard_rejections'], len(guard['rejected_far_approach_learned_controls']), 'guard rejection count')
    measured.close(metric['terminal_entry_control'], terminal['terminal_entry_control'], 'terminal entry')
    measured.close(metric['terminal_hold_controls'], len(terminal['terminal_controls']), 'terminal control count')
    return dict(metrics=metrics, guard=guard, terminal=terminal, prefix=prefix)


def verify(root, expected):
    root = Path(root).absolute()
    listed = cfm_backup.verify_snapshot(root, INDEX, expected)
    root = root.resolve()
    ppo_source, cfm_source = root / 'source_ppo_terminal', root / 'source_cfm_development'
    cfm_backup.verify_snapshot(ppo_source, 'terminal_hold_trial_files.sha256', PPO_SOURCE_SHA)
    old_cfm = cfm_backup.verify(cfm_source, CFM_SOURCE_SHA)
    protocol = read(root / 'protocol.json')
    summary = read(root / 'far_progress_guard_comparison.json')
    require(summary['status'] == 'complete' and summary['recording_valid'] is True
        and summary['completed_rollouts'] == 4, 'Four far-guard development trials are incomplete')
    require(protocol['source_ppo_terminal_snapshot_sha256'] == PPO_SOURCE_SHA
        and protocol['source_cfm_development_snapshot_sha256'] == CFM_SOURCE_SHA, 'Archived source identities changed')
    for name in ('runtime_filter.py', 'phase_aware_controller.py', 'estimated_pose_controller.py',
        'terminal_hold_controller.py', 'geometry_screen.py', 'fixed_mean_calibration.py', 'runtime_grasp_estimator.py'):
        require(digest(root / 'sources' / name) == digest(ppo_source / 'sources' / name),
            'An original filter module was changed: ' + name)
    outcome = {}
    for case in CASES:
        require(set(summary['cases'][case]['methods']) == set(METHODS), 'New method coverage differs')
        outcome[case] = {method: verify_run(root, case, method, summary['cases'][case]['methods'][method],
            protocol, ppo_source, cfm_source) for method in METHODS}
        pair_runs = [root / 'cases' / case / 'rollouts' / m for m in METHODS]
        measured.compare_reset_snapshots(read(pair_runs[0] / 'reset_snapshot.json'), read(pair_runs[1] / 'reset_snapshot.json'))
        configs = [read(p / 'run_config.json') for p in pair_runs]
        require(all(configs[0][key] == configs[1][key] for key in ('effective_env_kwargs', 'live_semantics', 'seeds', 'sim_freq', 'control_freq', 'control_horizon')), 'Paired execution setup differs')
        require(summary['cases'][case]['matched_reset'] is True, 'Matched reset summary differs')
        for method in METHODS:
            saved = summary['cases'][case]['prefix_comparisons'][method]
            actual = outcome[case][method]['prefix']
            require(saved['matched_prefix'] is True and saved['checked_controls'] == actual['checked_controls']
                and saved['first_changed_control'] == saved['expected_first_changed_control'] == actual['first_action_difference']
                and saved['full_PPO_reproduction'] is actual['full_100_control_preservation'], 'Prefix summary differs from independently verified states')
        require(summary['cases'][case]['reused_unfiltered_CFM'] == read(cfm_source / 'cfm_closed_loop_development_comparison.json')['cases'][case]['methods']['CFM_only'], 'Archived unfiltered CFM outcomes were changed')
    require(summary['new_training_runs'] == 0 and summary['models_changed'] is False
        and summary['reserved_test_rollouts_executed'] == 0
        and summary['video_generated'] is False and summary['independent_test_claim'] is False, 'Evidence scope was misclassified')
    table = list(csv.DictReader((root / 'paired_metrics.csv').open(newline='')))
    require(len(table) == 4 and {(r['case'], r['method']) for r in table} == {(c,m) for c in CASES for m in METHODS},
        'New paired metric CSV coverage differs')
    for row in table:
        metric = summary['cases'][row['case']]['methods'][row['method']]
        for key, value in row.items():
            if key in ('case', 'method'):
                continue
            require(key in metric, 'Unbound CSV metric: ' + key)
            expected_value = metric[key]
            if expected_value is None:
                require(value == '', 'CSV unknown differs')
            elif type(expected_value) is bool:
                require(value == str(expected_value), 'CSV Boolean differs')
            elif type(expected_value) in (int, float):
                measured.close(float(value), expected_value, 'CSV/' + key)
            else:
                require(value == str(expected_value), 'CSV text differs')
    return dict(status='verified', verified_utc=datetime.now(timezone.utc).isoformat(), directory=str(root),
        snapshot_sha256=expected, files_verified=len(listed), source_PPO_files_verified=355,
        source_CFM_development_files_verified=470, new_rollouts=4, controls_per_rollout=100,
        physics_samples_per_rollout=1000, geometry_states_per_rollout=1001,
        force_integral_sample_period_s=.005, independent_far_progress_guard_threshold_mm=.1,
        source_PPO_checkpoint_sha256=PPO_SHA, source_CFM_checkpoint_sha256=CFM_SHA,
        unchanged_action_residual_checkpoint_sha256=RESIDUAL_SHA,
        new_outcomes=outcome, archived_CFM_reference_outcomes=old_cfm['outcomes'],
        video_generated=False, training_started=False, policy_inference_started=False,
        new_physics_rollouts=0, reserved_initial_states_read=False,
        scope='Saved evidence verification of one narrow far-approach admission repair; not new inference, independent test performance, a safety guarantee or motion-video verification.')


def presentation_copy(root, output, report):
    root, output = Path(root).resolve(), Path(output).absolute()
    require(not output.exists() and not output.is_relative_to(root) and not root.is_relative_to(output),
        'Choose fresh presentation output outside source evidence')
    output.mkdir(parents=True)
    for name in ('far_progress_guard_comparison.json', 'paired_metrics.csv', 'protocol.json'):
        shutil.copy2(root / name, output / name)
    for case in CASES:
        for method in METHODS:
            source = root / 'cases' / case / 'rollouts' / method
            target = output / 'cases' / case / method
            target.mkdir(parents=True)
            for name in ('run_config.json', 'evaluation_summary.json', 'runtime_bridge_summary.json',
                'rollout.jsonl', 'filter_actions.jsonl', 'reference_geometry.jsonl'):
                shutil.copy2(source / name, target / name)
    (output / 'PRESENTATION_README_EN.txt').write_text(
        'One far-approach progress admission repair on development starts. PPO trajectories must reproduce the previous successful filter; '
        'CFM must match its old filtered trajectory through control 11 and first differ at 12. '
        'Compare insertion, sampled penetration, net force and stalling together. No new motion video is included. '
        'Failures and unknown outcomes are preserved; no held-out or hardware guarantee is established.\n', encoding='ascii')
    copied = {p.relative_to(output).as_posix(): digest(p) for p in output.rglob('*') if p.is_file()}
    (output / 'presentation_sources.json').write_text(json.dumps(dict(
        source_verified_directory=str(root), source_index_sha256=report['snapshot_sha256'],
        files_sha256=copied), indent=2) + '\n', encoding='ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--expected-manifest-sha256', required=True)
    parser.add_argument('--presentation-dir', type=Path)
    args = parser.parse_args()
    result = verify(args.root, args.expected_manifest_sha256)
    if args.presentation_dir:
        presentation_copy(args.root, args.presentation_dir, result)
        result['presentation_directory'] = str(args.presentation_dir)
    print('MAC_FAR_PROGRESS_GUARD_BACKUP_OK ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

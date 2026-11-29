#!/usr/bin/env python3
"""Verify four CFM development recordings using only standard libraries.

No simulator, tensor deserialization, policy inference, training, CAD execution
or network access occurs. Saved candidate checks are audited as records, not
recomputed collision predictions or proofs of safety.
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
import saved_measurement_checks as measured

CASES = ('val_combined_neg', 'val_combined_pos')
METHODS = ('CFM_only', 'CFM_frozen_filter')
VERSION = 'cfm_frozen_terminal_filter_development_v1'
INDEX = 'cfm_closed_loop_files.sha256'
SOURCE_CFM_SHA = 'a92723a5957df978b774ff79eb02f6fd0ddcb5fccada8bb13e9e82e2523ed4fc'
CFM_SHA = '9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea'
PPO_SHA = 'cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'
RESIDUAL_SHA = 'a7ae5f878be1002bcd20093fe3b5980b4ccfd36c97727f8a0a8536595d9d6ab9'
MEAN_SHA = '1c6952acff464360d2b93ccbf849a7a72d92a901a791360e52ab0bacdc711327'
MEAN7 = [-0.06884630893344937, 0.0003042434140643078, 0.010129532800184651,
    0.2936330642907769, 0.6829140106600499, 0.34869119061576453, 0.5708086642530701]
require, digest, read, rows = measured.require, measured.digest, measured.read, measured.rows


def declarations(index):
    result = {}
    for line in Path(index).read_text(encoding='ascii').splitlines():
        require(len(line) > 66 and line[64:66] == '  ', 'Malformed evidence index')
        sha, name = line[:64], line[66:]
        relative = PurePosixPath(name)
        require(len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)
            and name and name not in result and not relative.is_absolute() and '..' not in relative.parts
            and relative.as_posix() == name and '\\' not in name, 'Unsafe evidence index entry')
        result[name] = sha
    require(result, 'Empty evidence index')
    return result


def verify_snapshot(root, filename, expected):
    root = Path(root).absolute()
    require(root.is_dir() and not root.is_symlink(), 'Invalid evidence directory')
    root = root.resolve()
    require(digest(root / filename) == expected, 'Evidence index anchor changed: ' + filename)
    listed = declarations(root / filename)
    actual = set()
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'Symlink inside evidence')
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    require(actual == set(listed) | {filename}, 'Evidence file coverage differs')
    for name, sha in listed.items():
        require(digest(root / name) == sha, 'Changed evidence file: ' + name)
    return listed


def finite_vector(value, size, label):
    require(isinstance(value, list) and len(value) == size
        and all(type(x) in (int, float) and math.isfinite(x) for x in value), 'Invalid ' + label)
    return value


def verify_cfm_source(root):
    folder = root / 'source_cfm_start'
    listed = verify_snapshot(folder, 'cfm_policy_start_files.sha256', SOURCE_CFM_SHA)
    require(len(listed) == 85, 'Frozen CFM-start archive coverage differs')
    summary = read(folder / 'cfm_policy_start_summary.json')
    trained = read(folder / 'training/summary.json')
    require(summary['status'] == 'offline_CFM_start_complete' and summary['method_frozen'] is True
        and summary['CFM_closed_loop_rollouts'] == 0 and summary['held_out_test_rollouts_executed'] == 0,
        'CFM source scope differs')
    require(trained['status'] == 'complete' and trained['selected_epoch'] == 940
        and trained['checkpoint_sha256'] == CFM_SHA
        and digest(folder / 'training/best_model.pt') == CFM_SHA
        and trained['model_spec']['observation_dimension'] == trained['model_spec']['action_dimension'] == 7
        and trained['sampling_spec']['steps'] == 32
        and trained['sampling_spec']['runtime_noise_base_seed'] == 785000,
        'Frozen CFM architecture, sampler or checkpoint differs')
    freeze = read(folder / 'freeze/method_freeze.json')
    require(freeze['selected_filter'] == 'Learned_terminal_hold'
        and freeze['ppo_checkpoint_sha256'] == PPO_SHA
        and freeze['action_residual_checkpoint_sha256'] == RESIDUAL_SHA
        and freeze['training_mean_pose_sha256'] == MEAN_SHA, 'Frozen filter identity differs')
    return folder, freeze, read(folder / 'freeze/terminal_evidence/protocol.json')


def verify_actor_execution(frames, actions, actors, cfm, trace, controls, method):
    """Bind the native input, logged sample, proposal, and actually executed action."""
    expected = list(range(1, 101))
    require([f['step'] for f in frames] == list(range(101))
        and [r['control'] for r in actions] == [r['control'] for r in actors]
        == [r['control'] for r in cfm] == [r['control_id'] for r in trace]
        == [r['control_id'] for r in controls] == expected, 'CFM state/action coverage differs')
    previous = [0.] * 6
    changed = 0
    seed_values = []
    initial_noises = []
    for k, (action, actor, sample, transition, observer) in enumerate(zip(actions, actors, cfm, trace, controls)):
        before, after = frames[k], frames[k+1]
        native = finite_vector(before['observation'], 7, 'native TCP condition')
        require(actor['input_unchanged'] is True and actor['actor_input'] == actor['environment_observation']
            == native == sample['native_observation7'] == action['native_actor_input'], 'Native CFM observation binding differs')
        require(sample['control'] == k+1 and sample['noise_seed'] == 785000+k+1, 'CFM seeded sampling schedule differs')
        initial_noises.append(finite_vector(sample['initial_noise7'], 7, 'initial flow noise'))
        seed_values.append(sample['noise_seed'])
        pre = finite_vector(sample['pre_clip_action7'], 7, 'pre-clipped CFM proposal')
        model_proposal = finite_vector(sample['clipped_proposal7'], 7, 'model-clipped CFM proposal')
        require(model_proposal == [max(-1., min(1., x)) for x in pre], 'CFM model clipping differs')
        low = finite_vector(sample['native_action_low7'], 7, 'native action lower bounds')
        high = finite_vector(sample['native_action_high7'], 7, 'native action upper bounds')
        require(low[:6] == [-1.] * 6 and high[:6] == [1.] * 6
            and low[6] == 0. and abs(high[6] - .8) < 1e-6, 'Native action interface bounds differ')
        proposal = finite_vector(sample['native_clipped_proposal7'], 7, 'native-clipped CFM proposal')
        require(proposal == [max(a, min(b, x)) for a, b, x in zip(low, high, pre)],
            'Native environment clipping differs from the pre-clipped proposal')
        require(action['proposer'] == 'CFM' and action['proposal_action'] == action['ppo_proposal']
            == proposal == after['action'] == transition['action'], 'Proposal identity or legacy alias binding differs')
        require(transition['raw_action'] == pre and transition['observation_before'] == native
            and transition['observation_after'] == after['observation'], 'Native transition timing/raw proposal differs')
        executed = finite_vector(action['executed_action'], 7, 'executed wrapper action')
        require(executed == measured.flattened(observer['action_at_wrapper'])
            and executed[6] == proposal[6], 'Actual action or preserved gripper channel differs')
        require(max(abs(x) for x in executed) <= 1.000002, 'Executed wrapper action exceeds declared bounds')
        require(measured.numeric_equal(action['executed_arm'], executed[:6], 1e-7), 'Executed arm differs')
        packet = action['runtime_observation']
        require(set(packet) == {'tcp_world_p_qwxyz', 'joint_positions', 'previous_arm', 'ppo_arm'}
            and packet['tcp_world_p_qwxyz'] == before['tcp_pose_p_qwxyz']
            and packet['joint_positions'] == before['joint_positions']
            and packet['previous_arm'] == previous and packet['ppo_arm'] == proposal[:6], 'Runtime packet is not causal/current-CFM bound')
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
            'Runtime filter history or current proposer feature differs')
        altered = max(abs(a-b) for a,b in zip(executed[:6], proposal[:6])) > 2e-6
        changed += int(altered)
        if method == METHODS[0]:
            require(executed == proposal and action['learned_residual_arm'] is None,
                'Unfiltered CFM proposal was altered or used a residual')
        previous = executed[:6]
    return dict(changed_arm_controls=changed, noise_seeds=seed_values, initial_noises=initial_noises)


def verify_metrics(run, frames, metric, fixture):
    raw = measured.physics_rows(run)
    reset_rows = rows(run / 'measurements/evaluation/resets.jsonl')
    require(len(reset_rows) == 1, 'Expected one measured reset')
    reset_poses = measured.flattened(reset_rows[0]['poses_p_qwxyz'])
    require(len(reset_poses) == 21, 'Invalid measured reset actor poses')
    for j, name in enumerate(('wheel', 'hub', 'leg')):
        require(measured.numeric_equal(frames[0][name + '_pose_p_qwxyz'], reset_poses[j*7:j*7+7]),
            'Initial actor pose differs from measured reset')
    for k, frame in enumerate(frames[1:], 1):
        for j, name in enumerate(('wheel', 'hub', 'leg')):
            require(frame[name + '_pose_p_qwxyz'] == list(raw[k*10-1][j*7:j*7+7]), 'Saved actor pose differs from raw physics')
    for frame in frames:
        native = measured.independent_native_state(frame['wheel_pose_p_qwxyz'], fixture)
        require(abs(native['worst_depth_mm'] - frame['worst_depth_mm']) <= .0002
            and abs(native['worst_align_dist_mm'] - frame['worst_align_dist_mm']) <= .0002
            and frame['native_success'] is native['native_success'], 'Independent native task predicate differs')
    recomputed = measured.independent_metrics(frames, raw, rows(run / 'reference_geometry.jsonl'), fixture)
    for key, value in recomputed.items():
        measured.close(metric[key], value, key)
    accepted = bool(recomputed['native_success_at_end'] and not recomputed['reference_overlap_above_tol_frames']
        and not recomputed['unknown_geometry_frames'] and not recomputed['late_stall_flag'])
    zero = recomputed['peak_hub_net_force_N'] == recomputed['peak_leg_net_force_N'] == 0.
    geometry_safe = False if not recomputed['native_success_at_end'] or recomputed['reference_overlap_above_tol_frames'] else (
        None if recomputed['unknown_geometry_frames'] else True)
    require(metric['task_acceptance_passed'] is accepted
        and metric['zero_measured_contact_force'] is zero
        and metric['native_success_without_sampled_overlap'] is geometry_safe
        and metric['force_damage_limit_N'] is None,
        'Combined task/force/geometry outcome differs')
    return recomputed


def verify_run(run, method, metric, source_cfm, freeze, old_protocol, case):
    config = read(run / 'run_config.json')
    require(config['controller'] == method and config['runtime_method_version'] == VERSION
        and config['proposer'] == 'CFM' and config['proposal_policy'] == 'CFM'
        and config['proposal_checkpoint_sha256'] == CFM_SHA
        and config['checkpoint_sha256'] == PPO_SHA
        and config['checkpoint_sha256_role'] == 'Legacy PPO harness reference for environment/physics provenance; not the proposal policy'
        and config['legacy_PPO_actor_used_for_control'] is False,
        'CFM proposer or legacy harness identity differs')
    require(config['actor_input_mode'] == 'native_TCP' and config['privileged_wheel_pose_used'] is False
        and config['extra_actor_observations'] is False
        and config['runtime_decision_ground_truth_access'] is False
        and config['native_success_used_for_control_or_stopping'] is False
        and config['control_horizon'] == 100 and config['sim_freq'] == 200 and config['control_freq'] == 20
        and config['CFM_normalization_sha256'] == digest(source_cfm / 'training/normalization.json')
        and config['CFM_sampler_spec'] == read(source_cfm / 'training/summary.json')['sampling_spec'],
        'Runtime input isolation or control budget differs')
    require(config['validation_condition'] == old_protocol['conditions'][case]
        and config['training_condition'] == old_protocol['conditions'][case]
        and config['reset_override_options'] == {'mount_pose': old_protocol['conditions'][case]['mount_pose']},
        'Recorded development condition differs')
    filtered = method == METHODS[1]
    require(config['learned_component_used_for_control'] is filtered,
        'Residual use differs from the declared CFM variant')
    if filtered:
        require(config['learned_component_checkpoint_sha256'] == RESIDUAL_SHA
            and config['training_mean_pose_sha256'] == MEAN_SHA
            and config['fixed_grasp_tcp_p_qwxyz'] == MEAN7
            and config['runtime_filter_config'] == old_protocol['controller_config']
            and config['terminal_hold_spec'] == freeze['terminal_hold_spec'], 'Frozen filter identity changed')
    evaluation = read(run / 'evaluation_summary.json')
    require(evaluation['status'] == 'complete' and evaluation['verification']['passed'] is True
        and not evaluation['errors'] and evaluation['controls_completed'] == 100
        and evaluation['physics_samples'] == 1000 and evaluation['completed_episodes'] == 1,
        'Incomplete CFM closed-loop recording')
    frames = [r for r in rows(run / 'rollout.jsonl') if r.get('event') == 'frame']
    action = rows(run / 'filter_actions.jsonl')
    actors = rows(run / 'actor_inputs.jsonl')
    cfm = rows(run / 'cfm_actor_inputs.jsonl')
    trace = rows(run / 'action_state_trace.jsonl')
    controls = rows(run / 'measurements/evaluation/controls.jsonl')
    binding = verify_actor_execution(frames, action, actors, cfm, trace, controls, method)
    bridge = read(run / 'runtime_bridge_summary.json')
    require(bridge['legacy_PPO_forward_calls'] == 0 and bridge['CFM_actor_forward_calls'] == 100,
        'Unexpected PPO inference or incomplete CFM inference')
    if filtered:
        for row in action:
            estimate = row['runtime_grasp_estimate']
            require(estimate['estimator_kind'] == 'training_mean' and estimate['grasp_p_qwxyz'] == MEAN7
                and estimate['pose_features84'] == row['runtime_features_90'][:84]
                and estimate['ground_truth_used_for_estimation'] is False
                and estimate['pose_model_used_for_control'] is False,
                'Filter estimator received undeclared information or changed calibration')
            expected = measured.compose(row['runtime_observation']['tcp_world_p_qwxyz'], MEAN7)
            require(measured.numeric_equal(expected[:3], row['estimated_state']['wheel_world_p_qwxyz'][:3], 1e-7)
                and min(sum((a-b)**2 for a,b in zip(expected[3:], row['estimated_state']['wheel_world_p_qwxyz'][3:])),
                        sum((a+b)**2 for a,b in zip(expected[3:], row['estimated_state']['wheel_world_p_qwxyz'][3:]))) < 1e-12,
                'Runtime wheel estimate is not derived from TCP and the fixed TRAIN mean')
            check = row['selected_check']
            if check.get('passed') is True:
                require(check.get('geometry_status', check.get('status')) == 'clear'
                    and check.get('unknown_geometry_states', 0) == 0,
                    'A candidate was admitted without known-clear nominal geometry')
            else:
                require(row['fallback_not_guaranteed_safe'] is True
                    and all(abs(v) <= 1e-12 for v in row['executed_arm']),
                    'Rejected/unresolved action was executed without an explicit zero fallback')
            residual = finite_vector(row['learned_residual_arm'], 6, 'frozen learned residual')
            if row['decision'] == 'learned_candidate':
                expected_arm = [max(-1., min(1., a+b)) for a,b in zip(row['proposal_action'][:6], residual)]
                require(measured.numeric_equal(expected_arm, row['executed_arm'], 1e-7),
                    'Executed learned candidate is not the clipped proposal plus residual')
        terminal = measured.verify_terminal_log(action, config)
    else:
        terminal = dict(terminal_entry_control=None, target_tcp_world_p_qwxyz=None,
            terminal_controls=[], admitted_active_hold_controls=[], terminal_fallback_controls=[])
    fixture = old_protocol['fixtures'][case]
    recomputed = verify_metrics(run, frames, metric, fixture)
    measured.close(metric['changed_arm_controls'], binding['changed_arm_controls'], 'changed_arm_controls')
    require(metric['insertion_with_retained_grip_and_zero_measured_contact'] is bool(
        recomputed['native_success_at_end'] and not recomputed['reference_overlap_above_tol_frames']
        and not recomputed['unknown_geometry_frames'] and not recomputed['late_stall_flag']
        and recomputed['final_is_grasped'] and not recomputed['grasp_loss_controls']
        and recomputed['peak_hub_net_force_N'] == recomputed['peak_leg_net_force_N'] == 0.),
        'Combined retained-grip insertion outcome differs')
    return config, frames, binding, recomputed, terminal


def verify(root, expected):
    root = Path(root).absolute()
    listed = verify_snapshot(root, INDEX, expected)
    root = root.resolve()
    source, freeze, old_protocol = verify_cfm_source(root)
    protocol = read(root / 'protocol.json')
    summary = read(root / 'cfm_closed_loop_development_comparison.json')
    require(summary['status'] == 'complete' and summary['recording_valid'] is True
        and summary['completed_rollouts'] == 4 and summary['runtime_method_version'] == VERSION,
        'CFM development comparison is incomplete')
    require(protocol['source_cfm_start_snapshot_sha256'] == SOURCE_CFM_SHA
        and protocol['staged_cfm_start_relative'] == 'source_cfm_start', 'CFM source binding differs')
    for name in ('runtime_filter.py', 'geometry_screen.py', 'phase_aware_controller.py',
        'estimated_pose_controller.py', 'terminal_hold_controller.py', 'runtime_grasp_estimator.py', 'fixed_mean_calibration.py'):
        require(digest(root / 'sources' / name) == digest(source / 'freeze/filter_sources' / name),
            'A frozen filter module changed: ' + name)
    terminal_index = source / 'freeze/terminal_evidence/terminal_hold_trial_files.sha256'
    require(digest(terminal_index) == 'c3af51036b45729ed3a2ff9392f638371b206720316489f8707344d47ea9468f',
        'Frozen terminal evidence identity differs')
    reference_hashes = declarations(terminal_index)
    outcomes = {}
    initial_states = []
    for case in CASES:
        case_report = summary['cases'][case]
        require(set(case_report['methods']) == set(METHODS), 'Method coverage differs')
        resets = {}
        draws = {}
        configs = {}
        values = {}
        for method in METHODS:
            run = root / 'cases' / case / 'rollouts' / method
            config, frames, binding, metrics, terminal = verify_run(run, method,
                case_report['methods'][method], source, freeze, old_protocol, case)
            reset = read(run / 'reset_snapshot.json')
            reference = root / 'reset_references' / (case + '.json')
            original = 'cases/' + case + '/rollouts/Learned_terminal_hold/reset_snapshot.json'
            require(digest(reference) == reference_hashes[original], 'Archived development reset reference changed')
            measured.compare_reset_snapshots(read(reference), reset)
            resets[method] = reset
            draws[method] = binding
            configs[method] = config
            values[method] = dict(metrics=metrics, terminal=terminal,
                changed_arm_controls=binding['changed_arm_controls'])
            if method == METHODS[0]:
                initial_states.append(frames[0]['observation'] + frames[0]['wheel_pose_p_qwxyz'] + frames[0]['hub_pose_p_qwxyz'])
        measured.compare_reset_snapshots(resets[METHODS[0]], resets[METHODS[1]])
        require(draws[METHODS[0]]['noise_seeds'] == draws[METHODS[1]]['noise_seeds']
            and draws[METHODS[0]]['initial_noises'] == draws[METHODS[1]]['initial_noises'],
            'Matched CFM variants used different sampled initial action noise')
        for key in ('effective_env_kwargs', 'asset_sha256', 'control_horizon', 'sim_freq', 'control_freq',
            'reset_override_options', 'training_condition', 'live_semantics', 'proposal_checkpoint_sha256'):
            require(configs[METHODS[0]][key] == configs[METHODS[1]][key], 'Paired native protocol differs: ' + key)
        outcomes[case] = values
    require(max(abs(a-b) for a,b in zip(*initial_states)) > 2e-6,
        'The two development starts are not measurably different')
    table = list(csv.DictReader((root / 'paired_metrics.csv').open(newline='')))
    require(len(table) == 4 and {(r['case'], r['method']) for r in table} == {(c,m) for c in CASES for m in METHODS},
        'Paired CSV coverage differs')
    for row in table:
        metric = summary['cases'][row['case']]['methods'][row['method']]
        for key, value in row.items():
            if key in ('case', 'method'):
                continue
            require(key in metric, 'CSV contains an unbound metric: ' + key)
            expected_value = metric[key]
            if expected_value is None:
                require(value == '', 'CSV unknown metric differs')
            elif type(expected_value) is bool:
                require(value == str(expected_value), 'CSV Boolean metric differs')
            elif type(expected_value) in (int, float):
                measured.close(float(value), expected_value, 'CSV/' + key)
            else:
                require(value == str(expected_value), 'CSV textual metric differs')
    return dict(status='verified', verified_utc=datetime.now(timezone.utc).isoformat(), directory=str(root),
        snapshot_sha256=expected, files_verified=len(listed), source_CFM_files_verified=85,
        CFM_checkpoint_sha256=CFM_SHA, CFM_selected_epoch=940,
        rollouts=4, controls_per_rollout=100, physics_samples_per_rollout=1000,
        geometry_states_per_rollout=1001, force_integral_sample_period_s=.005,
        paired_initial_states_match=True, different_development_starts=True,
        common_logged_CFM_noise_schedule=True, CFM_noise_generation_independently_recomputed=False,
        native_observations_and_actual_commands_bound=True,
        legacy_PPO_forward_calls=0, CFM_actor_forward_calls_per_rollout=100,
        outcomes=outcomes, video_generated=False, tensor_deserialization=False,
        policy_inference_started=False, new_physics_rollouts=0,
        scope='Independent saved-measurement arithmetic, byte/source/sampling-log binding and paired-reset verification; not new policy inference, counterfactual collision proof or a safety guarantee.')


def presentation_copy(root, output, report):
    root, output = Path(root).resolve(), Path(output).absolute()
    require(not output.exists() and not output.is_relative_to(root) and not root.is_relative_to(output),
        'Choose a fresh presentation folder outside evidence')
    output.mkdir(parents=True)
    for name in ('cfm_closed_loop_development_comparison.json', 'paired_metrics.csv', 'protocol.json'):
        shutil.copy2(root / name, output / name)
    for case in CASES:
        for method in METHODS:
            source = root / 'cases' / case / 'rollouts' / method
            target = output / 'cases' / case / method
            target.mkdir(parents=True)
            for name in ('run_config.json', 'evaluation_summary.json', 'runtime_bridge_summary.json',
                'rollout.jsonl', 'filter_actions.jsonl', 'cfm_actor_inputs.jsonl', 'reference_geometry.jsonl'):
                shutil.copy2(source / name, target / name)
    (output / 'PRESENTATION_README_EN.txt').write_text(
        'CFM closed-loop development evidence. Both methods use the same frozen CFM policy and logged noise schedule. '
        'Filtering may change the subsequent state distribution. No motion video has been generated. '
        'Insertion, sampled overlap, measured net force, grip and stalling must be reported together. '
        'Unknown geometry and task failures remain failures or unresolved outcomes. No hardware or robust safety guarantee.\n', encoding='ascii')
    files = {p.relative_to(output).as_posix(): digest(p) for p in output.rglob('*') if p.is_file()}
    (output / 'presentation_sources.json').write_text(json.dumps(dict(
        verified_source_directory=str(root), verified_source_snapshot_sha256=report['snapshot_sha256'],
        files_sha256=files), indent=2) + '\n', encoding='ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--expected-manifest-sha256', required=True)
    parser.add_argument('--presentation-dir', type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.expected_manifest_sha256)
    if args.presentation_dir:
        presentation_copy(args.root, args.presentation_dir, report)
        report['presentation_directory'] = str(args.presentation_dir)
    print('MAC_CFM_CLOSED_LOOP_DEV_BACKUP_OK ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

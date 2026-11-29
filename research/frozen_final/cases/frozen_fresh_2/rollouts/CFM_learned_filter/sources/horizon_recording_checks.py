"""Validate native proposals, causal features and the new absolute-target bridge.

This checker reads saved arrays and logs. It does not load either policy or the
learned target checkpoint and does not start physics or evaluate a CAD model.
"""
from pathlib import Path
import numpy as np

METHOD_POLICIES = {'PPO_action_target': 'PPO', 'CFM_action_target': 'CFM'}
METHOD_VERSION = 'shared_absolute_action_target_closed_loop_v1'
HORIZON = 110


def require(value, message):
    if not value:
        raise ValueError(message)


def finite_vector(value, size, label):
    array = np.asarray(value, dtype=float)
    require(array.shape == (size,) and np.isfinite(array).all(),
            label + ' must contain the declared finite vector')
    return array


def validate_target_record(record, decision, method, component_sha, dataset_sha):
    """Bind one target inference to its own pre-action features and execution."""
    require(method in METHOD_POLICIES, 'Unknown action-target method')
    policy = METHOD_POLICIES[method]
    require(record['control'] == decision['control']
            and record['primary_method'] == method and record['proposer'] == policy
            and record['component_checkpoint_sha256'] == component_sha
            and record['training_dataset_sha256'] == dataset_sha
            and record['neural_input_dimension'] == 84
            and record['wrapper_input_dimension'] == 90
            and record['residual_clipped'] is False
            and record['current_proposal_used_by_neural_model'] is False
            and record['ground_truth_used_by_neural_model'] is False,
            'Absolute-target identity, dimensions or input isolation differ')
    features = finite_vector(decision['runtime_features_90'], 90, 'Causal wrapper features')
    history = finite_vector(record['feature84'], 84, 'Target history')
    proposal = finite_vector(record['current_proposal6'], 6, 'Current proposal')
    before_clip = finite_vector(record['pre_clip_target6'], 6, 'Unbounded absolute target')
    target = finite_vector(record['bounded_target6'], 6, 'Bounded absolute target')
    residual = finite_vector(record['residual6'], 6, 'Target-to-proposal residual')
    reconstructed = finite_vector(record['reconstructed_candidate6'], 6, 'Reconstructed candidate')
    require(np.array_equal(history, features[:84])
            and np.array_equal(proposal, features[84:])
            and np.array_equal(proposal, np.asarray(decision['ppo_proposal'][:6]))
            and np.array_equal(residual, np.asarray(decision['learned_residual_arm'])),
            'Target inputs or returned residual differ from the actual causal bridge')
    require(np.max(np.abs(proposal)) <= 1. and np.max(np.abs(target)) <= 1.
            and np.max(np.abs(residual)) <= 2., 'Target/residual action bounds differ')
    require(np.array_equal(np.clip(before_clip, -1., 1.), target)
            and np.allclose(residual, target - proposal, rtol=0, atol=1e-7)
            and np.allclose(reconstructed, np.clip(proposal + residual, -1., 1.), rtol=0, atol=1e-7)
            and np.allclose(reconstructed, target, rtol=0, atol=1e-7),
            'Absolute target reconstruction or clipping order differs')
    if decision['decision'] == 'learned_candidate':
        check = decision['candidate_checks']['learned_candidate']
        require(check['passed'] is True
                and np.allclose(decision['executed_action'][:6], target, rtol=0, atol=1e-7),
                'Executed learned candidate was not the admitted bounded absolute target')
    return target


def load_recording(folder, variant, protocol, condition):
    """Return the frozen recorder tuple plus decisions, using the NEW model SHA."""
    from run_runtime_baseline import CHECKPOINT_SHA256, NUMERIC_ATOL, digest, read, rows
    from run_validation_case import causal_features
    folder = Path(folder)
    require(variant in METHOD_POLICIES, 'Unknown action-target recording method')
    policy = METHOD_POLICIES[variant]
    component_sha = protocol['action_target_checkpoint_sha256']
    dataset_sha = protocol['action_target_dataset_sha256']
    legacy_variant = 'Learned_runtime' if policy == 'PPO' else 'CFM_frozen_filter'
    config, summary = read(folder / 'run_config.json'), read(folder / 'evaluation_summary.json')
    require(config['horizon_sensitivity_version'] == 'action_target_110_control_horizon_v1', 'Horizon identity differs')
    require(config['primary_method'] == variant and config['proposal_policy'] == policy
            and config['action_target_method_version'] == METHOD_VERSION
            and config['runtime_variant'] == legacy_variant and config['actor_input_mode'] == 'native_TCP'
            and config['privileged_wheel_pose_used'] is False and config['extra_actor_observations'] is False
            and config['checkpoint_sha256'] == CHECKPOINT_SHA256 and config['seeds'] == [0]
            and config['reset_mode'] == 'explicit_mount_pose'
            and config['reset_override_options'] == {'mount_pose': condition['mount_pose']}
            and config['training_condition'] == condition and config['validation_condition'] == condition
            and config['learned_component_checkpoint_sha256'] == component_sha
            and config['action_target_checkpoint_sha256'] == component_sha
            and config['learned_component_training_dataset_sha256'] == dataset_sha
            and config['learned_component_selected_epoch'] == 520
            and config['learned_neural_input_dimension'] == 84
            and config['learned_wrapper_input_dimension'] == 90
            and config['learned_current_proposal_in_neural_input'] is False
            and config['control_horizon'] == HORIZON and config['warmup_controls'] == 0
            and config['reward_changes'] is False
            and config['runtime_calibration_sha256'] == protocol['calibration_sha256'],
            'Runtime protocol or absolute-target model differs: ' + variant)
    require(summary['status'] == 'complete' and summary['verification']['passed'] is True
            and not summary['errors'] and summary['controls_completed'] == HORIZON
            and summary['completed_episodes'] == 1 and summary['physics_samples'] == (HORIZON*10),
            'Recording is incomplete: ' + variant)
    frames = [r for r in rows(folder / 'rollout.jsonl') if r.get('event') == 'frame']
    trace, decisions, actors, targets = (rows(folder / name) for name in
        ('action_state_trace.jsonl', 'filter_actions.jsonl', 'actor_inputs.jsonl', 'learned_action_targets.jsonl'))
    require([r['step'] for r in frames] == list(range((HORIZON+1)))
            and [r['control_id'] for r in trace] == list(range(1, (HORIZON+1)))
            and all([r['control'] for r in sequence] == list(range(1, (HORIZON+1)))
                    for sequence in (decisions, actors, targets)), 'Invalid state/action/target sequence')
    observed = rows(folder / 'measurements/evaluation/controls.jsonl')
    require([r['control_id'] for r in observed] == list(range(1, (HORIZON+1))), 'Invalid observed control sequence')
    previous = [0.] * 6
    for i, (t, decision, actor, control, target) in enumerate(zip(trace, decisions, actors, observed, targets)):
        before, after = frames[i], frames[i + 1]
        require(t['observation_before'] == before['observation']
                and t['observation_after'] == after['observation'], 'Pre-action observation timing differs')
        require(actor['input_unchanged'] is True
                and actor['actor_input'] == actor['environment_observation'] == t['observation_before'],
                policy + ' actor did not receive its own native TCP observation')
        require(decision['native_actor_input'] == actor['actor_input']
                and t['action'] == after['action'] == decision['ppo_proposal'], 'Native proposal binding differs')
        applied = np.asarray(control['action_at_wrapper'], dtype=float).reshape(-1)
        require(applied.shape == (7,) and np.isfinite(applied).all()
                and np.array_equal(np.asarray(decision['executed_action']), applied),
                'Executed command differs from the physics observer')
        packet = decision['runtime_observation']
        require(set(packet) == {'tcp_world_p_qwxyz', 'joint_positions', 'previous_arm', 'ppo_arm'}
                and packet['tcp_world_p_qwxyz'] == before['tcp_pose_p_qwxyz']
                and packet['joint_positions'] == before['joint_positions']
                and packet['previous_arm'] == previous and packet['ppo_arm'] == t['action'][:6],
                'Runtime input field/timing/history contract differs')
        require(np.allclose(decision['executed_arm'], applied[:6], atol=1e-7, rtol=0)
                and applied[6] == decision['ppo_proposal'][6], 'Arm or gripper execution convention differs')
        expected = causal_features([f['observation'] for f in frames[:i + 1]],
            [f['joint_positions'] for f in frames[:i + 1]],
            [r['executed_action'][:6] for r in decisions[:i]], decision['ppo_proposal'][:6])
        require(np.array_equal(np.asarray(decision['runtime_features_90'], dtype=np.float32), expected),
                'Causal features differ from this rollout\'s own executed-command history')
        validate_target_record(target, decision, variant, component_sha, dataset_sha)
        previous = applied[:6].tolist()
    measurements = folder / 'measurements/evaluation'
    manifest = read(measurements / 'manifest.json')
    require(manifest['closed'] is True and not manifest['errors']
            and (manifest['num_envs'], manifest['sim_freq'], manifest['control_freq'],
                 manifest['physics_batches'], manifest['control_calls']) == (1, 200, 20, (HORIZON*10), HORIZON)
            and manifest['physics_dt_s'] in (1. / 200., float(np.float32(1. / 200.)))
            and manifest['channels'][21:] == [f'{pair}_force_{axis}_N'
                for pair in ('hub', 'leg') for axis in 'xyz'], 'Invalid measured physics coverage or force units')
    chunks, cursor = [], 1
    for item in manifest['chunks']:
        name = item['file']; path = measurements / name
        require(Path(name).name == name and digest(path) == item['sha256'], 'Physics chunk hash/path differs')
        array = np.load(path, allow_pickle=False)
        require(array.shape == (item['batches'], 1, 27) and np.isfinite(array).all()
                and item['start_physics_batch'] == cursor
                and item['end_physics_batch'] == cursor + len(array) - 1, 'Physics chunk content/order differs')
        chunks.append(array[:, 0, :]); cursor += len(array)
    require(cursor == (HORIZON*10+1), 'Expected exactly 1100 physics samples')
    raw = np.concatenate(chunks).astype(float)
    resets = rows(measurements / 'resets.jsonl')
    require(len(resets) == 1, 'Expected one measured reset')
    reset = np.asarray(resets[0]['poses_p_qwxyz'][0], dtype=float)
    require(reset.shape == (21,) and np.isfinite(reset).all(), 'Invalid reset geometry')
    for index, name in enumerate(('wheel', 'hub', 'leg')):
        key = name + '_pose_p_qwxyz'; columns = slice(7 * index, 7 * (index + 1))
        require(np.allclose(frames[0][key], reset[columns], rtol=0, atol=NUMERIC_ATOL)
                and np.array_equal(np.asarray([r[key] for r in frames[1:]]), raw[9::10, columns]),
                'Evaluation object poses differ from measured physics')
    return (config, frames, raw, reset), decisions

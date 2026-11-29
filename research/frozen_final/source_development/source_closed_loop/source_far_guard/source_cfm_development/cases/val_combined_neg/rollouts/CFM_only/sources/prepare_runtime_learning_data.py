#!/usr/bin/env python3
"""Prepare causal CPU-only development demonstrations; never start a simulator.

Recompute the frozen PPO on native TCP observations. Privileged teacher actions
are offline targets, never features. This one-family export has no test split.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

CHECKPOINT_SHA = 'cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'
CASES = ('B', 'F-seating-reserve')
FORBIDDEN = ('wheel', 'hub_force', 'overlap', 'native_success', 'is_grasped',
             'recovery_phase', 'decision', 'worst_depth', 'worst_align', 'actor_input')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def table(path, rows):
    with Path(path).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def multiply(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return [w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y,
            w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W]


def normalize(q, np):
    q = np.asarray(q, dtype=float)
    require(np.isfinite(q).all() and np.linalg.norm(q) > 1e-9, 'Invalid pose quaternion')
    return q / np.linalg.norm(q)


def compose(a, b, np):
    qa, qb = normalize(a[3:], np), normalize(b[3:], np)
    rotation = multiply(multiply(qa, [0., *b[:3]]), [qa[0], *(-qa[1:])])[1:]
    return np.r_[np.asarray(a[:3]) + rotation, multiply(qa, qb)]


def inverse(pose, np):
    q = normalize(pose[3:], np)
    qi = np.r_[q[0], -q[1:]]
    p = multiply(multiply(qi, [0., *(-np.asarray(pose[:3]))]), q)[1:]
    return np.r_[p, qi]


def fixture_check(frames, np):
    # A fixed fixture is an explicit simulation/calibration assumption. Infer
    # its constant transform from TCP/target-frame observation, never the wheel.
    seat = compose(frames[0]['tcp_pose_p_qwxyz'], inverse(frames[0]['observation'], np), np)
    errors = []
    for frame in frames:
        predicted = compose(inverse(seat, np), frame['tcp_pose_p_qwxyz'], np)
        observed = np.asarray(frame['observation'])
        dp = 1000 * np.linalg.norm(predicted[:3] - observed[:3])
        dq = min(np.linalg.norm(predicted[3:] - normalize(observed[3:], np)),
                 np.linalg.norm(predicted[3:] + normalize(observed[3:], np)))
        errors.append((dp, dq))
    position = max(row[0] for row in errors)
    quaternion = max(row[1] for row in errors)
    require(position <= .01 and quaternion <= 1e-5,
            'Native observation is inconsistent with a fixed calibrated fixture')
    return dict(assumption='Fixed seated fixture calibration plus TCP forward kinematics; simulated noiseless proxies.',
                seated_pose_world_p_qwxyz=seat.tolist(), max_position_reconstruction_error_mm=position,
                max_quaternion_sign_invariant_l2_error=quaternion)


def load_actor(checkpoint, manifest, torch):
    require(digest(checkpoint) == CHECKPOINT_SHA, 'Frozen PPO checkpoint SHA differs')
    declaration = json.loads(manifest.read_text())
    require(declaration['checkpoint_sha256'] == CHECKPOINT_SHA, 'Checkpoint metadata SHA differs')
    require(digest(checkpoint.with_name('run_config.json')) == declaration['run_config_sha256'],
            'Original PPO configuration differs from checkpoint metadata')
    dims = declaration['semantics']['model_dimensions']
    require(dims['actor_obs_dim'] == 7 and dims['action_dim'] == 7,
            'Expected original seven-input, seven-action PPO')
    layers = []
    for incoming, outgoing in ((7, 256), (256, 256), (256, 256), (256, 7)):
        layers.append(torch.nn.Linear(incoming, outgoing))
        if outgoing == 256:
            layers.append(torch.nn.Tanh())
    actor = torch.nn.Sequential(*layers).cpu().eval()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    actor.load_state_dict({key.removeprefix('actor_mean.'): value for key, value in state.items()
                           if key.startswith('actor_mean.')}, strict=True)
    require(all(bool(torch.isfinite(p).all()) for p in actor.parameters()), 'Nonfinite actor weights')
    return actor, declaration


def proposals(actor, observations, torch):
    # The environment overrides gripper output with its fixed closing command.
    # Only the six normalized arm commands are learned and compared here.
    with torch.inference_mode():
        raw = actor(torch.as_tensor(observations, dtype=torch.float32, device='cpu'))
        return raw[:, :6].clamp(-1., 1.).numpy().copy()


def feature_names(history):
    names = []
    for lag in range(history):
        prefix = f'lag{lag}_'
        names += [prefix + 'tcp_in_calibrated_fixture_' + suffix for suffix in ('px_m', 'py_m', 'pz_m', 'qw', 'qx', 'qy', 'qz')]
        names += [prefix + f'joint_{j}_rad' for j in range(13)]
        names += [prefix + f'previous_executed_arm_{j}' for j in range(6)]
        names += [prefix + 'state_valid', prefix + 'previous_command_valid']
    names += [f'native_tcp_ppo_arm_{j}' for j in range(6)]
    require(not any(word in name for name in names for word in FORBIDDEN), 'Forbidden feature name')
    return names


def features(observations, joints, executed, proposed, history, np):
    """Allowed-array-only interface; no teacher phase, wheel truth, or outcomes."""
    rows = []
    for index in range(len(proposed)):
        row = []
        for lag in range(history):
            state = index - lag
            if state < 0:
                row += [0.] * 28
                continue
            previous = executed[state-1, :6] if state >= 1 else np.zeros(6)
            row += list(observations[state]) + list(joints[state]) + list(previous)
            row += [1., float(state >= 1)]
        rows.append(row + list(proposed[index]))
    return np.asarray(rows, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--session-dir', type=Path, required=True)
    parser.add_argument('--audit-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--history', type=int, default=3, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    project, session, output = (getattr(args, key).resolve() for key in ('project_dir', 'session_dir', 'output_dir'))
    require(not output.exists(), 'Use a fresh output directory; existing evidence is never overwritten')
    require(output != session / 'pair' and session / 'pair' not in output.parents, 'Do not write inside source pair')
    audit_path = args.audit_dir.resolve() / 'learning_data_readiness.json'
    audit = json.loads(audit_path.read_text())
    require(audit['current_protocol_uses_privileged_state'] is True, 'Unexpected original input protocol')
    inputs = {}
    for case in CASES:
        for name, expected in audit['inputs'][case].items():
            path = session / 'pair' / case / name
            require(digest(path) == expected, f'Audited source changed: {path}')
            inputs[str(path)] = expected
    summary_path = session / 'pair/pair_summary.json'
    require(digest(summary_path) == audit['source_pair_summary_sha256'], 'Original pair summary changed')
    source_summary = json.loads(summary_path.read_text())
    quality = source_summary['cases']['F-seating-reserve']
    require(quality['native_success_at_end'] is True
            and quality['reference_overlap_above_tol_frames'] == 0
            and quality['unknown_geometry_frames'] == 0
            and quality['valid_geometry_frames'] == 1001,
            'Teacher reference lacks complete success/no-sampled-overlap evidence')
    inputs[str(summary_path)] = digest(summary_path)
    geometry_path = session / 'pair/reference_geometry.jsonl'
    inputs[str(geometry_path)] = digest(geometry_path)
    checkpoint = project / 'runs/gripper-ppo-order2-baseline-1048576-20261102T173918.353732Z/final_ckpt.pt'
    checkpoint_manifest = checkpoint.with_name('final_ckpt.pt.metadata.json')
    actor, declaration = load_actor(checkpoint, checkpoint_manifest, torch)
    names = feature_names(args.history)
    arrays, context, row_index, diagnostics, calibrations = {}, [], [], {}, {}
    for case in CASES:
        run = session / 'pair' / case
        metadata = json.loads((run / 'run_config.json').read_text())
        require(metadata['checkpoint_sha256'] == CHECKPOINT_SHA, 'Run checkpoint differs')
        require(metadata['live_semantics'] == declaration['semantics'], 'Actor/controller semantics differ')
        require(metadata['source_run_config_sha256'] == declaration['run_config_sha256'],
                'Recorded training configuration differs')
        require(digest(run / 'source_checkpoint.metadata.json') == digest(checkpoint_manifest),
                'Recorded checkpoint metadata differs')
        require(digest(run / 'sources/gripper_worker.py') == metadata['loader_source_sha256'],
                'Recorded PPO architecture loader source differs')
        arm = metadata['live_semantics']['action_semantics']['controller_config']['arm']
        require(arm['normalize_action'] is True and arm['use_delta'] is True
                and arm['use_target'] is False, 'Arm action normalization/delta semantics differ')
        require(metadata['control_horizon'] == 100 and metadata['control_freq'] == 20, 'Unexpected horizon/frequency')
        frames = [row for row in read_rows(run / 'rollout.jsonl') if row.get('event') == 'frame']
        trace = read_rows(run / 'action_state_trace.jsonl')
        actions = read_rows(run / ('actor_inputs.jsonl' if case == 'B' else 'filter_actions.jsonl'))
        require([row['step'] for row in frames] == list(range(101)), 'Missing, duplicate or unordered control states')
        require([row['control_id'] for row in trace] == list(range(1, 101)), 'Invalid action-state trace order')
        require([row['control'] for row in actions] == list(range(1, 101)), 'Invalid teacher/input log order')
        for index, record in enumerate(trace):
            require(record['observation_before'] == frames[index]['observation'], 'Pre-action timing differs')
            require(record['observation_after'] == frames[index+1]['observation'], 'Post-action timing differs')
            require(record['action'] == frames[index+1]['action'], 'Logged proposal differs across source logs')
            if case != 'B':
                require(actions[index]['ppo_proposal'] == record['action'], 'Teacher proposal timing differs')
        observations = np.asarray([row['observation'] for row in frames], dtype=np.float32)
        joints = np.asarray([row['joint_positions'] for row in frames], dtype=np.float32)
        require(observations.shape == (101, 7) and joints.shape == (101, 13), 'Unexpected observation/joint dimensions')
        executed = np.asarray([r['action'] for r in trace] if case == 'B' else
                              [r['executed_action'] for r in actions], dtype=np.float32)
        original = np.asarray([r['action'] for r in trace], dtype=np.float32)[:, :6]
        require(executed.shape == (100, 7), 'Unexpected executed action dimensions')
        require(np.isfinite(executed).all() and np.abs(executed[:, :6]).max() <= 1.000001, 'Invalid normalized teacher commands')
        recorded_input = np.asarray([row['actor_input'] for row in actions], dtype=np.float32)
        native = proposals(actor, observations[:-1], torch)
        reproduced = proposals(actor, recorded_input, torch)
        reproduction_error = float(np.max(np.abs(reproduced - original)))
        require(reproduction_error <= 5e-6, 'Frozen actor failed same-input reproduction; no dataset exported')
        calibrations[case] = fixture_check(frames, np)
        x = features(observations[:-1], joints[:-1], executed, native, args.history, np)
        require(x.shape == (100, len(names)) and np.isfinite(x).all(), 'Invalid feature tensor')
        # Explicitly challenge time alignment: corrupt current/future actions and
        # future observations. Features for this decision must stay unchanged.
        for index in range(100):
            changed_obs, changed_joint, changed_exec = observations.copy(), joints.copy(), executed.copy()
            changed_obs[index+1:] = 123.
            changed_joint[index+1:] = 456.
            changed_exec[index:] = 789.
            check = features(changed_obs[:-1], changed_joint[:-1], changed_exec, native, args.history, np)
            require(np.array_equal(check[index], x[index]), 'Current/future information leaked into features')
        # Feature construction has no access to these separate evaluation fields.
        changed_frames = copy.deepcopy(frames)
        for frame in changed_frames:
            for key in tuple(frame):
                if any(word in key for word in FORBIDDEN):
                    frame[key] = None
        safe_obs = np.asarray([r['observation'] for r in changed_frames[:-1]], dtype=np.float32)
        safe_joint = np.asarray([r['joint_positions'] for r in changed_frames[:-1]], dtype=np.float32)
        require(np.array_equal(features(safe_obs, safe_joint, executed, native, args.history, np), x),
                'Privileged evaluation fields leaked into features')
        key = 'B_diagnostic' if case == 'B' else 'F_development'
        arrays[key + '_X'] = x
        arrays[key + '_native_ppo_arm'] = native
        arrays[key + '_control'] = np.arange(1, 101, dtype=np.int32)
        if case != 'B':
            require(frames[-1]['native_success'] is True, 'Expected the preserved successful teacher reference')
            arrays[key + '_teacher_arm'] = executed[:, :6]
            arrays[key + '_residual_target'] = executed[:, :6] - native
            require(np.allclose(native + arrays[key + '_residual_target'], executed[:, :6], atol=2e-7, rtol=0),
                    'Residual target reconstruction differs')
        delta = np.abs(native - original)
        diagnostics[case] = dict(rows=100, feature_dimension=len(names),
            same_privileged_input_cpu_reproduction_max_abs=reproduction_error,
            native_vs_recorded_privileged_arm_max_abs=float(delta.max()),
            native_vs_recorded_privileged_arm_mean_abs=float(delta.mean()),
            native_vs_recorded_privileged_changed_controls=int(np.count_nonzero(np.any(delta > 5e-6, axis=1))),
            feature_privileged_field_mutation_invariant=True, current_and_future_action_mutation_invariant=True)
        for index in range(100):
            row_index.append(dict(case=case, control=index+1, pre_action_frame=index,
                initial_condition_family='nominal_seed0_shared_B_F', split='development_only',
                role='diagnostic_no_action_target' if case == 'B' else 'offline_oracle_action_teacher',
                source_rollout_sha256=inputs[str(run / 'rollout.jsonl')]))
            context.append(dict(case=case, control=index+1,
                recorded_privileged_proposal_json=json.dumps(original[index].tolist()),
                teacher_decision=actions[index].get('decision', 'unfiltered_B'),
                teacher_phase=actions[index].get('recovery_phase'),
                post_native_success=frames[index+1]['native_success'],
                post_depth_mm=frames[index+1]['worst_depth_mm'],
                post_lateral_mm=frames[index+1]['worst_align_dist_mm'],
                use='OFFLINE_CONTEXT_ONLY; not model features or native-PPO risk labels'))
    for path, expected in inputs.items():
        require(digest(path) == expected, 'Original source changed while preparing data')
    require(digest(summary_path) == audit['source_pair_summary_sha256'], 'Source pair summary changed')
    contract = dict(version=1, status='candidate_development_feature_contract', history_states=args.history,
        actor_input='Current native 7D TCP pose in a fixed calibrated seated fixture frame; original quaternion convention.',
        learner_input='Current and past native TCP poses, simulated joint encoder values, past executed normalized arm commands, validity masks, recomputed current native-TCP PPO arm proposal.',
        labels='Offline privileged F teacher executed arm minus native-TCP PPO arm; six normalized components, not metres/radians.',
        feature_dimension=len(names), feature_names=names,
        assumptions=['Fixed known fixture calibration; reconstructed constant calibration recorded separately.',
                     'Noiseless simulator TCP FK/joints stand in for proprioception; no hardware sensor validation.',
                     'No wheel-tracking camera is assumed or implemented.',
                     'Past executed commands are available before each control; padding masks are explicit.'],
        excluded_inputs=['True wheel pose', 'privileged actor input/proposal', 'phase/decision',
                         'exact depth/lateral error', 'overlap/force', 'native success or true grasp flag',
                         'future frame or current executed teacher action', 'control index/time/rollout ID'],
        runtime_guard_recovery_hold_status='NOT IMPLEMENTED under this restricted contract. Original F remains an oracle reference.',
        runtime_safety_or_observability_guarantee=False,
        output_rule='Clip native-PPO arm plus predicted residual to [-1,1]. Gripper retains the original environment closing rule.',
        normalization='Not fitted. Fit later on training families only; apply frozen statistics to validation/test.',
        outcome_label_warning='B outcomes describe executed wheel-aware B actions; they do not label the recomputed native-TCP PPO counterfactual.')
    summary = dict(status='development_data_prepared', created_utc=datetime.now(timezone.utc).isoformat(),
        simulation_started=False, learner_trained=False, checkpoint_sha256=CHECKPOINT_SHA,
        source_session=str(session), audit_sha256=digest(audit_path), script_sha256=digest(__file__),
        teacher_reference_metrics=quality,
        checkpoint_metadata_sha256=digest(checkpoint_manifest),
        torch_version=torch.__version__, numpy_version=np.__version__, actor_compute_device='cpu',
        teacher_rows=100, B_diagnostic_rows=100, feature_dimension=len(names), residual_target_dimension=6,
        independent_initial_condition_families=1, validation_rows=0, held_out_test_rows=0,
        row_random_split_allowed=False, train_eval_ready=False, runtime_filter_ready=False,
        diagnostics=diagnostics, fixture_calibration_checks=calibrations,
        pending=['Collect distinct grouped training/validation/test initial conditions with a frozen protocol.',
                 'Include a training-calibrated fixed grasp-transform baseline; TCP-only hidden wheel state may be unobservable.',
                 'Implement final guard, fallback and hold using declared runtime estimates, with no true-state leak.',
                 'Train a small residual model and evaluate the entire closed-loop pipeline against information-matched baselines.',
                 'Counterfactual native-PPO risk labels require their own execution or explicitly named geometric predictions.'],
        source_sha256=inputs, original_summary_unchanged=True)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'development_demonstrations.npz', **arrays)
    table(output / 'row_index.csv', row_index)
    table(output / 'OFFLINE_CONTEXT_NOT_FEATURES.csv', context)
    save(output / 'feature_contract.json', contract)
    save(output / 'preparation_summary.json', summary)
    save(output / 'fixture_calibration_checks.json', calibrations)
    hashes = {path.name:digest(path) for path in sorted(output.iterdir()) if path.is_file()}
    save(output / 'files_sha256.json', hashes)
    print('RUNTIME_DATA_PREP ' + json.dumps({k:summary[k] for k in ('status', 'teacher_rows', 'B_diagnostic_rows',
        'feature_dimension', 'residual_target_dimension', 'independent_initial_condition_families',
        'validation_rows', 'held_out_test_rows', 'learner_trained', 'train_eval_ready', 'runtime_filter_ready')}), flush=True)
    print('PROPOSAL_RECOMPUTATION ' + json.dumps(diagnostics), flush=True)
    print('RUNTIME_DATA_DIRECTORY: ' + str(output), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f'RUNTIME_DATA_PREP_FAILED: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        raise SystemExit(1)

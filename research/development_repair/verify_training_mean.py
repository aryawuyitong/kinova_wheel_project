#!/usr/bin/env python3
"""Verify the four TRAIN-mean development rollouts using only Python standard libraries.

Reads saved arrays, CSV and logs only. No model inference, simulation,
training, geometry execution, network access or checkpoint deserialization.
"""
from __future__ import annotations
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import struct

CASES = ('val_combined_neg', 'val_combined_pos')
METHODS = ('Classical_training_mean_nominal', 'Learned_training_mean_nominal')
PPO_SHA = 'cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'
POSE_SHA = 'ef283eed08e3400cee96f6c34908def79e229984595ee4c581d3e311a65003cb'
RESIDUAL_SHA = 'a7ae5f878be1002bcd20093fe3b5980b4ccfd36c97727f8a0a8536595d9d6ab9'
POSE_JOB_SHA = '2bd4bf21aea7e2f9f540ae23ad9b3422a395b88019c7b7086f2ed5cc1c74ffce'
V2_SHA = '7130af906cb72ea6d44d7cb1a1b9afbb073da6ae02e89b27aa7bbea05a03756d'
PRIMARY_SHA = '84bbbd7c55fb3f2dca7ba9b35c0146cc6a66f7b4f5d737b65ff0cfe32e1964b9'
INDEX = 'training_mean_files.sha256'
TOLERANCE_MM3 = .001
TRAINING_MEAN7 = [-0.06884630893344937, 0.0003042434140643078, 0.010129532800184651,
    0.2936330642907769, 0.6829140106600499, 0.34869119061576453, 0.5708086642530701]
TRAINING_MEAN_POSE_SHA = '1c6952acff464360d2b93ccbf849a7a72d92a901a791360e52ab0bacdc711327'


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    def invalid(value):
        raise ValueError('Nonfinite JSON constant: '+value)
    return json.loads(Path(path).read_text(encoding='ascii'), parse_constant=invalid)


def rows(path):
    def invalid(value):
        raise ValueError('Nonfinite JSON constant: '+value)
    return [json.loads(line, parse_constant=invalid) for line in
        Path(path).read_text(encoding='ascii').splitlines() if line.strip()]


def verify_snapshot(root, expected):
    root = Path(root).absolute()
    require(root.is_dir() and not root.is_symlink(), 'Invalid evidence directory')
    root = root.resolve()
    index = root/INDEX
    require(len(expected) == 64 and all(c in '0123456789abcdef' for c in expected)
        and index.is_file() and not index.is_symlink() and digest(index) == expected,
        'Source snapshot anchor differs')
    declarations = {}
    for line in index.read_text(encoding='ascii').splitlines():
        sha, name = line[:64], line[66:]
        path = PurePosixPath(name)
        require(line[64:66] == '  ' and len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)
            and name and name not in declarations and name != INDEX and path.as_posix() == name
            and not path.is_absolute() and '..' not in path.parts and '\\' not in name,
            'Invalid evidence snapshot entry')
        declarations[name] = sha
    actual = set()
    for file in root.rglob('*'):
        require(not file.is_symlink(), 'Symlink in immutable evidence')
        if file.is_file():
            actual.add(file.relative_to(root).as_posix())
    require(actual == set(declarations)|{INDEX}, 'Evidence file-set coverage differs')
    for name, sha in declarations.items():
        require(digest(root/name) == sha, 'Changed evidence file: '+name)
    return declarations


def read_npy(path, expected_shape):
    """Decode only finite C-order little-endian float arrays; never unpickle."""
    with Path(path).open('rb') as stream:
        require(stream.read(6) == b'\x93NUMPY', 'Invalid physics NPY magic')
        version = stream.read(2)
        require(version in (b'\x01\x00', b'\x02\x00', b'\x03\x00'), 'Unsupported NPY version')
        width = 2 if version[0] == 1 else 4
        header_size = struct.unpack('<H' if width == 2 else '<I', stream.read(width))[0]
        require(0 < header_size <= 100000, 'Invalid NPY header size')
        header = ast.literal_eval(stream.read(header_size).decode('utf8' if version[0] == 3 else 'latin1'))
        require(tuple(header['shape']) == tuple(expected_shape) and header['fortran_order'] is False
            and header['descr'] in ('<f4', '<f8'), 'Unexpected physics shape/order/dtype')
        raw = stream.read()
    count = math.prod(expected_shape)
    size, code = (4, 'f') if header['descr'] == '<f4' else (8, 'd')
    require(len(raw) == count*size, 'Truncated or extra physics array data')
    values = struct.unpack('<'+str(count)+code, raw)
    require(all(math.isfinite(v) for v in values), 'Nonfinite physics sample')
    return [values[i:i+27] for i in range(0, count, 27)]


def validate_force_timing(manifest):
    """Accept exactly the canonical double or its correctly rounded float32."""
    require(manifest['channels'][21:] ==
        [f'{p}_force_{a}_N' for p in ('hub', 'leg') for a in 'xyz'],
        'Force channels differ')
    require(manifest['sim_freq'] == 200 and manifest['control_freq'] == 20,
        'Simulation or control frequency differs')
    expected = 1. / manifest['sim_freq']
    rounded_single = struct.unpack('<f', struct.pack('<f', expected))[0]
    require(type(manifest['physics_dt_s']) in (int, float), 'Sample period must be a JSON number')
    recorded = float(manifest['physics_dt_s'])
    require(math.isfinite(recorded) and recorded in (expected, rounded_single),
        'Sample period is neither canonical 1/sim_freq nor its exact float32 representation')
    return dict(recorded_physics_dt_s=recorded, canonical_physics_dt_s=expected,
        float32_physics_dt_s=rounded_single,
        encoding='float64_canonical' if recorded == expected else 'float32_rounded')


def physics_rows(run):
    folder = run/'measurements/evaluation'
    manifest = read(folder/'manifest.json')
    require(manifest['closed'] is True and not manifest['errors']
        and (manifest['num_envs'], manifest['sim_freq'], manifest['control_freq'],
             manifest['physics_batches'], manifest['control_calls']) == (1, 200, 20, 1000, 100),
        'Incomplete physics recording')
    validate_force_timing(manifest)
    result, cursor = [], 1
    for entry in manifest['chunks']:
        name = entry['file']
        require(Path(name).name == name and digest(folder/name) == entry['sha256']
            and entry['start_physics_batch'] == cursor and entry['end_physics_batch'] == cursor+entry['batches']-1,
            'Physics chunk identity/order differs')
        result.extend(read_npy(folder/name, (entry['batches'], 1, 27)))
        cursor += entry['batches']
    require(cursor == 1001 and len(result) == 1000, 'Expected exactly 1000 physics samples')
    return result


def fixture_axis(q):
    w, x, y, z = [float(v) for v in q]
    norm = math.sqrt(w*w+x*x+y*y+z*z)
    require(abs(norm-1.) <= 1e-3, 'Invalid fixture quaternion')
    w, x, y, z = [v/norm for v in (w, x, y, z)]
    return (2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y))


def multiply(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return [w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y,
        w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W]


def compose(a, b):
    qa, qb = a[3:], b[3:]
    qa = [x/math.sqrt(sum(v*v for v in qa)) for x in qa]
    qb = [x/math.sqrt(sum(v*v for v in qb)) for x in qb]
    rotated = multiply(multiply(qa, [0., *b[:3]]), [qa[0], -qa[1], -qa[2], -qa[3]])[1:]
    return [a[i]+rotated[i] for i in range(3)]+multiply(qa, qb)


def inverse(a):
    q = a[3:]
    q = [v/math.sqrt(sum(w*w for w in q)) for v in q]
    qi = [q[0], -q[1], -q[2], -q[3]]
    return multiply(multiply(qi, [0., *[-v for v in a[:3]]]), q)[1:]+qi


def error_stats(values):
    values = sorted(float(v) for v in values)
    require(len(values) == 100 and all(math.isfinite(v) for v in values), 'Invalid pose error series')
    index = .95*(len(values)-1)
    low = int(index)
    p95 = values[low]+(index-low)*(values[min(low+1, len(values)-1)]-values[low])
    return dict(samples=100, median=(values[49]+values[50])/2, p95=p95, max=values[-1])


def independent_metrics(frames, raw, geometry, fixture):
    require(len(raw) == 1000 and [r['physics_sample'] for r in geometry] == list(range(1001)),
        'Missing physics or evaluation geometry states')
    require([f['step'] for f in frames] == list(range(101)) and
        all(type(f['native_success']) is bool for f in frames), 'Invalid native-success frame series')
    hub = [math.sqrt(sum(v*v for v in r[21:24])) for r in raw]
    leg = [math.sqrt(sum(v*v for v in r[24:27])) for r in raw]
    volumes = []
    for r in geometry:
        value = r.get('reference_total_wheel_hub_overlap_mm3')
        if (r.get('geometry_valid') is True and isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0):
            volumes.append(float(value))
    axis = fixture_axis(fixture[3:])
    late = 1000*sum((frames[80]['wheel_pose_p_qwxyz'][i]-frames[100]['wheel_pose_p_qwxyz'][i])*axis[i] for i in range(3))
    final = frames[-1]
    require(all(type(f['is_grasped']) is bool for f in frames), 'Invalid grasp-state frame series')
    first_grasp = next((f['step'] for f in frames if f['is_grasped']), None)
    grasp_losses = [f['step'] for f in frames[1:] if first_grasp is not None
        and f['step'] > first_grasp and not f['is_grasped']]
    streak = 0
    for frame in reversed(frames[1:]):
        if not frame['native_success']:
            break
        streak += 1
    return dict(native_success_at_end=final['native_success'],
        final_is_grasped=final['is_grasped'], first_confirmed_grasp_control=first_grasp,
        grasp_loss_controls=grasp_losses, grasp_loss_control_count=len(grasp_losses),
        terminal_native_success_streak_controls=streak,
        first_native_success_control=next((r['step'] for r in frames[1:] if r['native_success']), None),
        worst_depth_at_end_mm=final['worst_depth_mm'], worst_lateral_at_end_mm=final['worst_align_dist_mm'],
        valid_geometry_frames=len(volumes), unknown_geometry_frames=1001-len(volumes),
        reference_overlap_above_tol_frames=sum(v > TOLERANCE_MM3 for v in volumes),
        peak_reference_overlap_mm3=max(volumes) if volumes else None,
        peak_hub_net_force_N=max(hub), peak_leg_net_force_N=max(leg),
        hub_force_magnitude_integral_Ns=math.fsum(hub)/200,
        first_nonzero_hub_force_sample=next((k for k, v in enumerate(hub, 1) if v > 0.), None),
        axial_advance_controls_81_100_mm=late, late_stall_flag=not final['native_success'] and late < 1.)


def f32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def flattened(values):
    while isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
        values = values[0]
    return values


def close(left, right, label):
    if isinstance(right, list):
        require(left == right, 'Metric differs: '+label)
    elif right is None or isinstance(right, bool):
        require(left is right, 'Metric differs: '+label)
    else:
        require(isinstance(left, (int, float)) and math.isfinite(float(left))
            and math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-7), 'Metric differs: '+label)


def largest_symmetric_eigenvector(matrix):
    """Jacobi diagonalization of a four-by-four symmetric Markley matrix."""
    a = [list(row) for row in matrix]
    vectors = [[float(i == j) for j in range(4)] for i in range(4)]
    for _ in range(256):
        p, q = max(((i, j) for i in range(4) for j in range(i+1, 4)),
            key=lambda pair: abs(a[pair[0]][pair[1]]))
        if abs(a[p][q]) <= 1e-16:
            break
        tau = (a[q][q]-a[p][p])/(2*a[p][q])
        t = math.copysign(1., tau)/(abs(tau)+math.sqrt(1+tau*tau))
        c = 1/math.sqrt(1+t*t); s = t*c
        off = a[p][q]
        a[p][p] -= t*off; a[q][q] += t*off
        a[p][q] = a[q][p] = 0.
        for k in range(4):
            if k not in (p, q):
                ap, aq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c*ap-s*aq
                a[k][q] = a[q][k] = s*ap+c*aq
            vp, vq = vectors[k][p], vectors[k][q]
            vectors[k][p] = c*vp-s*vq
            vectors[k][q] = s*vp+c*vq
    else:
        raise ValueError('Markley mean eigensolver did not converge')
    index = max(range(4), key=lambda j: a[j][j])
    result = [vectors[k][index] for k in range(4)]
    norm = math.sqrt(math.fsum(v*v for v in result))
    return [v/norm for v in result]


def training_mean(poses, families):
    require(len(poses) == len(families) > 0, 'Missing mean calibration rows')
    counts = {family: families.count(family) for family in set(families)}
    weights = [1./(len(counts)*counts[family]) for family in families]
    matrix = [[math.fsum(w*pose[3+i]*pose[3+j] for w, pose in zip(weights, poses))
        for j in range(4)] for i in range(4)]
    quaternion = largest_symmetric_eigenvector(matrix)
    if math.fsum(a*b for a, b in zip(quaternion, poses[0][3:])) < 0:
        quaternion = [-v for v in quaternion]
    return [math.fsum(w*pose[i] for w, pose in zip(weights, poses)) for i in range(3)]+quaternion


def finite_pose(value, label):
    require(isinstance(value, list) and len(value) == 7 and
        all(type(v) in (int, float) and math.isfinite(v) for v in value)
        and abs(math.fsum(v*v for v in value[3:])-1.) < 1e-5, 'Invalid pose: '+label)
    return value


def verify_calibration(root):
    """Bind copied source tables to the frozen full-budget index before reading labels."""
    root = Path(root)
    folder = root/'calibration_sources'
    index = folder/'full_budget_files.sha256'
    require(digest(index) == POSE_JOB_SHA, 'TRAIN-mean full-budget source anchor differs')
    declarations = {}
    for line in index.read_text(encoding='ascii').splitlines():
        sha, name = line[:64], line[66:]
        path = PurePosixPath(name)
        require(len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)
            and line[64:66] == '  ' and name and name not in declarations
            and path.as_posix() == name and not path.is_absolute() and '..' not in path.parts
            and '\\' not in name, 'Invalid full-budget source index entry')
        declarations[name] = sha
    for name in ('prepared_data.npz', 'per_row_predictions.csv', 'split_index.csv', 'summary.json'):
        require(declarations.get('fit/'+name) == digest(folder/name), 'Copied source differs: '+name)
    source = read(folder/'summary.json')
    require(source['train_cases'] == 8 and source['train_rows'] == 1600
        and source['teacher_train_rows'] == source['runtime_train_rows'] == 800
        and source['all_original_training_task_failures_included'] is True,
        'Source excluded a training family, cohort or failure')
    with (folder/'split_index.csv').open(newline='') as stream:
        split_rows = list(csv.DictReader(stream))
    train_keys = set()
    all_keys = set()
    for row in split_rows:
        key = (row['split'], row['cohort'], row['case'], int(row['control']))
        require(key not in all_keys and row['label_scope'] == 'offline_reference_only'
            and int(row['pre_action_frame']) == key[3]-1 and 1 <= key[3] <= 100,
            'Invalid source split index timing or duplicate row')
        all_keys.add(key)
        if row['split'] == 'train':
            train_keys.add(key)
    families = {key[2] for key in train_keys}
    require(len(all_keys) == 2000 and len(train_keys) == 1600 and len(families) == 8
        and train_keys == {('train', cohort, family, control) for cohort in ('teacher', 'runtime')
            for family in families for control in range(1, 101)}
        and not families & {key[2] for key in all_keys-train_keys}, 'TRAIN-only family/cohort coverage differs')
    poses, case_ids, seen, prior = [], [], set(), None
    with (folder/'per_row_predictions.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method'] != 'train_mean_grasp':
                continue
            key = (row['split'], row['cohort'], row['case'], int(row['control']))
            require(key in all_keys and key not in seen, 'Duplicate or unknown existing mean-baseline row')
            seen.add(key)
            predicted = finite_pose(json.loads(row['predicted_grasp_p_qwxyz']), 'existing mean prediction')
            if prior is None:
                prior = predicted
            require(predicted == prior, 'Existing full-budget mean baseline varies by row')
            if key in train_keys:
                poses.append(finite_pose(json.loads(row['true_grasp_offline_label_p_qwxyz']), 'TRAIN label'))
                case_ids.append(key[2])
    require(seen == all_keys and len(poses) == 1600, 'Missing existing mean predictions or TRAIN labels')
    recomputed = training_mean(poses, case_ids)
    require(max(abs(a-b) for a, b in zip(prior, recomputed)) <= 1e-12,
        'Independently recomputed TRAIN mean differs from existing CSV baseline')
    require(max(abs(a-b) for a, b in zip(prior, source['training_mean_grasp7'])) <= 1e-12,
        'Existing source summary mean differs from CSV baseline')
    calibration = read(root/'training_mean_calibration.json')
    require(calibration['mean_grasp_tcp_p_qwxyz'] == prior == TRAINING_MEAN7
        and hashlib.sha256(json.dumps(prior, separators=(',', ':'), allow_nan=False).encode('ascii')).hexdigest()
            == calibration['training_mean_pose_sha256'] == TRAINING_MEAN_POSE_SHA,
        'Selected constant differs from exact existing baseline')
    require(calibration['source_snapshot_sha256'] == POSE_JOB_SHA
        and calibration['mean_fit_rows'] == 1600 and calibration['mean_fit_families'] == 8
        and calibration['mean_fit_cohorts'] == ['teacher', 'runtime']
        and calibration['all_training_failures_retained'] is True
        and calibration['original_training_task_failure_cases'] == 5
        and calibration['development_used_to_fit_mean'] is False
        and calibration['development_labels_read_for_mean'] is False
        and calibration['live_wheel_state_used_for_calibration'] is False
        and calibration['all_rows_retained_without_outcome_filtering'] is True
        and calibration['optimizer_updates'] == 0, 'TRAIN-mean calibration scope differs')
    for name in ('prepared_data.npz', 'per_row_predictions.csv', 'split_index.csv', 'summary.json'):
        require(calibration['source_files_sha256'][name] == digest(folder/name), 'Calibration metadata source SHA differs')
    return prior, digest(root/'training_mean_calibration.json'), dict(
        source_snapshot_sha256=POSE_JOB_SHA, train_rows=1600, training_families=8,
        teacher_rows=800, runtime_rows=800, validation_labels_used_to_fit=False,
        failed_training_trajectories_retained=True, source_baseline_rows_verified=2000,
        independently_recomputed_max_abs=max(abs(a-b) for a, b in zip(prior, recomputed)))


def compare_reset_snapshots(expected, observed):
    require(all(expected[k] == observed[k] for k in ('seed', 'reset_mode', 'mount_pose'))
        and all(s['control_step'] == s['physics_samples'] == 0 for s in (expected, observed)),
        'Reset plan or zero-step state differs')
    def vector(a, b, pose=False):
        require(len(a) == len(b) > 0 and all(type(v) in (int, float) and math.isfinite(v) for v in a+b),
            'Invalid reset vector')
        b = list(b)
        if pose:
            require(len(a) == 7 and all(abs(sum(v*v for v in q)-1.) < 1e-3 for q in (a[3:], b[3:])),
                'Invalid reset quaternion')
            if sum(x*y for x, y in zip(a[3:], b[3:])) < 0.:
                b[3:] = [-v for v in b[3:]]
        require(max(abs(x-y) for x, y in zip(a, b)) <= 2e-6, 'Measured reset vector differs')
    for key in ('observation', 'seated_pose_p_qwxyz'):
        vector(expected[key], observed[key], True)
    vector(expected['seated_axis_world'], observed['seated_axis_world'])
    for group, names in (('robot_state', ('robot_pose_p_qwxyz', 'tcp_pose_p_qwxyz')),
        ('actor_states', ('wheel_pose_p_qwxyz', 'hub_pose_p_qwxyz', 'leg_pose_p_qwxyz'))):
        for key in names:
            vector(expected[group][key], observed[group][key], True)
    for key in ('qpos', 'qvel'):
        vector(expected['robot_state'][key], observed['robot_state'][key])
    for key in ('wheel_linear_velocity_m_s', 'wheel_angular_velocity_rad_s'):
        vector(expected['actor_states'][key], observed['actor_states'][key])


def verify_reused_ppo(root, case, item, config, reset):
    folder = root/'reused_ppo_baseline_sources'/case
    index = folder/'validation_job_files.sha256'
    require(digest(index) == item['source_validation_snapshot_sha256'] == PRIMARY_SHA,
        'Reused PPO-only archive anchor differs')
    declarations = {}
    for line in index.read_text(encoding='ascii').splitlines():
        name = line[66:]; path = PurePosixPath(name)
        require(line[64:66] == '  ' and len(line[:64]) == 64
            and all(c in '0123456789abcdef' for c in line[:64])
            and name and name not in declarations and not path.is_absolute()
            and path.as_posix() == name and '..' not in path.parts and '\\' not in name,
            'Invalid reused PPO source index')
        declarations[name] = line[:64]
    names = {'comparison.json': f'cases/{case}/comparison.json',
        'run_config.json': f'cases/{case}/rollouts/PPO_only_runtime/run_config.json',
        'reset_snapshot.json': f'cases/{case}/rollouts/PPO_only_runtime/reset_snapshot.json'}
    for name, original in names.items():
        require(declarations.get(original) == digest(folder/name) == item['source_files_sha256'][name],
            'Reused PPO source file differs: '+name)
    previous = read(folder/'run_config.json')
    for key in ('checkpoint_sha256', 'source_run_config_sha256', 'effective_env_kwargs', 'live_semantics',
        'asset_sha256', 'reset_override_options', 'seeds', 'sim_freq', 'control_freq', 'control_horizon',
        'training_condition', 'effective_ignore_terminations', 'shared_worker_source_sha256'):
        require(previous[key] == config[key], 'Reused PPO native configuration differs: '+key)
    compare_reset_snapshots(read(folder/'reset_snapshot.json'), reset)
    old = read(folder/'comparison.json')
    require(item['reused_existing_rollout'] is True and item['new_rollouts'] == 0
        and item['method'] == 'PPO_only_runtime' and item['metrics'] == old['methods']['PPO_only_runtime']
        and item['metrics']['changed_arm_controls'] == 0
        and old['controls_per_rollout'] == 100 and old['physics_samples_per_rollout'] == 1000
        and item['matched_reset_with_new_training_mean'] is True
        and item['native_configuration_matches'] is True and item['force_damage_limit_N'] is None,
        'Reused PPO-only reference provenance or reported metric differs')


def verify_run(run, public_method, metric, mean, calibration_sha):
    config = read(run/'run_config.json')
    learned = public_method == METHODS[1]
    require(config['estimated_pose_method'] == public_method
        and config['runtime_method_version'] == 'training_mean_nominal_test'
        and config['runtime_variant'] == ('Learned_runtime' if learned else 'Classical_runtime')
        and config['actor_input_mode'] == 'native_TCP' and config['privileged_wheel_pose_used'] is False
        and config['extra_actor_observations'] is False and config['runtime_decision_ground_truth_access'] is False
        and config['grasp_estimator_checkpoint_sha256'] is None
        and config['grasp_estimator_used_for_control'] is False
        and config['fixed_training_mean_used_for_control'] is True
        and config['training_mean_calibration_sha256'] == calibration_sha
        and config['training_mean_pose_sha256'] == TRAINING_MEAN_POSE_SHA
        and config['fixed_grasp_tcp_p_qwxyz'] == mean
        and config['learned_component_checkpoint_sha256'] == RESIDUAL_SHA
        and config['learned_component_used_for_control'] is learned
        and config['empirical_envelope_ignored_for_estimation_branch'] is True
        and config['native_success_used_for_control_or_stopping'] is False
        and config['runtime_screen_parameters']['scenario_count'] == 1
        and config['checkpoint_sha256'] == PPO_SHA and config['control_horizon'] == 100,
        'Runtime TRAIN-mean method or information contract differs')
    frames = [r for r in rows(run/'rollout.jsonl') if r.get('event') == 'frame']
    actions, actors = rows(run/'filter_actions.jsonl'), rows(run/'actor_inputs.jsonl')
    controls = rows(run/'measurements/evaluation/controls.jsonl')
    evaluation = read(run/'evaluation_summary.json')
    require(evaluation['status'] == 'complete' and evaluation['verification']['passed'] is True
        and not evaluation['errors'] and evaluation['controls_completed'] == 100
        and evaluation['physics_samples'] == 1000 and evaluation['completed_episodes'] == 1,
        'Rollout recording did not close completely')
    require([r['step'] for r in frames] == list(range(101))
        and [r['control'] for r in actions] == [r['control'] for r in actors]
        == [r['control_id'] for r in controls] == list(range(1, 101)), 'Incomplete control coverage')
    previous = [0.]*6
    position_errors, rotation_errors = [], []
    for k, (action, actor, measured) in enumerate(zip(actions, actors, controls)):
        packet = action['runtime_observation']
        require(set(packet) == {'tcp_world_p_qwxyz', 'joint_positions', 'previous_arm', 'ppo_arm'}
            and packet['tcp_world_p_qwxyz'] == frames[k]['tcp_pose_p_qwxyz']
            and packet['joint_positions'] == frames[k]['joint_positions']
            and packet['previous_arm'] == previous and packet['ppo_arm'] == action['ppo_proposal'][:6],
            'Runtime state/history binding differs')
        require(actor['input_unchanged'] is True and actor['actor_input'] == actor['environment_observation']
            == frames[k]['observation'] == action['native_actor_input'], 'Native PPO input changed')
        applied = flattened(measured['action_at_wrapper'])
        require(action['executed_action'] == applied and applied[6] == action['ppo_proposal'][6]
            and action['ppo_proposal'] == frames[k+1]['action'], 'Executed action/gripper binding differs')
        feature = []
        for lag in range(3):
            state = k-lag
            if state < 0:
                feature += [0.]*28
            else:
                feature += frames[state]['observation']+frames[state]['joint_positions']
                feature += actions[state-1]['executed_action'][:6] if state else [0.]*6
                feature += [1., float(state >= 1)]
        expected = list(map(f32, feature+action['ppo_proposal'][:6]))
        require(action['runtime_features_90'] == expected, 'Causal 90D feature history differs')
        residual = action['learned_residual_arm']
        require((residual is not None) is learned, 'Action-residual comparison differs')
        if learned:
            require(len(residual) == 6 and all(type(v) in (int, float) and math.isfinite(v) for v in residual),
                'Invalid learned action residual')
        estimate = action['runtime_grasp_estimate']
        require(estimate['estimator_kind'] == 'training_mean' and estimate['feature_dimension'] == 84
            and estimate['pose_features84'] == expected[:84] and estimate['pose_model_sha256'] is None
            and estimate['pose_model_used_for_control'] is False
            and estimate['ground_truth_used_for_estimation'] is False
            and estimate['current_ppo_proposal_used_for_estimation'] is False
            and estimate['training_mean_calibration_sha256'] == calibration_sha
            and estimate['training_mean_pose_sha256'] == TRAINING_MEAN_POSE_SHA
            and estimate['residual_mm_deg'] == [0.]*6
            and estimate['grasp_p_qwxyz'] == mean,
            'Constant TRAIN-mean estimator feature/source contract differs')
        for name in ('target_grasp_updated_p_qwxyz', 'screen_nominal_grasp_p_qwxyz'):
            require(len(action[name]) == 7 and all(abs(a-b) <= 1e-12 for a, b in zip(action[name], mean)),
                'TRAIN mean not applied identically to target and geometry screen')
        require(action['target_grasp_updated_p_qwxyz'] == action['screen_nominal_grasp_p_qwxyz'],
            'Target and screen use different TRAIN mean poses')
        wheel = compose(packet['tcp_world_p_qwxyz'], mean)
        state = action['estimated_state']['wheel_world_p_qwxyz']
        require(all(abs(a-b) < 1e-7 for a, b in zip(wheel[:3], state[:3]))
            and min(sum((a-b)**2 for a, b in zip(wheel[3:], state[3:])),
                sum((a+b)**2 for a, b in zip(wheel[3:], state[3:]))) < 1e-12,
            'Constant grasp did not update the decision state')
        require('native_success' not in action['decision'] and 'native_success' not in action['phase'],
            'Native success appeared in runtime stop/hold decisions')
        previous = list(applied[:6])
        actual = compose(inverse(frames[k]['tcp_pose_p_qwxyz']), frames[k]['wheel_pose_p_qwxyz'])
        position_errors.append(1000*math.sqrt(sum((a-b)**2 for a, b in zip(actual[:3], mean[:3]))))
        relative_q = multiply([actual[3], -actual[4], -actual[5], -actual[6]], mean[3:])
        rotation_errors.append(math.degrees(2*math.atan2(math.sqrt(sum(v*v for v in relative_q[1:])), abs(relative_q[0]))))
    raw = physics_rows(run)
    for k, frame in enumerate(frames[1:], 1):
        for j, name in enumerate(('wheel', 'hub', 'leg')):
            require(frame[name+'_pose_p_qwxyz'] == list(raw[k*10-1][j*7:j*7+7]),
                'Replay actor pose differs from raw physics')
    reset = rows(run/'measurements/evaluation/resets.jsonl')
    require(len(reset) == 1, 'Expected one measured reset')
    reset_poses = flattened(reset[0]['poses_p_qwxyz'])
    require(len(reset_poses) == 21, 'Invalid measured reset poses')
    for j, name in enumerate(('wheel', 'hub', 'leg')):
        require(all(abs(a-b) <= 2e-6 for a, b in zip(frames[0][name+'_pose_p_qwxyz'], reset_poses[j*7:j*7+7])),
            'Replay initial pose differs from measured reset')
    recomputed = independent_metrics(frames, raw, rows(run/'reference_geometry.jsonl'), config['runtime_fixture_world_p_qwxyz'])
    for key, value in recomputed.items():
        close(metric[key], value, key)
    pose_metric = metric['offline_pose_error']
    for key, values in (('position_error_mm', position_errors), ('orientation_error_deg', rotation_errors)):
        for name, value in error_stats(values).items():
            close(pose_metric[key][name], value, 'Offline pose '+key+'/'+name)
    require(pose_metric['evaluation_only'] is True and pose_metric['actual_wheel_pose_used_for_decision'] is False,
        'Pose-error labels crossed runtime input boundary')
    safe = False if not recomputed['native_success_at_end'] or recomputed['reference_overlap_above_tol_frames'] else (
        None if recomputed['unknown_geometry_frames'] else True)
    require(metric['native_success_without_sampled_overlap'] is safe, 'Unknown geometry was promoted to safe insertion')
    accepted = bool(recomputed['native_success_at_end'] and not recomputed['reference_overlap_above_tol_frames']
        and not recomputed['unknown_geometry_frames'] and not recomputed['late_stall_flag'])
    require(metric['task_acceptance_passed'] is accepted, 'Reported task acceptance differs')
    zero_contact = recomputed['peak_hub_net_force_N'] == recomputed['peak_leg_net_force_N'] == 0.
    require(metric['force_damage_limit_N'] is None and metric['zero_measured_contact_force'] is zero_contact
        and metric['insertion_with_retained_grip_and_zero_measured_contact'] is bool(accepted
            and recomputed['final_is_grasped'] and not recomputed['grasp_loss_controls'] and zero_contact),
        'Force threshold or combined evaluated operational target differs')
    return config, frames, recomputed


def verify(root, expected):
    root = Path(root).absolute()
    declarations = verify_snapshot(root, expected)
    root = root.resolve()
    summary = read(root/'training_mean_comparison.json')
    protocol = read(root/'protocol.json')
    mean, calibration_sha, calibration_report = verify_calibration(root)
    require(summary['status'] == read(root/'job_status.json')['status'] == 'complete'
        and summary['planned_rollouts'] == summary['completed_rollouts'] == 4,
        'Incomplete four-rollout TRAIN-mean comparison')
    require(summary['all_runtime_input_checks_passed'] is True and summary['source_unchanged'] is True
        and summary['all_frozen_source_hashes_unchanged'] is True, 'Runtime/source audit failed')
    require(summary['checkpoint_sha256'] == PPO_SHA and summary['learned_checkpoint_sha256'] == RESIDUAL_SHA
        and summary['pose_checkpoint_sha256'] is None
        and summary['training_mean_calibration_sha256'] == calibration_sha
        and summary['training_mean_pose_sha256'] == TRAINING_MEAN_POSE_SHA
        and summary['optimizer_updates'] == summary['reserved_test_rollouts_executed'] == 0
        and summary['native_success_used_for_control_or_stopping'] is False
        and summary['new_network_training'] is False
        and summary['runtime_filter_ready'] is False and summary['robust_range_claim'] is False
        and summary['final_test_claim'] is False and summary['force_damage_limit_N'] is None,
        'Model, training, testing or safety scope differs')
    require(protocol['source_v2_snapshot_sha256'] == V2_SHA
        and protocol['source_pose_snapshot_sha256'] == POSE_JOB_SHA
        and protocol['training_mean_calibration_sha256'] == calibration_sha
        and protocol['training_mean_pose_sha256'] == TRAINING_MEAN_POSE_SHA
        and set(protocol['methods']) == set(METHODS) and protocol['planned_new_rollouts'] == 4
        and protocol['geometry_scenario_count'] == 1
        and protocol['geometry_sweep_fractions'] == [0., .25, .5, .75, 1.]
        and protocol['overlap_tolerance_mm3'] == TOLERANCE_MM3,
        'Predeclared method/source/check protocol differs')
    require(protocol['optimizer_updates'] == protocol['reserved_test_rollouts_executed'] == 0
        and protocol['pose_checkpoint_sha256'] is None and protocol['new_network_training'] is False
        and protocol['actual_wheel_pose_used_for_control'] is False
        and protocol['native_success_used_for_control_or_stopping'] is False
        and protocol['native_success_criterion_changed'] is False
        and protocol['fixed_training_mean_p_qwxyz'] == mean, 'Predeclared runtime boundary differs')
    require(digest(root/'frozen_component/best_model.pt') == RESIDUAL_SHA, 'Frozen residual model file differs')
    require(not (root/'frozen_pose').exists(), 'An unused pose network was staged into the constant-mean job')
    require(set(summary['cases']) == set(CASES), 'Development cases differ')
    with (root/'paired_metrics.csv').open(newline='') as stream:
        table = list(csv.DictReader(stream))
    require(len(table) == 4 and {(r['case'], r['method']) for r in table} == {(c, m) for c in CASES for m in METHODS},
        'Paired metric table coverage differs')
    require({'native_success_at_end', 'reference_overlap_above_tol_frames', 'peak_reference_overlap_mm3',
        'peak_hub_net_force_N', 'hub_force_magnitude_integral_Ns', 'late_stall_flag',
        'final_is_grasped', 'grasp_loss_control_count', 'terminal_native_success_streak_controls'}.issubset(table[0]),
        'Primary outcome, geometry, force, stall or grasp CSV fields missing')
    for case in CASES:
        comparison = summary['cases'][case]
        require(read(root/'cases'/case/'comparison.json') == comparison
            and comparison['matched_reset_with_archived_v2'] is True
            and comparison['matched_reset_between_methods'] is True
            and read(root/'cases'/case/'reset_comparison.json')['passed'] is True,
            'Initial-state matching failed')
        configs, first_frames = [], []
        for method in METHODS:
            metric = comparison['methods'][method]
            config, frames, recomputed = verify_run(root/'cases'/case/'rollouts'/method, method, metric, mean, calibration_sha)
            configs.append(config); first_frames.append(frames[0])
            entry = next(r for r in table if (r['case'], r['method']) == (case, method))
            for key, value in recomputed.items():
                if key not in entry:
                    continue
                if value is None:
                    require(entry[key] in ('', 'None', 'null'), 'CSV null metric differs')
                elif isinstance(value, bool):
                    require(entry[key] == str(value), 'CSV boolean metric differs')
                elif isinstance(value, list):
                    require(ast.literal_eval(entry[key]) == value, 'CSV grasp-loss controls differ')
                else:
                    close(float(entry[key]), value, 'CSV '+key)
        for key in ('runtime_filter_config', 'checkpoint_sha256', 'effective_env_kwargs',
            'reset_override_options', 'runtime_fixture_world_p_qwxyz', 'runtime_screen_parameters',
            'training_mean_calibration_sha256', 'training_mean_pose_sha256', 'fixed_grasp_tcp_p_qwxyz'):
            require(all(config[key] == configs[0][key] for config in configs[1:]), 'Pair configuration differs: '+key)
        first_reset = read(root/'cases'/case/'rollouts'/METHODS[0]/'reset_snapshot.json')
        compare_reset_snapshots(first_reset, read(root/'cases'/case/'rollouts'/METHODS[1]/'reset_snapshot.json'))
        require(summary['reused_ppo_baseline'][case] == comparison['reused_ppo_baseline'],
            'Reused PPO-only summary differs from case reference')
        verify_reused_ppo(root, case, comparison['reused_ppo_baseline'], configs[0], first_reset)
        require(configs[0]['runtime_screen_parameters']['nominal_pose_source'] == 'training_mean',
            'Nominal geometry pose source is not the TRAIN mean')
        for key in ('observation', 'joint_positions', 'tcp_pose_p_qwxyz', 'wheel_pose_p_qwxyz', 'hub_pose_p_qwxyz', 'leg_pose_p_qwxyz'):
            for frame in first_frames[1:]:
                require(len(first_frames[0][key]) == len(frame[key]) and
                    all(abs(a-b) <= 2e-6 for a, b in zip(first_frames[0][key], frame[key])),
                    'Actual initial states differ: '+key)
    return dict(status='verified', verified_utc=datetime.now(timezone.utc).isoformat(), directory=str(root),
        files_verified=len(declarations), rollouts=4, controls_per_rollout=100,
        physics_samples_per_rollout=1000, geometry_states_per_rollout=1001,
        force_integral_sample_period_s=1./200,
        training_mean_calibration=calibration_report, reserved_test_rollouts_executed=0,
        reused_ppo_only_reference_cases=2, extra_ppo_only_rollouts=0,
        outcomes={c: {m: summary['cases'][c]['methods'][m]['native_success_at_end'] for m in METHODS} for c in CASES},
        video_recorded=False, scope='Numerical integrity and bounded development comparison; no video, robust-range or hardware force-safety claim')


def presentation_copy(root, output, report):
    root, output = Path(root).resolve(), Path(output).absolute()
    require(not output.exists() and not output.is_relative_to(root) and not root.is_relative_to(output), 'Use a fresh presentation folder')
    output.mkdir(parents=True)
    names = ['training_mean_comparison.json', 'paired_metrics.csv', 'protocol.json', 'training_mean_calibration.json']
    for case in CASES:
        names += [f'cases/{case}/comparison.json', f'cases/{case}/reset_comparison.json']
    copied = {}
    for name in names:
        destination = output/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/name, destination)
        require(digest(root/name) == digest(destination), 'Presentation copy differs')
        copied[name] = digest(destination)
    (output/'presentation_sources.json').write_text(json.dumps(dict(source_archive=str(root),
        copied_files_sha256=copied, numerical_verification=report,
        report_scope='Same fixed TRAIN mean and nominal-geometry development comparison; empirical uncertainty guard disabled explicitly'), indent=2)+'\n', encoding='ascii')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--expected-manifest-sha256', required=True)
    parser.add_argument('--presentation-dir', type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.expected_manifest_sha256)
    if args.presentation_dir:
        presentation_copy(args.root, args.presentation_dir, report)
        report['presentation_directory'] = str(args.presentation_dir)
    print('MAC_TRAINING_MEAN_BACKUP_OK '+json.dumps(report), flush=True)



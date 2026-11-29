"""Audited saved-array arithmetic extracted without controller or neural imports.

Functions are reused from the independently checked training-mean/terminal
backup verifiers. No physics, inference, tensor deserialization or CAD execution.
"""
from __future__ import annotations
import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
TOLERANCE_MM3 = .001
old = sys.modules[__name__]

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

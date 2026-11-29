"""Independent standard-library nominal command prediction for backup checks.

This repeats only the frozen rigid-grasp kinematics. It performs no collision
geometry, model inference, simulation, or safety certification.
"""
import math
import saved_measurement_checks as measured


def rotate(quaternion, vector):
    q = [v/math.sqrt(sum(x*x for x in quaternion)) for v in quaternion]
    return measured.multiply(measured.multiply(q, [0., *vector]), [q[0], -q[1], -q[2], -q[3]])[1:]


def conjugate(q):
    return [q[0], -q[1], -q[2], -q[3]]


def nominal_endpoint(tcp, action, mean_grasp, fixture, robot_root):
    measured.require(len(action) == 6 and all(math.isfinite(x) and abs(x) <= 1.000001 for x in action),
        'Invalid normalized command for nominal prediction')
    qr = robot_root[3:]
    qr = [v/math.sqrt(sum(x*x for x in qr)) for v in qr]
    qf = fixture[3:]
    qf = [v/math.sqrt(sum(x*x for x in qf)) for v in qf]
    root_from_seat = measured.multiply(conjugate(qr), qf)
    translation_root = [.1*max(-1., min(1., x)) for x in rotate(root_from_seat, [.25*x for x in action[:3]])]
    euler = rotate(root_from_seat, action[3:])
    cap = max(1., .5*math.sqrt(sum(x*x for x in euler)))
    euler = [-.05*x/cap for x in euler]
    x, y, z = euler
    qx = [math.cos(x/2), math.sin(x/2), 0., 0.]
    qy = [math.cos(y/2), 0., math.sin(y/2), 0.]
    qz = [math.cos(z/2), 0., 0., math.sin(z/2)]
    delta_root = measured.multiply(measured.multiply(qx, qy), qz)
    delta_world = measured.multiply(measured.multiply(qr, delta_root), conjugate(qr))
    current = measured.compose(tcp, mean_grasp)
    lever = rotate(delta_world, [a-b for a,b in zip(current[:3], tcp[:3])])
    translation_world = rotate(qr, translation_root)
    return [tcp[i]+translation_world[i]+lever[i] for i in range(3)] + measured.multiply(delta_world, current[3:])


def inward_mm(tcp, action, mean_grasp, fixture, robot_root):
    current = measured.compose(tcp, mean_grasp)
    endpoint = nominal_endpoint(tcp, action, mean_grasp, fixture, robot_root)
    before = measured.compose(measured.inverse(fixture), current)
    after = measured.compose(measured.inverse(fixture), endpoint)
    return 1000*(before[2]-after[2])

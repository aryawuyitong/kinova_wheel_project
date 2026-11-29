"""Bounded, explicit wheel-relative reset extension for offline teacher collection.

This changes reset construction only. The frozen policy, filter, environment
source, physics settings and 100-control horizon are not modified. Offsets are
expressed in the ORIGINAL seated-frame axes, before the requested wheel rotation.
The normal environment reset then places the arm on the perturbed wheel by IK.
"""

from copy import deepcopy
import hashlib
import math
from numbers import Real
from pathlib import Path
import re
from types import MethodType

import numpy as np


RESET_EXTENSION = "bounded_wheel_relative_initial_pose_v1"
MAX_LATERAL_OFFSET_MM = 6.0
MAX_AXIAL_OFFSET_MM = 4.0
MAX_ROTATION_DEG = 3.0
POSITION_ATOL_MM = 0.02
ORIENTATION_ATOL_DEG = 0.02
GRASP_POSITION_ATOL_MM = 0.1
GRASP_ORIENTATION_ATOL_DEG = 0.1


def _vector(value, length, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} finite numbers")
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Real)
           or not math.isfinite(float(x)) for x in value):
        raise ValueError(f"{name} must contain {length} finite numbers")
    return np.asarray(value, dtype=float)


def validate_condition(condition):
    """Copy and validate one explicit layout and relative wheel perturbation."""
    if not isinstance(condition, dict):
        raise ValueError("condition must be a dictionary")
    required = ("id", "split", "family", "mount_pose", "wheel_offset_seat_mm",
                "wheel_rotvec_seat_deg")
    if any(key not in condition for key in required):
        raise ValueError(f"condition requires {required}")
    result = {key: deepcopy(condition[key]) for key in required}
    for key in ("id", "family"):
        if not isinstance(result[key], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", result[key]):
            raise ValueError(f"condition {key} must be a nonempty safe identifier")
    if result["split"] not in ("train", "val", "validation", "test", "test_reserved", "development"):
        raise ValueError("condition split must be train, validation/val, test/test_reserved or development")
    mount = _vector(result["mount_pose"], 6, "mount_pose")
    # The intended collection is close to the nominal table fixture, not an
    # unrestricted scene editor. Values remain metres and radians here.
    if np.max(np.abs(mount[:3])) > 1.0 or np.max(np.abs(mount[3:])) > 2 * math.pi:
        raise ValueError("mount_pose exceeds the 1 m position / 2 pi rad absolute bounds")
    offset = _vector(result["wheel_offset_seat_mm"], 3, "wheel_offset_seat_mm")
    rotation = _vector(result["wheel_rotvec_seat_deg"], 3, "wheel_rotvec_seat_deg")
    if np.linalg.norm(offset[:2]) > MAX_LATERAL_OFFSET_MM + 1e-12:
        raise ValueError("initial wheel lateral offset exceeds 6 mm in seated xy")
    if abs(offset[2]) > MAX_AXIAL_OFFSET_MM + 1e-12:
        raise ValueError("initial wheel axial offset exceeds 4 mm in seated z")
    if np.linalg.norm(rotation) > MAX_ROTATION_DEG + 1e-12:
        raise ValueError("initial wheel rotation-vector magnitude exceeds 3 degrees")
    result.update(mount_pose=mount.tolist(), wheel_offset_seat_mm=offset.tolist(),
                  wheel_rotvec_seat_deg=rotation.tolist())
    return result


def _unit_quaternion(value):
    q = _vector(value, 4, "quaternion")
    norm = np.linalg.norm(q)
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("reset quaternion is not unit length")
    return q / norm


def _multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.asarray([aw*bw - ax*bx - ay*by - az*bz,
                       aw*bx + ax*bw + ay*bz - az*by,
                       aw*by - ax*bz + ay*bw + az*bx,
                       aw*bz + ax*by - ay*bx + az*bw])


def _matrix(q):
    w, x, y, z = _unit_quaternion(q)
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _rotation_quaternion(rotvec_deg):
    vector = np.radians(_vector(rotvec_deg, 3, "wheel_rotvec_seat_deg"))
    angle = np.linalg.norm(vector)
    if angle == 0:
        return np.asarray([1., 0., 0., 0.])
    return np.r_[math.cos(angle / 2), math.sin(angle / 2) * vector / angle]


def _angle_deg(a, b):
    # atan2 remains stable for the very small errors expected at reset.
    a, b = _unit_quaternion(a), _unit_quaternion(b)
    difference = _multiply(a * np.asarray([1., -1., -1., -1.]), b)
    return float(math.degrees(2 * math.atan2(np.linalg.norm(difference[1:]), abs(difference[0]))))


def expected_wheel_pose(seated_pose, backoff_m, condition):
    """Pure CPU reset equation, also usable for non-simulation math checks."""
    condition = validate_condition(condition)
    seated = _vector(seated_pose, 7, "seated_pose")
    if isinstance(backoff_m, bool) or not isinstance(backoff_m, Real) or not 0 < backoff_m < 1:
        raise ValueError("backoff must be finite and between 0 and 1 metre")
    offset = np.asarray(condition["wheel_offset_seat_mm"]) / 1000
    offset[2] += float(backoff_m)
    position = seated[:3] + _matrix(seated[3:]) @ offset
    quaternion = _multiply(_unit_quaternion(seated[3:]),
                           _rotation_quaternion(condition["wheel_rotvec_seat_deg"]))
    return np.r_[position, quaternion].tolist()


def session_factory(project, condition, expected_reset=None, on_reset=None):
    """Return the frozen-worker Session with a bounded instance-only reset hook.

    ``heldout_session.py`` must be importable from the reviewed collection
    package. ``on_reset`` receives (session, frame, enriched_snapshot) after the
    extension's requested-state and analytical-grasp checks have passed.
    """
    import heldout_session

    condition = validate_condition(condition)
    expected = deepcopy(expected_reset)
    if expected is not None and expected.get("training_condition") != condition:
        raise ValueError("expected reset is not bound to the exact training condition")
    source_path = Path(__file__).resolve()
    source = source_path.read_bytes()
    source_hash = hashlib.sha256(source).hexdigest()

    def validated_reset(session, frame, snapshot):
        seated = np.asarray(snapshot["seated_pose_p_qwxyz"], dtype=float)
        wheel = np.asarray(snapshot["actor_states"]["wheel_pose_p_qwxyz"], dtype=float)
        desired = np.asarray(expected_wheel_pose(seated, float(session.base._start_backoff), condition))
        position_error_mm = float(1000 * np.linalg.norm(wheel[:3] - desired[:3]))
        angle_error_deg = _angle_deg(wheel[3:], desired[3:])
        local_position = _matrix(seated[3:]).T @ (wheel[:3] - seated[:3])
        measured_offset_mm = 1000 * (local_position - np.asarray([0., 0., float(session.base._start_backoff)]))
        grasp = session.base.robot_spec.grasp_in_wheel
        tcp = _vector(snapshot["robot_state"]["tcp_pose_p_qwxyz"], 7, "tcp_pose")
        desired_tcp_p = wheel[:3] + _matrix(wheel[3:]) @ np.asarray(grasp.p, dtype=float)
        desired_tcp_q = _multiply(_unit_quaternion(wheel[3:]), _unit_quaternion(grasp.q))
        grasp_position_error_mm = float(1000 * np.linalg.norm(tcp[:3] - desired_tcp_p))
        grasp_orientation_error_deg = _angle_deg(tcp[3:], desired_tcp_q)
        zero_velocity = all(np.max(np.abs(_vector(snapshot["actor_states"][key], 3, key))) <= 1e-8
                            for key in heldout_session.WHEEL_VELOCITIES)
        qvel = np.asarray(snapshot["robot_state"]["qvel"], dtype=float)
        zero_robot_velocity = bool(qvel.ndim == 1 and qvel.size > 0 and np.isfinite(qvel).all()
                                   and np.max(np.abs(qvel)) <= 1e-8)
        checks = dict(position_error_mm=position_error_mm, orientation_error_deg=angle_error_deg,
                      measured_wheel_offset_seat_mm=measured_offset_mm.tolist(),
                      analytical_grasp_position_error_mm=grasp_position_error_mm,
                      analytical_grasp_orientation_error_deg=grasp_orientation_error_deg,
                      zero_wheel_velocity=zero_velocity, zero_robot_velocity=zero_robot_velocity,
                      checked_before_control=True, checked_before_physics=True,
                      grasp_contact_confirmation_claimed=False)
        passed = (position_error_mm <= POSITION_ATOL_MM and angle_error_deg <= ORIENTATION_ATOL_DEG
                  and grasp_position_error_mm <= GRASP_POSITION_ATOL_MM
                  and grasp_orientation_error_deg <= GRASP_ORIENTATION_ATOL_DEG
                  and zero_velocity and zero_robot_velocity
                  and snapshot["control_step"] == snapshot["physics_samples"] == 0)
        checks["passed"] = bool(passed)
        extra = dict(training_condition=deepcopy(condition), reset_extension=RESET_EXTENSION,
                     reset_extension_source_sha256=source_hash,
                     reset_extension_convention="Translation in original seated axes, then right-multiply original wheel quaternion by local axis-angle quaternion; analytic grasp/IK follows.",
                     relative_reset_validation=checks)
        snapshot.update(extra)
        session.metadata.update(extra)
        session.summary.update(extra)
        session.h.save(session.out / "reset_snapshot.json", snapshot)
        session.h.save(session.out / "relative_reset_validation.json", checks)
        (session.out / "sources" / source_path.name).write_bytes(source)
        session._save_metadata()
        if not passed:
            raise ValueError("Requested relative wheel reset or analytical grasp did not validate before control")
        if on_reset is not None:
            on_reset(session, frame, snapshot)

    BaseSession = heldout_session.session_factory(project, condition["mount_pose"], expected, validated_reset)

    class TrainingResetSession(BaseSession):
        def __init__(self, project_dir, reference, output, driver):
            super().__init__(project_dir, reference, output, driver)
            if int(self.base.num_envs) != 1:
                raise ValueError("The bounded teacher reset supports one environment only")
            original_layout = self.base._layout_from_mount_pose
            delta_position = np.asarray(condition["wheel_offset_seat_mm"]) / 1000
            delta_quaternion = _rotation_quaternion(condition["wheel_rotvec_seat_deg"])

            def perturbed_layout(base, mount_pose, env_idx):
                from mani_skill.utils.geometry import rotation_conversions as rc
                from mani_skill.utils.structs import Pose

                leg, hub, original_wheel = original_layout(mount_pose, env_idx)
                tensor = session_torch.as_tensor(delta_position, dtype=original_wheel.p.dtype,
                                                 device=original_wheel.p.device)
                rotation = rc.quaternion_to_matrix(original_wheel.q)
                position = original_wheel.p + (rotation @ tensor.reshape(3, 1)).squeeze(-1)
                quaternion_delta = session_torch.as_tensor(delta_quaternion, dtype=original_wheel.q.dtype,
                                                           device=original_wheel.q.device)
                quaternion_delta = quaternion_delta.reshape(1, 4).expand_as(original_wheel.q)
                quaternion = rc.quaternion_multiply(original_wheel.q, quaternion_delta)
                return leg, hub, Pose.create_from_pq(p=position, q=quaternion)

            session_torch = self.torch
            self.base._layout_from_mount_pose = MethodType(perturbed_layout, self.base)

    return TrainingResetSession

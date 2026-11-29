"""Dependency-free geometric measurements; none of these label mesh contact."""
from __future__ import annotations

import math


def _unit_quaternion(values):
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected a finite wxyz quaternion")
    length = math.sqrt(sum(v * v for v in values))
    if length < 1e-12:
        raise ValueError("Zero quaternion")
    return [v / length for v in values]


def axis_z(pose):
    """Return local +Z in world coordinates for an xyz+wxyz pose."""
    if len(pose) != 7 or not all(math.isfinite(v) for v in pose):
        raise ValueError("Expected a finite seven-value pose")
    w, x, y, z = _unit_quaternion(pose[3:])
    return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]


def measurements(wheel, seated, perceived, initial_wheel, qpos, qlimits):
    axis_z(perceived)
    axis_z(initial_wheel)
    axis = axis_z(seated)
    wheel_axis = axis_z(wheel)
    delta = [a - b for a, b in zip(wheel[:3], seated[:3])]
    axial = sum(a * b for a, b in zip(delta, axis))
    lateral = math.sqrt(sum((d - axial * a) ** 2 for d, a in zip(delta, axis)))
    cosine = max(-1.0, min(1.0, sum(a * b for a, b in zip(axis, wheel_axis))))
    margins = []
    if len(qpos) != len(qlimits):
        raise ValueError("Joint positions and limits have different sizes")
    if not all(math.isfinite(q) for q in qpos):
        raise ValueError("Joint positions must be finite")
    for q, limits in zip(qpos, qlimits):
        if len(limits) != 2:
            raise ValueError("Each joint needs lower and upper limits")
        low, high = limits
        if math.isnan(low) or math.isnan(high) or low > high:
            raise ValueError("Invalid joint limit interval")
        if math.isfinite(low):
            margins.append(q - low)
        if math.isfinite(high):
            margins.append(high - q)
    minimum_margin = min(margins) if margins else None
    return {
        "signed_center_axial_mm": axial * 1000,
        "center_lateral_mm": lateral * 1000,
        "axis_tilt_deg": math.degrees(math.acos(cosine)),
        "wheel_drift_from_reset_mm": math.dist(wheel[:3], initial_wheel[:3]) * 1000,
        "perception_translation_bias_mm": math.dist(perceived[:3], seated[:3]) * 1000,
        "joint_limit_margin_rad": minimum_margin,
        "joint_limits_satisfied": minimum_margin is None or minimum_margin >= -1e-5,
        "center_at_or_beyond_seated_plane": axial <= 0,
    }

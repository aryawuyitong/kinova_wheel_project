"""Named reset distributions for reproducible fixed-wheel diagnostics.

This module deliberately uses only the standard library. Importing its contents
does not load ManiSkill, initialize CUDA, or draw random samples.
"""

from __future__ import annotations

from math import radians


PROFILE_NAMES = ("legacy", "nominal", "small")

# Values are instance overrides, never replacements for the environment's class
# defaults. In particular, legacy must preserve old checkpoints and scripts that
# intentionally change the class attributes in their own process.
_PROFILE_OVERRIDES = {
    "legacy": {},
    "nominal": {
        "_mount_xy_range": 0.0,
        "_mount_yaw_range": 0.0,
        "_percept_xy_bias": 0.0,
        "_percept_yaw_bias": 0.0,
        "_percept_clock_bias": 0.0,
    },
    "small": {
        "_mount_xy_range": 0.005,
        "_mount_yaw_range": radians(2.0),
        "_percept_xy_bias": 0.0,
        "_percept_yaw_bias": 0.0,
        "_percept_clock_bias": 0.0,
    },
}


def resolve_profile(name: str) -> dict[str, float]:
    """Return independent instance overrides for a named reset distribution.

    ``nominal`` removes fixture randomization and observation bias. ``small``
    samples the existing world-XY/yaw randomization with bounds of 5 mm per
    coordinate and 2 degrees, without observation bias. Neither profile changes
    the robot's nominal start, IK, physics, action interpretation, or observation
    layout. The reset code retains its existing random draws in every profile.
    """
    if not isinstance(name, str):
        raise TypeError("experiment_profile must be a string")
    if name not in _PROFILE_OVERRIDES:
        allowed = ", ".join(PROFILE_NAMES)
        raise ValueError(f"Unknown experiment profile {name!r}; choose {allowed}")
    return dict(_PROFILE_OVERRIDES[name])

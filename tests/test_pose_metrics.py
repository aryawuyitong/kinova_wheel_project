"""Validate diagnostic geometry without loading the simulator or CUDA."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import unittest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts" / "diagnostics" / "pose_metrics.py"
)
SPEC = importlib.util.spec_from_file_location("pose_metrics_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)

IDENTITY = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def measure(wheel=None, seated=None, perceived=None, initial=None, qpos=None, limits=None):
    return METRICS.measurements(
        IDENTITY if wheel is None else wheel,
        IDENTITY if seated is None else seated,
        IDENTITY if perceived is None else perceived,
        IDENTITY if initial is None else initial,
        [0.0] if qpos is None else qpos,
        [[-1.0, 1.0]] if limits is None else limits,
    )


class PoseMetricsTests(unittest.TestCase):
    def test_signed_axial_distance_and_seated_plane_flag(self):
        for z, expected, at_or_beyond in ((0.07, 70.0, False), (-0.004, -4.0, True), (0.0, 0.0, True)):
            with self.subTest(z=z):
                result = measure(wheel=[0, 0, z, 1, 0, 0, 0])
                self.assertAlmostEqual(result["signed_center_axial_mm"], expected)
                self.assertEqual(result["center_at_or_beyond_seated_plane"], at_or_beyond)
                # The plane flag is a geometric diagnostic, not a contact label.
                self.assertNotIn("collision", result)

    def test_rotated_peg_axis_is_used_instead_of_world_z(self):
        half = math.sqrt(0.5)
        seated = [1, 2, 3, half, 0, half, 0]
        wheel = [1.07, 2.003, 3.004, half, 0, half, 0]
        result = measure(wheel=wheel, seated=seated, perceived=seated, initial=wheel)
        self.assertAlmostEqual(result["signed_center_axial_mm"], 70.0)
        self.assertAlmostEqual(result["center_lateral_mm"], 5.0)
        self.assertAlmostEqual(result["axis_tilt_deg"], 0.0)
        self.assertAlmostEqual(result["wheel_drift_from_reset_mm"], 0.0)

    def test_bias_drift_and_lateral_distances_are_in_millimeters(self):
        result = measure(
            wheel=[0.003, 0.004, 0.0, 1, 0, 0, 0],
            perceived=[0.001, 0.002, 0.002, 1, 0, 0, 0],
        )
        self.assertAlmostEqual(result["center_lateral_mm"], 5.0)
        self.assertAlmostEqual(result["wheel_drift_from_reset_mm"], 5.0)
        self.assertAlmostEqual(result["perception_translation_bias_mm"], 3.0)

    def test_axis_tilt_and_quaternion_sign_equivalence(self):
        for degrees in (0, 10, 90, 180):
            radians = math.radians(degrees)
            quaternion = [math.cos(radians / 2), math.sin(radians / 2), 0, 0]
            for scale in (1, -3):
                with self.subTest(degrees=degrees, scale=scale):
                    wheel = [0, 0, 0] + [scale * value for value in quaternion]
                    self.assertAlmostEqual(measure(wheel=wheel)["axis_tilt_deg"], degrees, places=6)

    def test_joint_limit_margins_and_small_numerical_tolerance(self):
        result = measure(qpos=[0.3, -0.1], limits=[[-1, 1], [-0.2, 0.2]])
        self.assertAlmostEqual(result["joint_limit_margin_rad"], 0.1)
        self.assertTrue(result["joint_limits_satisfied"])
        outside = measure(qpos=[1.25], limits=[[-1, 1]])
        self.assertAlmostEqual(outside["joint_limit_margin_rad"], -0.25)
        self.assertFalse(outside["joint_limits_satisfied"])
        self.assertTrue(measure(qpos=[1 + 0.5e-5])["joint_limits_satisfied"])
        self.assertFalse(measure(qpos=[1 + 2e-5])["joint_limits_satisfied"])

    def test_continuous_joints_allow_infinite_bounds(self):
        result = measure(qpos=[100.0], limits=[[-math.inf, math.inf]])
        self.assertIsNone(result["joint_limit_margin_rad"])
        self.assertTrue(result["joint_limits_satisfied"])

    def test_wheel_and_seated_pose_validation(self):
        invalid = [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [math.nan, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, math.inf, 0, 0, 0],
        ]
        for pose in invalid:
            for field in ("wheel", "seated"):
                with self.subTest(field=field, pose=pose), self.assertRaises(ValueError):
                    measure(**{field: pose})

    def test_perceived_and_initial_pose_validation(self):
        invalid = [
            [0, 0],
            [math.nan, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
        for pose in invalid:
            for field in ("perceived", "initial"):
                with self.subTest(field=field, pose=pose), self.assertRaises(ValueError):
                    measure(**{field: pose})

    def test_joint_shape_and_finite_position_validation(self):
        for qpos, limits in (([0], []), ([0], [[-1]]), ([math.nan], [[-1, 1]])):
            with self.subTest(qpos=qpos, limits=limits), self.assertRaises(ValueError):
                measure(qpos=qpos, limits=limits)

    def test_nan_or_reversed_joint_limits_are_invalid(self):
        for bounds in ([math.nan, 1], [-1, math.nan], [1, -1]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                measure(limits=[bounds])


if __name__ == "__main__":
    unittest.main()

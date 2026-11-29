"""Exercise the real session recording protocol with dependency-free CPU fakes."""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


DIAGNOSTICS = Path(__file__).resolve().parents[1] / "scripts/diagnostics"
sys.path.insert(0, str(DIAGNOSTICS))
SPEC = importlib.util.spec_from_file_location("protocol_sim_worker", DIAGNOSTICS / "sim_worker.py")
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)
SPEC = importlib.util.spec_from_file_location("protocol_compare_runs", DIAGNOSTICS / "compare_runs.py")
COMPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE)


def flatten(value):
    if isinstance(value, list):
        return [item for child in value for item in flatten(child)]
    return [value]


class Tensor:
    """Only the read operations used by Session.frame; no numerical backend."""
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def reshape(self, *shape):
        if shape != (-1,):
            raise AssertionError(f"Unexpected reshape: {shape}")
        return Tensor(flatten(self.value))

    def tolist(self):
        return copy.deepcopy(self.value)

    def item(self):
        values = flatten(self.value)
        if len(values) != 1:
            raise AssertionError("Expected a scalar")
        return values[0]

    def __getitem__(self, key):
        if key == (Ellipsis, 2):
            return Tensor([[point[2] for point in batch] for batch in self.value])
        return Tensor(self.value[key])

    def abs(self):
        return Tensor([[abs(value) for value in row] for row in self.value])

    def max(self, dim):
        if dim != 1:
            raise AssertionError("Unexpected reduction dimension")
        return SimpleNamespace(values=Tensor([max(row) for row in self.value]))


def pose(values):
    return SimpleNamespace(raw_pose=Tensor([values]))


class SessionProtocolTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)
        session = WORKER.Session.__new__(WORKER.Session)
        session.output = directory
        session.closed = False
        session.status = "ready"
        session.current = None
        session.summaries = []
        session.metadata = {"event": "metadata", "environment": "test-fixed-wheel"}
        session.args = SimpleNamespace(controller="policy", record_video=False,
                                       contact_epsilon_N=0.01, stop_at_force_N=None, max_steps=2)
        session.jsonl = (directory / "rollout.jsonl").open("w")
        session.csv_file = (directory / "metrics.csv").open("w", newline="")
        session.csv = csv.DictWriter(session.csv_file, extrasaction="ignore", fieldnames=[
            "step", "contact_force_N", "signed_center_axial_mm", "center_lateral_mm",
            "axis_tilt_deg", "joint_limits_satisfied",
        ])
        session.csv.writeheader()
        session.vec = Mock()
        session.vec.reset.return_value = ({"reset_observation": True}, {})
        session.np = SimpleNamespace(random=SimpleNamespace(seed=Mock()))
        session.torch = SimpleNamespace(manual_seed=Mock(), cuda=SimpleNamespace(manual_seed_all=Mock()))
        session.wheel = SimpleNamespace(pose=pose([0.003, 0.004, 0.07, 1, 0, 0, 0]))
        robot = SimpleNamespace(get_qpos=lambda: Tensor([[0.0] * 7]),
                                pose=pose([0, 0, 0, 1, 0, 0, 0]))
        session.base = SimpleNamespace(
            control_freq=20, agent=SimpleNamespace(robot=robot),
            scene=Mock(), mount=SimpleNamespace(pose=pose([0, 0, 0, 1, 0, 0, 0])),
            seated_pose=pose([0, 0, 0, 1, 0, 0, 0]),
            percept_pose=pose([0.001, 0, 0, 1, 0, 0, 0]),
            evaluate=lambda: {"success": Tensor([False]), "worst_align_dist": Tensor([0.005]),
                               "worst_hole_dist": Tensor([0.03])},
            hole_errors=lambda: Tensor([[[0.003, 0.004, 0.01], [0.003, 0.004, -0.02]]]),
        )
        session.joint_limits = [[-2.0, 2.0]] * 7
        session.initial_wheel = None
        self.session = session
        self.addCleanup(session.close, "closed")

    def test_reset_does_not_measure_contact_or_count_a_false_zero(self):
        frame = self.session.reset(seed=2, episode=0)
        self.assertIsNone(frame["contact_force_N"])
        self.assertIsNone(frame["action"])
        self.assertEqual(frame["step"], 0)
        self.assertEqual(self.session.current["contact_steps"], 0)
        self.assertIsNone(self.session.current["first_contact_step"])
        self.session.base.scene.get_pairwise_contact_forces.assert_not_called()
        self.assertEqual(frame["signed_center_axial_mm"], 70.0)
        self.assertAlmostEqual(frame["center_lateral_mm"], 5.0)
        self.assertAlmostEqual(frame["perception_translation_bias_mm"], 1.0)
        self.assertEqual(frame["axis_tilt_deg"], 0.0)
        self.assertEqual(frame["wheel_drift_from_reset_mm"], 0.0)
        self.assertTrue(frame["joint_limits_satisfied"])
        self.assertEqual(frame["axial_mm"], 20.0)

    def test_contact_then_horizon_updates_and_saves_one_episode_summary(self):
        self.session.reset(seed=2, episode=0)
        self.session.current["step"] = 1
        first = self.session.frame(12.0, [0.1] * 6, False, raw_action=[0.1] * 6)
        self.assertFalse(first["done"])
        self.assertEqual(self.session.current["first_contact_step"], 1)
        self.assertEqual(self.session.current["contact_steps"], 1)
        self.session.current["step"] = 2
        final = self.session.frame(4.0, [0.0] * 6, False, raw_action=[0.0] * 6)
        self.assertTrue(final["done"])
        self.assertEqual(final["stop_reason"], "max_steps")
        self.assertEqual(len(self.session.summaries), 1)
        summary = self.session.summaries[0]
        self.assertEqual(summary["peak_contact_force_N"], 12.0)
        self.assertEqual(summary["first_contact_step"], 1)
        self.assertEqual(summary["contact_steps"], 2)
        self.assertEqual(summary["final_align_mm"], 5.0)
        self.assertFalse(summary["success_ever"])
        stored = json.loads((self.session.output / "summary.json").read_text())
        self.assertEqual(stored["episodes"], [summary])

    def test_nonfinite_force_fails_before_recording_or_updating_contact_counts(self):
        self.session.reset(seed=2, episode=0)
        for force in [math.nan, math.inf, -math.inf]:
            with self.subTest(force=force), self.assertRaises((ValueError, RuntimeError)):
                self.session.frame(force, [0.0] * 6, False)
        self.assertEqual(self.session.current["contact_steps"], 0)
        self.assertIsNone(self.session.current["first_contact_step"])
        self.assertEqual(self.session.current["peak_contact_force_N"], 0.0)

    def test_close_finalizes_resources_and_preserves_status_when_called_twice(self):
        self.session.reset(seed=2, episode=0)
        self.session.current["step"] = 2
        self.session.frame(0.0, [0.0] * 6, False)
        self.session.close("complete")
        self.session.close("interrupted")
        self.session.vec.close.assert_called_once_with()
        self.assertTrue(self.session.jsonl.closed)
        self.assertTrue(self.session.csv_file.closed)
        summary = json.loads((self.session.output / "summary.json").read_text())
        self.assertEqual(summary["status"], "complete")
        records = [json.loads(line) for line in (self.session.output / "rollout.jsonl").read_text().splitlines()]
        self.assertEqual(records[-1], {"event": "session_closed", "status": "complete"})
        with (self.session.output / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["contact_force_N"], "")
        self.assertEqual(rows[-1]["contact_force_N"], "0.0")

    def test_close_still_writes_summary_and_closes_files_if_backend_close_fails(self):
        self.session.vec.close.side_effect = RuntimeError("backend close failed")
        with self.assertRaisesRegex(RuntimeError, "backend close failed"):
            self.session.close("error")
        self.assertTrue(self.session.jsonl.closed)
        self.assertTrue(self.session.csv_file.closed)
        self.assertEqual(json.loads((self.session.output / "summary.json").read_text())["status"], "error")


class CompareRunsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        fixture = Path(__file__).with_name("fixtures") / "existing_rollout_prefix.jsonl"
        self.records = [json.loads(line) for line in fixture.read_text().splitlines()]
        self.write_run("reference", self.records)

    def write_run(self, name, records):
        directory = self.directory / name
        directory.mkdir()
        (directory / "rollout.jsonl").write_text("\n".join(json.dumps(record) for record in records))
        return directory

    def compare(self, records):
        return COMPARE.compare(self.directory / "reference", self.write_run("candidate", records),
                               seed=0, max_step=2, position_tolerance_mm=0.1, action_tolerance=1e-5)

    def test_identical_recorded_prefix_matches(self):
        result = self.compare(copy.deepcopy(self.records))
        self.assertTrue(result["prefix_matches_within_tolerance"])
        self.assertEqual(result["steps_compared"], 3)

    def test_equivalent_quaternion_signs_do_not_change_rotation(self):
        candidate = copy.deepcopy(self.records)
        for frame in candidate[1:]:
            frame["wheel_pose_p_qwxyz"][3:] = [-value for value in frame["wheel_pose_p_qwxyz"][3:]]
        result = self.compare(candidate)
        self.assertTrue(result["prefix_matches_within_tolerance"])
        self.assertAlmostEqual(result["wheel_rotation_difference_deg"], 0.0, places=5)

    def test_one_millimeter_pose_change_fails_prefix_check(self):
        candidate = copy.deepcopy(self.records)
        candidate[-1]["wheel_pose_p_qwxyz"][0] += 0.001
        result = self.compare(candidate)
        self.assertFalse(result["prefix_matches_within_tolerance"])
        self.assertAlmostEqual(result["wheel_position_difference_mm"], 1.0)

    def test_altered_executed_action_fails_prefix_check(self):
        candidate = copy.deepcopy(self.records)
        candidate[-1]["action"][0] += 0.002
        result = self.compare(candidate)
        self.assertFalse(result["prefix_matches_within_tolerance"])
        self.assertAlmostEqual(result["action_difference"], 0.002)

    def test_changed_checkpoint_is_rejected_before_geometric_comparison(self):
        candidate = copy.deepcopy(self.records)
        candidate[0]["checkpoint_sha256"] = "other-checkpoint"
        with self.assertRaisesRegex(ValueError, "Different checkpoint_sha256"):
            self.compare(candidate)

    def test_nonfinite_pose_is_rejected_instead_of_matching(self):
        candidate = copy.deepcopy(self.records)
        candidate[-1]["wheel_pose_p_qwxyz"][0] = math.nan
        with self.assertRaisesRegex(ValueError, "Invalid pose"):
            self.compare(candidate)

    def test_nonfinite_action_is_rejected_instead_of_matching(self):
        candidate = copy.deepcopy(self.records)
        candidate[-1]["action"][0] = math.nan
        with self.assertRaisesRegex(ValueError, "invalid actions"):
            self.compare(candidate)

    def test_nonfinite_tolerance_is_rejected(self):
        candidate = self.write_run("candidate", self.records)
        for position_tolerance, action_tolerance in [(math.nan, 1e-5), (0.1, math.nan),
                                                      (math.inf, 1e-5), (0.1, math.inf)]:
            with self.subTest(position=position_tolerance, action=action_tolerance):
                with self.assertRaisesRegex(ValueError, "positive finite tolerances"):
                    COMPARE.compare(self.directory / "reference", candidate, 0, 2,
                                    position_tolerance, action_tolerance)

    def test_mount_orientation_change_fails_even_when_mount_position_matches(self):
        candidate = copy.deepcopy(self.records)
        candidate[-1]["mount_pose_p_qwxyz"][3:] = [1.0, 0.0, 0.0, 0.0]
        result = self.compare(candidate)
        self.assertFalse(result["prefix_matches_within_tolerance"])
        self.assertEqual(result["mount_position_difference_mm"], 0.0)
        self.assertGreater(result["mount_rotation_difference_deg"], 0.05)

    def test_perceived_target_change_fails_with_identical_robot_and_mount(self):
        candidate = copy.deepcopy(self.records)
        candidate[-1]["percept_pose_p_qwxyz"][0] += 0.001
        result = self.compare(candidate)
        self.assertFalse(result["prefix_matches_within_tolerance"])
        self.assertEqual(result["wheel_position_difference_mm"], 0.0)
        self.assertEqual(result["mount_position_difference_mm"], 0.0)
        self.assertAlmostEqual(result["perceived_target_position_difference_mm"], 1.0)


if __name__ == "__main__":
    unittest.main()

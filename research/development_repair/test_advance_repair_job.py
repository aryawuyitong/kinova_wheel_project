"""Synthetic prefix checks for a single advance-stage development change."""
import copy
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

import run_advance_repair_job as job


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.frames = {k: {"observation": [float(k)]*7, "joint_positions": [float(k)]*13,
            **{name: [float(k)]*7 for name in ("robot_pose_p_qwxyz", "tcp_pose_p_qwxyz",
                "wheel_pose_p_qwxyz", "hub_pose_p_qwxyz", "leg_pose_p_qwxyz")},
            "worst_depth_mm": float(k), "worst_align_dist_mm": float(k),
            "native_success": False, "is_grasped": True} for k in range(111)}
        self.actions = [dict(control=k, decision="learned_candidate", phase="align" if k<44 else "advance",
            ppo_proposal=[.1]*7, executed_action=[.2]*7, runtime_features_90=[.3]*90,
            learned_residual_arm=[.4]*6) for k in range(1,111)]
        self.raw = np.zeros((1100,27))

    def check(self, actions=None, raw=None):
        newer_actions = actions or copy.deepcopy(self.actions)
        newer_raw = self.raw.copy() if raw is None else raw
        with patch.object(job, "load_frames", side_effect=[self.frames, copy.deepcopy(self.frames)]), \
             patch.object(job, "jsonl", side_effect=[self.actions, newer_actions]), \
             patch.object(job, "load_raw", side_effect=[({},self.raw),({},newer_raw)]):
            return job.prefix_check(Path("original"),Path("repair"))

    def test_change_at44_keeps43_control_prefix(self):
        actions=copy.deepcopy(self.actions)
        actions[43]["decision"]="classical_advance_priority"
        actions[43]["executed_action"][0]=.9
        result=self.check(actions)
        self.assertTrue(result["matched"])
        self.assertEqual(result["checked_physics_samples"],430)
        self.assertEqual(result["first_action_difference"],44)

    def test_earlier_action_change_is_invalid(self):
        actions=copy.deepcopy(self.actions)
        actions[10]["executed_action"][0]=.9
        result=self.check(actions)
        self.assertFalse(result["matched"])
        self.assertEqual(result["first_action_difference"],11)

    def test_diagnostic_choice_change_is_separate_from_action_change(self):
        actions=copy.deepcopy(self.actions)
        actions[43]["decision"]="classical_advance_priority"
        result=self.check(actions)
        self.assertEqual(result["first_decision_difference"],44)
        self.assertIsNone(result["first_action_difference"])

    def test_physics_prefix_force_change_is_detected(self):
        raw=self.raw.copy();raw[429,21]=.1
        self.assertFalse(self.check(raw=raw)["matched"])
        raw=self.raw.copy();raw[430,21]=.1
        self.assertTrue(self.check(raw=raw)["matched"])


if __name__=="__main__":
    unittest.main()

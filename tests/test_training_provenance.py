"""CPU-only provenance tests; no simulator or torch imports are required."""

import contextlib
import copy
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from training_provenance import (
    SCHEMA_VERSION,
    build_observation_schema,
    build_semantics,
    checkpoint_metadata_path,
    completed_episode_success_metric,
    inspect_checkpoint_provenance,
    reserve_run_directory,
    sha256_file,
    write_checkpoint_metadata,
    write_json,
)


class FakeBatch:
    def __init__(self, *shape):
        self.shape = shape


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "weights.pt"
        self.checkpoint.write_bytes(b"raw state dict fixture")
        self.semantics = {
            "env_id": "KinovaWheelMountFixed-v1",
            "robot_uid": "kinova_wheel_gen3_fixed",
            "control_mode": "pd_ee_delta_pose",
            "obs_mode": "state",
            "model_dimensions": {"actor_obs_dim": 277, "critic_obs_dim": 286, "action_dim": 6, "critic_extra_dim": 9},
            "observation_schema": [{"path": "extra.true_dists", "shape": [2], "start": 284, "stop": 286, "audience": "critic_only"}],
            "action_semantics": {"environment_action_scale": 0.1, "frame": "root"},
            "physics": {"sim_freq": 100, "control_freq": 20},
            "experiment_profile": "legacy",
            "experiment_config": {"mount_translation_range_m": 0.1},
        }

    def tearDown(self):
        self.temporary.cleanup()

    def add_sidecar(self):
        write_json(checkpoint_metadata_path(self.checkpoint), {
            "schema_version": SCHEMA_VERSION,
            "checkpoint_sha256": sha256_file(self.checkpoint),
            "semantics": self.semantics,
            "progress": {"global_step": 128, "completed_ppo_iterations": 1},
        })

    def test_old_checkpoint_has_unknown_training_provenance(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            result = inspect_checkpoint_provenance(self.checkpoint, self.semantics)
        self.assertEqual(result["status"], "unknown_training_provenance")
        self.assertNotIn("training_experiment_profile", result)
        self.assertIn("successful state-dict loading does not verify", stderr.getvalue())

    def test_sidecar_hash_detects_replaced_weights(self):
        self.add_sidecar()
        self.checkpoint.write_bytes(b"different weights")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            inspect_checkpoint_provenance(self.checkpoint, self.semantics)

    def test_equal_dimensions_do_not_allow_different_action_semantics(self):
        self.add_sidecar()
        changed = copy.deepcopy(self.semantics)
        changed["action_semantics"]["frame"] = "body"
        with self.assertRaisesRegex(ValueError, "action_semantics"):
            inspect_checkpoint_provenance(self.checkpoint, changed, allow_distribution_shift=True)

    def test_observation_order_is_semantic(self):
        self.add_sidecar()
        changed = copy.deepcopy(self.semantics)
        changed["observation_schema"][0]["path"] = "extra.other_distances"
        with self.assertRaisesRegex(ValueError, "observation_schema"):
            inspect_checkpoint_provenance(self.checkpoint, changed)

    def test_distribution_shift_requires_explicit_diagnostic_permission(self):
        self.add_sidecar()
        changed = copy.deepcopy(self.semantics)
        changed["experiment_profile"] = "nominal"
        changed["experiment_config"]["mount_translation_range_m"] = 0.0
        with self.assertRaisesRegex(ValueError, "training distribution"):
            inspect_checkpoint_provenance(self.checkpoint, changed)
        with contextlib.redirect_stderr(io.StringIO()):
            result = inspect_checkpoint_provenance(self.checkpoint, changed, allow_distribution_shift=True)
        self.assertEqual(result["status"], "recorded_distribution_shift")
        self.assertEqual(result["training_experiment_profile"], "legacy")
        self.assertEqual(result["current_experiment_profile"], "nominal")

    def test_display_only_changes_are_not_distribution_shifts(self):
        self.add_sidecar()
        changed = copy.deepcopy(self.semantics)
        changed["experiment_config"]["diagnostic_cameras"] = True
        result = inspect_checkpoint_provenance(self.checkpoint, changed)
        self.assertEqual(result["status"], "sidecar_semantics_match")

    def test_run_reservation_refuses_overwrite_and_parent_escape(self):
        destination = reserve_run_directory("trial", self.root / "runs")
        (destination / "evidence.txt").write_text("preserve this")
        with self.assertRaises(FileExistsError):
            reserve_run_directory("trial", self.root / "runs")
        with self.assertRaises(ValueError):
            reserve_run_directory("../escape", self.root / "runs")
        self.assertEqual((destination / "evidence.txt").read_text(), "preserve this")

    def test_flattened_schema_preserves_order_and_critic_tail(self):
        raw = {
            "agent": {"qpos": FakeBatch(3, 7), "qvel": FakeBatch(3, 7)},
            "extra": {"history": FakeBatch(3, 16, 6), "truth": FakeBatch(3, 9)},
        }
        schema = build_observation_schema(raw, 9)
        self.assertEqual([field["path"] for field in schema], ["agent.qpos", "agent.qvel", "extra.history", "extra.truth"])
        self.assertEqual(schema[-1], {"path": "extra.truth", "shape": [9], "start": 110, "stop": 119, "audience": "critic_only"})
        self.assertTrue(all(field["audience"] == "actor_and_critic" for field in schema[:-1]))

    def test_checkpoint_metadata_keeps_preupdate_evaluation_step(self):
        run_config = {"semantics": self.semantics, "source": {"file_sha256": {"train_ppo.py": "knownhash"}}}
        config_path = self.root / "run_config.json"
        write_json(config_path, run_config)
        write_checkpoint_metadata(
            self.checkpoint, config_path, run_config,
            global_step=0, completed_updates=0,
            reason="best_completed_episode_evaluation",
            evaluation={"completed_episodes": 2, "metrics": {"success_once": 0.0}},
        )
        payload = json.loads(checkpoint_metadata_path(self.checkpoint).read_text())
        self.assertEqual(payload["progress"]["global_step"], 0)
        self.assertEqual(payload["progress"]["completed_ppo_iterations"], 0)
        self.assertEqual(payload["run_config_sha256"], sha256_file(config_path))
        self.assertEqual(payload["source"], run_config["source"])
        self.assertEqual(payload["checkpoint_sha256"], sha256_file(self.checkpoint))

    def test_build_semantics_uses_actual_fields_and_portable_controller_path(self):
        @dataclass
        class ControllerConfig:
            urdf_path: str = "/home/example/robot.urdf"
            frame: str = "root_translation:root_aligned_body_rotation"

        class FakeEnvironment:
            critic_extra_dim = 9
            sim_freq = 100
            control_freq = 20
            obs_mode = "state"
            _action_scale = 0.1
            agent = SimpleNamespace(uid="robot", controller=SimpleNamespace(configs={"arm": ControllerConfig()}))
            sim_config = SimpleNamespace(scene_config={"contact_offset": 0.02}, default_materials_config={"static_friction": 1.0})
            experiment_config = {"profile": "nominal", "diagnostic_cameras": True}

            def get_obs(self, unflattened=False):
                assert unflattened
                return {"agent": {"qpos": FakeBatch(4, 7)}, "extra": {"truth": FakeBatch(4, 9)}}

        result = build_semantics(FakeEnvironment(), (16,), (6,), experiment_profile="nominal")
        self.assertEqual(result["model_dimensions"]["actor_obs_dim"], 7)
        self.assertEqual(result["action_semantics"]["controller_config"]["arm"]["urdf_path"], "robot.urdf")
        self.assertEqual(result["observation_schema"][-1]["audience"], "critic_only")
        self.assertNotIn("diagnostic_cameras", result["experiment_config"])

    def test_best_checkpoint_requires_completed_episodes_and_finite_success(self):
        self.assertIsNone(completed_episode_success_metric({"completed_episodes": 0, "metrics": {"success_once": 1.0}}))
        self.assertIsNone(completed_episode_success_metric({"completed_episodes": 2, "metrics": {"success_once": float("nan")}}))
        self.assertIsNone(completed_episode_success_metric({"completed_episodes": 2, "metrics": {"return": 10.0}}))
        self.assertEqual(
            completed_episode_success_metric({"completed_episodes": 2, "metrics": {"success_once": 0.0}}),
            ("success_once", 0.0),
        )


if __name__ == "__main__":
    unittest.main()

"""CPU-only checks for gripper PPO checkpoint provenance enforcement."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gripper_worker import (  # noqa: E402
    ENV_ID,
    NATIVE_SOURCE_PATHS,
    PpoActor,
    ROBOT_UID,
    digest,
    validate_checkpoint_manifest,
)


class CheckpointManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "final_ckpt.pt"
        self.checkpoint.write_bytes(b"raw state dict fixture")
        self.manifest = self.root / "final_ckpt.pt.metadata.json"
        self.live = {
            "environment_source_sha256": "a" * 64,
            "robot_urdf_sha256": "b" * 64,
            "source_file_sha256": {path: "c" * 64 for path in NATIVE_SOURCE_PATHS},
            "sim_freq": 200,
            "control_freq": 20,
            "environment_action_scale": 0.25,
        }
        self.source = {"file_sha256": {
            **self.live["source_file_sha256"],
            "scripts/train_ppo.py": "d" * 64,
            "scripts/training_provenance.py": "e" * 64,
        }}
        self.saved = {
            "env_id": ENV_ID,
            "robot_uid": ROBOT_UID,
            "control_mode": "pd_ee_delta_pose",
            "obs_mode": "state",
            "model_dimensions": {"actor_obs_dim": 7, "critic_obs_dim": 7,
                                 "action_dim": 7, "critic_extra_dim": 0},
            "observation_schema": [{"path": "extra.tcp_pose", "shape": [7],
                                    "start": 0, "stop": 7,
                                    "audience": "actor_and_critic"}],
            "action_semantics": {"environment_action_scale": 0.25},
            "physics": {"sim_freq": 200, "control_freq": 20},
        }
        self.config = {
            "args": {"env_id": ENV_ID, "control_mode": "pd_ee_delta_pose",
                     "sim_backend": "physx_cuda"},
            "env_kwargs": {"obs_mode": "state", "control_mode": "pd_ee_delta_pose",
                           "sim_backend": "physx_cuda"},
            "semantics": self.saved,
            "source": self.source,
        }
        self.sidecar = {
            "schema_version": 1,
            "format": "raw_torch_state_dict",
            "checkpoint_sha256": digest(self.checkpoint),
            "semantics": self.saved,
            "source": self.source,
            "run_config_sha256": "",
        }

    def save_native(self):
        config_file = self.root / "run_config.json"
        config_file.write_text(json.dumps(self.config) + "\n")
        self.sidecar["run_config_sha256"] = digest(config_file)
        self.manifest.write_text(json.dumps(self.sidecar) + "\n")

    def validate(self):
        return validate_checkpoint_manifest(self.checkpoint, self.manifest, 7, 7, self.live)

    def test_native_ppo_sidecar_matches_exact_gripper_task(self):
        self.save_native()
        self.assertEqual(self.validate(), self.sidecar)

    def test_replaced_checkpoint_is_rejected_before_loading(self):
        self.save_native()
        self.checkpoint.write_bytes(b"replaced weights")
        with self.assertRaisesRegex(ValueError, "Checkpoint SHA256"):
            self.validate()

    def test_equal_dimensions_do_not_override_observation_semantics(self):
        self.saved["observation_schema"][0]["path"] = "extra.other_pose"
        self.save_native()
        with self.assertRaisesRegex(ValueError, "observation_schema"):
            self.validate()

    def test_wrong_training_task_and_backend_are_rejected(self):
        self.saved["env_id"] = "WheelMountGripper-v1"
        self.save_native()
        with self.assertRaisesRegex(ValueError, "env_id"):
            self.validate()
        self.saved["env_id"] = ENV_ID
        self.config["args"]["sim_backend"] = "physx_cpu"
        self.save_native()
        with self.assertRaisesRegex(ValueError, "args.sim_backend"):
            self.validate()

    def test_collision_geometry_hash_change_is_rejected(self):
        self.save_native()
        self.live["source_file_sha256"][NATIVE_SOURCE_PATHS[3]] = "f" * 64
        with self.assertRaisesRegex(ValueError, "wheel_disc.stl.coacd.ply"):
            self.validate()

    def test_run_config_and_override_must_match_training(self):
        self.save_native()
        (self.root / "run_config.json").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "Run configuration SHA256"):
            self.validate()
        self.config["env_kwargs"]["gripper_stiffness"] = 40_000
        self.save_native()
        with self.assertRaisesRegex(ValueError, "env_kwargs.gripper_stiffness"):
            self.validate()

    def test_missing_training_code_hash_is_rejected(self):
        del self.source["file_sha256"]["scripts/train_ppo.py"]
        self.save_native()
        with self.assertRaisesRegex(ValueError, "training code"):
            self.validate()

    def test_legacy_declaration_still_validates(self):
        legacy = {
            "checkpoint_sha256": digest(self.checkpoint),
            "environment_id": ENV_ID,
            "environment_source_sha256": self.live["environment_source_sha256"],
            "robot_uid": ROBOT_UID,
            "robot_urdf_sha256": self.live["robot_urdf_sha256"],
            "observation_mode": "state",
            "control_mode": "pd_ee_delta_pose",
            "observation_dim": 7,
            "actor_input_dim": 7,
            "action_dim": 7,
            "architecture": "ppo_fast_256x3_tanh",
            "observation_semantics": "true_seated_frame_tcp_pose_7d",
            "action_semantics": "seated_frame_delta_pose_6d_closed_gripper",
            "training_source": "recorded_training_run",
        }
        self.manifest.write_text(json.dumps(legacy) + "\n")
        self.assertEqual(self.validate(), legacy)
        different = copy.deepcopy(legacy)
        different["robot_uid"] = "panda"
        self.manifest.write_text(json.dumps(different) + "\n")
        with self.assertRaisesRegex(ValueError, "robot_uid"):
            self.validate()

    def test_native_sidecar_loads_a_seven_by_seven_ppo_actor(self):
        import torch

        layers = torch.nn.Sequential(
            torch.nn.Linear(7, 256), torch.nn.Tanh(),
            torch.nn.Linear(256, 256), torch.nn.Tanh(),
            torch.nn.Linear(256, 256), torch.nn.Tanh(),
            torch.nn.Linear(256, 7),
        )
        state = {"actor_mean." + key: value for key, value in layers.state_dict().items()}
        state["actor_logstd"] = torch.zeros(1, 7)
        torch.save(state, self.checkpoint)
        self.sidecar["checkpoint_sha256"] = digest(self.checkpoint)
        self.save_native()
        actor = PpoActor(torch, 7, 7, self.checkpoint, self.manifest, self.live)
        self.assertEqual(tuple(actor(torch.zeros(1, 7)).shape), (1, 7))

    def test_fixed_wheel_actor_dimensions_fail_even_with_a_matching_manifest(self):
        import torch

        state = {
            "actor_mean.0.weight": torch.zeros(256, 277),
            "actor_mean.0.bias": torch.zeros(256),
            "actor_mean.2.weight": torch.zeros(256, 256),
            "actor_mean.2.bias": torch.zeros(256),
            "actor_mean.4.weight": torch.zeros(256, 256),
            "actor_mean.4.bias": torch.zeros(256),
            "actor_mean.6.weight": torch.zeros(6, 256),
            "actor_mean.6.bias": torch.zeros(6),
        }
        torch.save(state, self.checkpoint)
        self.sidecar["checkpoint_sha256"] = digest(self.checkpoint)
        self.save_native()
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            PpoActor(torch, 7, 7, self.checkpoint, self.manifest, self.live)


if __name__ == "__main__":
    unittest.main()

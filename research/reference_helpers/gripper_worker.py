"""Step the grasped-wheel ManiSkill task through a small JSON-lines protocol.

This process runs under the simulation venv. It never publishes robot commands.
The ``scripted_insert`` controller is a scene probe, not a learned policy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

PREFIX = "GRIPPER_RPC "
ENV_ID = "KinovaWheelMountGripper-v1"
ROBOT_UID = "kinova_wheel_gen3_robotiq_2f85"
ARCHITECTURE = "ppo_fast_256x3_tanh"
NATIVE_SOURCE_PATHS = (
    "kinova_wheel/envs/wheel_mount_gripper.py",
    "kinova_wheel/robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85.py",
    "kinova_wheel/assets/robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85.urdf",
    "kinova_wheel/assets/custom/wheel_and_mount/wheel_disc.stl.coacd.ply",
    "kinova_wheel/assets/custom/wheel_and_mount/wheel_gripper.stl",
    "kinova_wheel/assets/custom/wheel_and_mount/wheel_mount_hub.stl",
    "kinova_wheel/assets/custom/wheel_and_mount/wheel_mount_leg.stl",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(path: Path) -> str:
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def plain(tensor):
    return [float(value) for value in tensor.detach().reshape(-1).cpu().tolist()]


def scalar(tensor) -> float:
    return plain(tensor)[0]


def boolean(tensor) -> bool:
    return bool(tensor.detach().reshape(-1)[0].item())


def emit_rpc(record):
    print(PREFIX + json.dumps(record, allow_nan=False, separators=(",", ":")), flush=True)


def validate_checkpoint_manifest(checkpoint: Path, manifest: Path,
                                 observation_dim: int, action_dim: int,
                                 semantics: dict) -> dict:
    """Validate either this bridge's legacy declaration or a native PPO sidecar.

    The native form is written by scripts/training_provenance.py next to a raw
    state-dict checkpoint. Dimensions alone do not establish compatibility.
    """
    if not manifest.is_file():
        raise ValueError("Policy requires a checkpoint provenance manifest")
    declaration = json.loads(manifest.read_text())
    if not isinstance(declaration, dict):
        raise ValueError("Checkpoint manifest must be a JSON object")
    if declaration.get("checkpoint_sha256") != digest(checkpoint):
        raise ValueError("Checkpoint SHA256 does not match its provenance manifest")

    if "semantics" in declaration:
        if declaration.get("schema_version") != 1 or declaration.get("format") != "raw_torch_state_dict":
            raise ValueError("Unsupported native PPO checkpoint metadata format")
        saved = declaration["semantics"]
        if not isinstance(saved, dict):
            raise ValueError("Native PPO sidecar has no training semantics")
        expected = {
            "env_id": ENV_ID,
            "robot_uid": ROBOT_UID,
            "control_mode": "pd_ee_delta_pose",
            "obs_mode": "state",
            "model_dimensions": {
                "actor_obs_dim": observation_dim,
                "critic_obs_dim": observation_dim,
                "action_dim": action_dim,
                "critic_extra_dim": 0,
            },
            "observation_schema": [{
                "path": "extra.tcp_pose", "shape": [observation_dim],
                "start": 0, "stop": observation_dim,
                "audience": "actor_and_critic",
            }],
        }
        mismatches = [key for key, value in expected.items() if saved.get(key) != value]
        physics = saved.get("physics")
        if not isinstance(physics, dict) or any(
            physics.get(key) != semantics[key] for key in ("sim_freq", "control_freq")
        ):
            mismatches.append("physics")
        action_semantics = saved.get("action_semantics")
        if not isinstance(action_semantics, dict) or (
            action_semantics.get("environment_action_scale") != semantics["environment_action_scale"]
        ):
            mismatches.append("action_semantics")
        if mismatches:
            raise ValueError("Native PPO sidecar does not match the live gripper task: "
                             + ", ".join(mismatches))
        source = declaration.get("source")
        hashes = source.get("file_sha256") if isinstance(source, dict) else None
        if not isinstance(hashes, dict):
            raise ValueError("Native PPO sidecar has no source file hashes")
        required_hashes = ("scripts/train_ppo.py", "scripts/training_provenance.py")
        missing = [path for path in required_hashes if not isinstance(hashes.get(path), str)
                   or not re.fullmatch(r"[0-9a-f]{64}", hashes[path])]
        if missing:
            raise ValueError("Native PPO sidecar does not identify its training code: "
                             + ", ".join(missing))
        source_mismatches = [path for path, current in semantics["source_file_sha256"].items()
                             if hashes.get(path) != current]
        if source_mismatches:
            raise ValueError("Native PPO sidecar source SHA256 differs from the live gripper task: "
                             + ", ".join(source_mismatches))
        run_config_hash = declaration.get("run_config_sha256")
        if not isinstance(run_config_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", run_config_hash):
            raise ValueError("Native PPO sidecar is missing its run configuration SHA256")
        run_config_path = checkpoint.parent / "run_config.json"
        if not run_config_path.is_file():
            raise ValueError("Native PPO sidecar requires run_config.json next to the checkpoint")
        if digest(run_config_path) != run_config_hash:
            raise ValueError("Run configuration SHA256 does not match the native PPO sidecar")
        run_config = json.loads(run_config_path.read_text())
        if (not isinstance(run_config, dict) or
                run_config.get("semantics") != saved or
                run_config.get("source") != source):
            raise ValueError("Run configuration provenance differs from the native PPO sidecar")
        args = run_config.get("args")
        env_kwargs = run_config.get("env_kwargs")
        if not isinstance(args, dict) or not isinstance(env_kwargs, dict):
            raise ValueError("Native PPO run configuration is missing training arguments")
        required_args = {"env_id": ENV_ID, "control_mode": "pd_ee_delta_pose",
                         "sim_backend": "physx_cuda"}
        required_env_kwargs = {"obs_mode": "state", "control_mode": "pd_ee_delta_pose",
                               "sim_backend": "physx_cuda"}
        mismatches = [f"args.{key}" for key, value in required_args.items()
                      if args.get(key) != value]
        mismatches += [f"env_kwargs.{key}" for key, value in required_env_kwargs.items()
                       if env_kwargs.get(key) != value]
        for key in ("experiment_profile", "residual_history", "action_penalty",
                    "gripper_stiffness", "nullspace_gain", "robot_uids"):
            if key in env_kwargs:
                mismatches.append(f"env_kwargs.{key}")
        if mismatches:
            raise ValueError("Native PPO training arguments differ from the live gripper task: "
                             + ", ".join(mismatches))
        return declaration

    required = {
        "environment_id": ENV_ID,
        "environment_source_sha256": semantics["environment_source_sha256"],
        "robot_uid": ROBOT_UID,
        "robot_urdf_sha256": semantics["robot_urdf_sha256"],
        "observation_mode": "state",
        "control_mode": "pd_ee_delta_pose",
        "observation_dim": observation_dim,
        "actor_input_dim": observation_dim,
        "action_dim": action_dim,
        "architecture": ARCHITECTURE,
        "observation_semantics": "true_seated_frame_tcp_pose_7d",
        "action_semantics": "seated_frame_delta_pose_6d_closed_gripper",
    }
    mismatches = [name for name, expected in required.items()
                  if declaration.get(name) != expected]
    if mismatches:
        raise ValueError("Checkpoint manifest does not match the live gripper task: "
                         + ", ".join(mismatches))
    if declaration.get("training_source") in (None, "", "unknown"):
        raise ValueError("Checkpoint manifest must identify training_source")
    return declaration


class PpoActor:
    """Strictly load the actor portion of the mentor's PPO-fast architecture."""

    def __init__(self, torch, observation_dim: int, action_dim: int,
                 checkpoint: Path, manifest: Path, semantics: dict):
        import torch.nn as nn

        declaration = validate_checkpoint_manifest(
            checkpoint, manifest, observation_dim, action_dim, semantics)
        layers = []
        for incoming, outgoing in [(observation_dim, 256), (256, 256),
                                   (256, 256), (256, action_dim)]:
            layers.append(nn.Linear(incoming, outgoing))
            if outgoing == 256:
                layers.append(nn.Tanh())
        actor = nn.Sequential(*layers)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError("Expected a PPO state_dict checkpoint")
        actor_state = {key.removeprefix("actor_mean."): value for key, value in state.items()
                       if key.startswith("actor_mean.")}
        actor.load_state_dict(actor_state, strict=True)
        actor.eval()
        self.actor = actor
        self.manifest = declaration

    def __call__(self, observation):
        return self.actor(observation.cpu()).to(observation.device)


class Session:
    def __init__(self, args):
        import gymnasium as gym
        import numpy as np
        import torch
        import kinova_wheel  # noqa: F401 -- registers the task and robot
        import mani_skill

        self.args = args
        self.torch = torch
        self.np = np
        self.output = args.output_dir.resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.trajectory = (self.output / "rollout.jsonl").open("x", buffering=1)
        self.summaries = []
        self.current = None
        self.observation = None
        self.closed = False
        self.status = "initializing"
        project = args.project_dir.resolve()
        source = project / "kinova_wheel/envs/wheel_mount_gripper.py"
        assets = project / "kinova_wheel/assets"
        robot_urdf = assets / "robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85.urdf"
        custom = assets / "custom/wheel_and_mount"
        wheels = {
            "wheel_mesh": custom / "wheel_gripper.stl",
            "hub_mesh": custom / "wheel_mount_hub.stl",
            "leg_mesh": custom / "wheel_mount_leg.stl",
        }
        required = [source, robot_urdf, *wheels.values()]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Required gripper task files are absent: " + ", ".join(missing))
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        self.env = gym.make(ENV_ID, num_envs=1, obs_mode="state",
                            control_mode="pd_ee_delta_pose", sim_backend="physx_cuda",
                            render_backend="gpu", render_mode="rgb_array",
                            robot_uids=ROBOT_UID)
        self.base = self.env.unwrapped
        self.action_dim = int(self.env.action_space.shape[-1])
        if self.action_dim != 7:
            raise ValueError(f"Unexpected action shape {self.env.action_space.shape}")
        self.joint_names = [joint.name for joint in self.base.agent.robot.get_active_joints()]
        self.observation_dim = int(self.env.observation_space.shape[-1])
        if self.observation_dim != 7:
            raise ValueError(f"Unexpected observation shape {self.env.observation_space.shape}")
        semantics = {"environment_source_sha256": digest(source),
                     "robot_urdf_sha256": digest(robot_urdf),
                     "source_file_sha256": {
                         path: digest(project / path) for path in NATIVE_SOURCE_PATHS
                     },
                     "sim_freq": int(self.base.sim_freq),
                     "control_freq": int(self.base.control_freq),
                     "environment_action_scale": float(self.base._action_scale)}
        self.actor = None
        if args.controller == "policy":
            self.actor = PpoActor(torch, self.observation_dim, self.action_dim,
                                  args.checkpoint, args.checkpoint_manifest, semantics)
        packages = {}
        for name in ("torch", "sapien", "mani_skill", "gymnasium", "numpy"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = "unavailable"
        self.metadata = {
            "event": "metadata", "environment": ENV_ID, "robot_uid": ROBOT_UID,
            "controller": args.controller, "controller_note": (
                "No action" if args.controller == "zero" else
                "Open-loop seated-frame negative-z probe; not policy inference"
                if args.controller == "scripted_insert" else
                "Deterministic PPO-fast actor with strict local provenance manifest"),
            "observation_mode": "state", "observation_dim": self.observation_dim,
            "observation_semantics": "true_seated_frame_tcp_pose_7d",
            "action_dim": self.action_dim,
            "action_semantics": "seated_frame_delta_pose_6d_closed_gripper",
            "control_mode": "pd_ee_delta_pose", "control_freq": self.base.control_freq,
            "sim_freq": self.base.sim_freq, "sim_backend": "physx_cuda",
            "robot_urdf": str(robot_urdf),
            "joint_names": self.joint_names,
            **{key: str(value) for key, value in wheels.items()},
            "environment_source": str(source), "environment_source_sha256": semantics["environment_source_sha256"],
            "robot_urdf_sha256": semantics["robot_urdf_sha256"],
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "checkpoint_sha256": digest(args.checkpoint) if args.checkpoint else None,
            "checkpoint_manifest": str(args.checkpoint_manifest) if args.checkpoint_manifest else None,
            "checkpoint_provenance": self.actor.manifest if self.actor else "not_applicable",
            "project_dir": str(project), "project_commit": git_commit(project),
            "maniskill_source": str(Path(mani_skill.__file__).resolve()),
            "maniskill_commit": git_commit(Path(mani_skill.__file__).resolve().parent.parent),
            "packages": packages, "python": sys.version,
            "contact_epsilon_N": args.contact_epsilon_N,
            "contact_note": "Net wheel-hub and wheel-leg actor-pair forces; neither identifies a spoke or a mesh-surface collision point",
            "reset_note": "Contact is unmeasured at reset; first query is after a physics step",
            "episode_limit": args.max_steps,
        }
        self.write(self.metadata)
        (self.output / "metadata.json").write_text(json.dumps(self.metadata, indent=2) + "\n")
        self.status = "ready"
        self.write_summary()

    def write(self, record):
        self.trajectory.write(json.dumps(record, allow_nan=False) + "\n")

    def write_summary(self):
        record = {"status": self.status, "metadata": self.metadata,
                  "episodes": self.summaries, "current": self.current}
        temp = self.output / "summary.tmp"
        temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        temp.replace(self.output / "summary.json")

    def reset(self, seed: int, episode: int):
        if self.current and not self.current["done"]:
            raise RuntimeError("Current episode must finish before reset")
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        self.np.random.seed(seed)
        random.seed(seed)
        self.observation, _ = self.env.reset(seed=seed)
        self.current = {"episode": episode, "seed": seed, "step": 0,
                        "done": False, "first_hub_contact_step": None,
                        "first_leg_contact_step": None, "peak_hub_force_N": 0.0,
                        "peak_leg_force_N": 0.0, "success_ever": False}
        self.status = "running"
        return self.frame(None, None, False, False)

    def step(self):
        if not self.current or self.current["done"]:
            raise RuntimeError("No active episode")
        with self.torch.no_grad():
            action = self.torch.zeros((1, self.action_dim), device=self.base.device)
            if self.args.controller == "scripted_insert":
                action[0, 2] = -1.0
            elif self.args.controller == "policy":
                action = self.actor(self.observation)
            if not bool(self.torch.isfinite(action).all().item()):
                raise ValueError("Controller returned non-finite action")
            low = self.torch.as_tensor(self.env.action_space.low, device=self.base.device)
            high = self.torch.as_tensor(self.env.action_space.high, device=self.base.device)
            action = self.torch.clamp(action, low, high)
            self.observation, _, terminated, truncated, _ = self.env.step(action)
            self.current["step"] += 1
            hub_force = scalar(self.torch.linalg.vector_norm(
                self.base.scene.get_pairwise_contact_forces(self.base.wheel, self.base.mount_hub), dim=-1))
            leg_force = scalar(self.torch.linalg.vector_norm(
                self.base.scene.get_pairwise_contact_forces(self.base.wheel, self.base.mount_leg), dim=-1))
            return self.frame(hub_force, leg_force, boolean(terminated), boolean(truncated),
                              action=plain(action))

    def frame(self, hub_force, leg_force, terminated, truncated, action=None):
        info = self.base.evaluate()
        current = self.current
        success = boolean(info["success"])
        frame = {
            "event": "frame", "episode": current["episode"], "seed": current["seed"],
            "step": current["step"], "sim_time_s": current["step"] / self.base.control_freq,
            "wall_time_unix": time.time(), "controller": self.args.controller,
            "joint_positions": plain(self.base.agent.robot.get_qpos()),
            "robot_pose_p_qwxyz": plain(self.base.agent.robot.pose.raw_pose),
            "wheel_pose_p_qwxyz": plain(self.base.wheel.pose.raw_pose),
            "hub_pose_p_qwxyz": plain(self.base.mount_hub.pose.raw_pose),
            "leg_pose_p_qwxyz": plain(self.base.mount_leg.pose.raw_pose),
            "observation": plain(self.observation), "action": action,
            "hub_contact_force_N": hub_force, "leg_contact_force_N": leg_force,
            "success": success, "is_grasped": boolean(info["is_grasped"]),
            "worst_hole_dist_mm": scalar(info["worst_hole_dist"]) * 1000,
            "worst_align_dist_mm": scalar(info["worst_align_dist"]) * 1000,
            "worst_depth_mm": scalar(info["worst_depth"]) * 1000,
            "penetrating": boolean(info["penetrating"]),
            "tilt_deg": scalar(info["tilt"]) * 180 / math.pi,
            "done": False,
        }
        if len(frame["joint_positions"]) != len(self.joint_names):
            raise RuntimeError("Joint name/position count mismatch")
        current["success_ever"] |= success
        for name, force in (("hub", hub_force), ("leg", leg_force)):
            if force is None:
                continue
            if not math.isfinite(force):
                raise RuntimeError(f"Non-finite {name} force")
            current[f"peak_{name}_force_N"] = max(current[f"peak_{name}_force_N"], force)
            if force > self.args.contact_epsilon_N and current[f"first_{name}_contact_step"] is None:
                current[f"first_{name}_contact_step"] = current["step"]
        reason = ("terminated" if terminated else "episode_truncated" if truncated else
                  "max_steps" if current["step"] >= self.args.max_steps else None)
        if reason is not None:
            current.update(done=True, stop_reason=reason, success_at_end=success,
                           is_grasped_at_end=frame["is_grasped"])
            frame.update(done=True, stop_reason=reason)
            self.summaries.append(dict(current))
            self.status = "ready"
        self.write(frame)
        self.write_summary()
        return frame

    def close(self, status: str):
        if self.closed:
            return
        self.closed = True
        self.status = status
        self.write_summary()
        self.env.close()
        self.trajectory.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--controller", choices=["zero", "scripted_insert", "policy"], default="zero")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-manifest", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--contact-epsilon-N", type=float, default=0.01)
    args = parser.parse_args()
    if not args.project_dir.is_dir():
        parser.error("Project directory does not exist")
    if args.output_dir.exists():
        parser.error("Output directory already exists")
    if not 1 <= args.max_steps <= 100:
        parser.error("max-steps must be in [1, 100]")
    if not math.isfinite(args.contact_epsilon_N) or args.contact_epsilon_N < 0:
        parser.error("contact-epsilon-N must be finite and nonnegative")
    if args.controller == "policy":
        if not args.checkpoint or not args.checkpoint.is_file():
            parser.error("Policy requires an existing --checkpoint")
        if not args.checkpoint_manifest or not args.checkpoint_manifest.is_file():
            parser.error("Policy requires an existing --checkpoint-manifest")
    elif args.checkpoint or args.checkpoint_manifest:
        parser.error("Checkpoint arguments require --controller policy")
    return args


def main():
    args = parse_args()
    sys.path.insert(0, str(args.project_dir.resolve()))
    session = None
    try:
        session = Session(args)
        emit_rpc({"ok": True, "event": "ready", "metadata": session.metadata})
        for line in sys.stdin:
            try:
                request = json.loads(line)
                op = request.get("op")
                if op == "reset":
                    frame = session.reset(int(request["seed"]), int(request["episode"]))
                    emit_rpc({"ok": True, "result": frame})
                elif op == "step":
                    emit_rpc({"ok": True, "result": session.step()})
                elif op == "close":
                    session.close(request.get("status", "interrupted"))
                    emit_rpc({"ok": True, "result": {"status": session.status}})
                    break
                else:
                    raise ValueError(f"Unknown operation: {op}")
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                emit_rpc({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit_rpc({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        if session is not None and not session.closed:
            session.close("interrupted")


if __name__ == "__main__":
    main()

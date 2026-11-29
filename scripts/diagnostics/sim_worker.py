"""Existing fixed-wheel PPO environment, driven one step at a time by ROS or CLI.

Uses explicit experiment profiles without changing legacy defaults. Stdout is a JSON protocol;
library diagnostics go to stderr. No robot driver or network control is used.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

from pose_metrics import measurements

PREFIX = "KINOVA_RPC "


def json_default(value):
    """Preserve numeric values when simulator configs contain arrays or scalars."""
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def json_dumps(value, **kwargs):
    return json.dumps(value, default=json_default, allow_nan=False, **kwargs)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(path):
    def git(*args):
        p = subprocess.run(["git", "-C", str(path), *args], text=True,
                           capture_output=True, check=False)
        return p.stdout.strip() if p.returncode == 0 else "unavailable"
    return {"path": str(path), "commit": git("rev-parse", "HEAD"),
            "status": git("status", "--porcelain")}


def plain(t):
    return [float(x) for x in t.detach().reshape(-1).cpu().tolist()]


def scalar(t):
    return plain(t)[0]


class Session:
    def __init__(self, args):
        self.args = args
        self.output = args.output_dir.resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.closed = False
        self.vec = None
        self.current = None
        self.summaries = []
        self.status = "initializing"
        self.jsonl = (self.output / "rollout.jsonl").open("w", buffering=1)
        self.csv_file = (self.output / "metrics.csv").open("w", newline="", buffering=1)
        fields = ["episode", "seed", "step", "sim_time_s", "align_mm", "axial_mm",
                  "hole_mm", "success", "contact_force_N", "action",
                  "signed_center_axial_mm", "center_lateral_mm", "axis_tilt_deg",
                  "wheel_drift_from_reset_mm", "perception_translation_bias_mm",
                  "joint_limit_margin_rad", "joint_limits_satisfied",
                  "center_at_or_beyond_seated_plane", "controller"]
        self.csv = csv.DictWriter(self.csv_file, fieldnames=fields, extrasaction="ignore")
        self.csv.writeheader()
        self.metadata = {"event": "metadata", "status": "initializing"}
        self.write_summary()

        project = args.project_dir.resolve()
        sys.path[:0] = [str(project), str(project / "scripts")]
        import gymnasium as gym
        import numpy as np
        import torch
        import kinova_wheel
        import mani_skill
        from train_ppo import Agent
        from training_provenance import build_semantics, inspect_checkpoint_provenance
        from mani_skill.utils import sapien_utils
        from mani_skill.utils.wrappers.record import RecordEpisode
        from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: run with the lab GPU Python environment")
        self.torch, self.np = torch, np
        torch.backends.cudnn.deterministic = True
        env = gym.make("KinovaWheelMountFixed-v1", num_envs=1, obs_mode="state",
                       control_mode="pd_ee_delta_pose", sim_backend="physx_cuda",
                       render_backend="gpu", render_mode="rgb_array",
                       experiment_profile=args.experiment_profile,
                       diagnostic_cameras=args.diagnostic_cameras)
        if args.record_video:
            env = RecordEpisode(env, output_dir=str(self.output / "recordings"),
                                save_trajectory=True, trajectory_name="trajectory",
                                save_video=True, max_steps_per_video=args.max_steps,
                                video_fps=20, record_env_state=True,
                                source_type="policy", source_desc="ROS-stepped PPO diagnostic")
        self.vec = ManiSkillVectorEnv(env, num_envs=1, auto_reset=False,
                                     ignore_terminations=True)
        self.base = self.vec.base_env
        semantics = build_semantics(
            self.base, self.vec.single_observation_space.shape,
            self.vec.single_action_space.shape, experiment_profile=args.experiment_profile,
        )
        self.provenance = {"status": "not_applicable_zero_action_controller"}
        self.agent = None
        if args.controller == "policy":
            self.provenance = inspect_checkpoint_provenance(
                args.checkpoint, semantics, allow_distribution_shift=True,
            )
            self.agent = Agent(self.vec).to(self.vec.device)
            state = torch.load(args.checkpoint, map_location=self.vec.device, weights_only=True)
            self.agent.load_state_dict(state, strict=True)
            self.agent.eval()
        self.contact_probe = {"status": "pending_positive_pair_force" if args.probe_detailed_contacts else "not_requested"}
        self.initial_wheel = None
        self.joint_limits = self.base.agent.robot.get_qlimits()[0].detach().cpu().tolist()
        self.wheel = sapien_utils.get_obj_by_name(self.base.agent.robot.get_links(), "wheel_link")
        if self.wheel is None:
            raise RuntimeError("Missing wheel_link: wrong environment/robot")
        names = [j.name for j in self.base.agent.robot.get_active_joints()]
        assets = project / "kinova_wheel/assets"
        robot = assets / "robots/kinova_gen3_robotiq_2f85/kinova_gen3_wheel.urdf"
        custom = assets / "custom/wheel_and_mount"
        files = [project / "kinova_wheel/envs/wheel_mount_fixed.py",
                 project / "scripts/train_ppo.py", robot, custom / "wheel.stl",
                 custom / "wheel.stl.coacd.ply", custom / "wheel_mount_hub.stl",
                 custom / "wheel_mount_leg.stl"]
        packages = {}
        for name in ["torch", "sapien", "mani_skill", "gymnasium", "numpy"]:
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = "unavailable"
        self.metadata = {
            "event": "metadata", "environment": "KinovaWheelMountFixed-v1",
            "control_mode": "pd_ee_delta_pose", "action_mode": args.action_mode,
            "checkpoint": str(args.checkpoint.resolve()) if args.controller == "policy" else None,
            "checkpoint_sha256": digest(args.checkpoint) if args.controller == "policy" else None,
            "checkpoint_provenance": self.provenance, "semantics": semantics,
            "controller": args.controller, "baseline_pair": args.baseline_pair,
            "experiment_profile": args.experiment_profile,
            "experiment_config": self.base.experiment_config,
            "camera_names": list(self.base._human_render_cameras),
            "camera_note": "Render-only cameras; policy sensor and observations are unchanged",
            "reset_note": "No physics contact query at reset; first measured force is after an action step",
            "geometry_note": "Signed center separation and joint checks do not establish mesh clearance",

            "project": git_info(project), "maniskill": git_info(Path(mani_skill.__file__).resolve().parent.parent),
            "environment_source": str(Path(sys.modules[type(self.base).__module__].__file__).resolve()),
            "packages": packages, "python": sys.version, "joint_names": names,
            "observation_dim": int(self.vec.single_observation_space.shape[0]),
            "critic_extra_dim": int(self.base.critic_extra_dim),
            "action_scale": float(self.base._action_scale),
            "execution_action_clip": "Clipped to the environment action space, as in PPO training",
            "control_freq": self.base.control_freq, "sim_freq": self.base.sim_freq,
            "sim_config": self.base.sim_config.dict(),
            "contact_epsilon_N": args.contact_epsilon_N,
            "contact_note": "Net pairwise wheel-link vs combined hub+leg force; not a surface label or damage threshold",
            "robot_urdf": str(robot), "wheel_mesh": str(custom / "wheel.stl"),
            "hub_mesh": str(custom / "wheel_mount_hub.stl"),
            "leg_mesh": str(custom / "wheel_mount_leg.stl"),
            "sha256": {str(p): digest(p) for p in files},
        }
        if len(names) != 7:
            raise RuntimeError(f"Expected 7 joints, found {names}")
        self.emit(self.metadata)
        (self.output / "metadata.json").write_text(json_dumps(self.metadata, indent=2) + "\n")
        self.status = "ready"
        self.write_summary()

    def emit(self, event):
        self.jsonl.write(json_dumps(event) + "\n")

    def write_summary(self):
        data = {"status": self.status, "metadata": self.metadata,
                "episodes": self.summaries, "current": self.current}
        temporary = self.output / "summary.tmp"
        temporary.write_text(json_dumps(data, indent=2) + "\n")
        temporary.replace(self.output / "summary.json")

    def reset(self, seed, episode):
        if self.current and not self.current["done"]:
            raise RuntimeError("Finish or close the current episode before reset")
        random.seed(seed)
        self.np.random.seed(seed)
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        self.obs, _ = self.vec.reset(seed=seed)
        self.current = {"episode": episode, "seed": seed, "step": 0, "done": False,
                        "first_contact_step": None, "peak_contact_force_N": 0.0,
                        "success_ever": False, "contact_steps": 0}
        self.initial_wheel = plain(self.wheel.pose.raw_pose)
        self.status = "running"
        return self.frame(None, None, False)

    def step(self):
        if not self.current or self.current["done"]:
            raise RuntimeError("No active episode")
        with self.torch.no_grad():
            if self.args.controller == "zero":
                action = self.torch.zeros((1, *self.vec.single_action_space.shape), device=self.vec.device)
            else:
                action = self.agent.get_action(self.obs, deterministic=self.args.action_mode == "deterministic")
            if not bool(self.torch.isfinite(action).all()):
                raise RuntimeError("Policy returned non-finite actions")
            raw_action = plain(action)
            low = self.torch.as_tensor(self.vec.single_action_space.low, device=self.vec.device)
            high = self.torch.as_tensor(self.vec.single_action_space.high, device=self.vec.device)
            action = self.torch.clamp(action, low, high)
            self.obs, _, _, truncated, _ = self.vec.step(action)
            self.current["step"] += 1
            # A query failure is an error, never a zero-force observation.
            forces = self.base.scene.get_pairwise_contact_forces(self.wheel, self.base.mount)
            force = scalar(self.torch.linalg.vector_norm(forces, dim=-1).max())
            if (self.args.probe_detailed_contacts and force > self.args.contact_epsilon_N
                    and self.contact_probe["status"] == "pending_positive_pair_force"):
                self.probe_contacts()
            tr = bool(self.torch.as_tensor(truncated).any().item())
            return self.frame(force, plain(action), tr, raw_action=raw_action)

    def probe_contacts(self):
        """Probe availability without inventing surface labels or contact positions."""
        try:
            contacts = self.base.scene.get_contacts()
            count = len(contacts)
            point_count = sum(len(getattr(contact, "points", [])) for contact in contacts)
            self.contact_probe = {
                "status": "backend_returned_contacts" if count else "empty_despite_positive_pair_force",
                "all_scene_contact_count": count, "all_scene_point_count": point_count,
                "target_pair_or_surface_identified": False,
                "note": "These counts include all scene contacts; no spoke/hub label is inferred",
            }
        except Exception as exc:
            self.contact_probe = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}",
                                  "target_pair_or_surface_identified": False}
        self.emit({"event": "detailed_contact_probe", **self.contact_probe})
        (self.output / "detailed_contact_probe.json").write_text(json_dumps(self.contact_probe, indent=2) + "\n")

    def save_snapshots(self, frame, first_contact):
        if not self.args.record_video:
            return
        if frame["step"] not in self.args.snapshot_steps and not first_contact and not frame["done"]:
            return
        import cv2
        target = self.output / "frames"
        target.mkdir(exist_ok=True)
        frame["snapshots"] = {}
        for name in self.metadata["camera_names"]:
            pixels = self.base.render_rgb_array(camera_name=name)
            rgb = pixels[0].detach().cpu().numpy().astype(self.np.uint8)
            filename = f"episode{frame['episode']:03d}-seed{frame['seed']}-step{frame['step']:04d}-{name}.png"
            path = target / filename
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"Could not save snapshot: {path}")
            frame["snapshots"][name] = str(path.relative_to(self.output))

    def frame(self, force, action, truncated, raw_action=None):
        info = self.base.evaluate()
        axial = self.base.hole_errors()[..., 2].abs().max(dim=1).values
        success = bool(info["success"][0].item())
        c = self.current
        frame = {
            "event": "frame", "episode": c["episode"], "seed": c["seed"], "step": c["step"],
            "sim_time_s": c["step"] / self.base.control_freq, "wall_time_unix": time.time(),
            "joint_positions": plain(self.base.agent.robot.get_qpos()),
            "robot_pose_p_qwxyz": plain(self.base.agent.robot.pose.raw_pose),
            "wheel_pose_p_qwxyz": plain(self.wheel.pose.raw_pose),
            "mount_pose_p_qwxyz": plain(self.base.mount.pose.raw_pose),
            "percept_pose_p_qwxyz": plain(self.base.percept_pose.raw_pose),
            "true_seated_pose_p_qwxyz": plain(self.base.seated_pose.raw_pose),
            "align_mm": scalar(info["worst_align_dist"]) * 1000,
            "axial_mm": scalar(axial) * 1000,
            "hole_mm": scalar(info["worst_hole_dist"]) * 1000,
            "success": success, "contact_force_N": force, "action": action,
            "done": False, "controller": self.args.controller, "raw_action": raw_action,
        }
        frame.update(measurements(
            frame["wheel_pose_p_qwxyz"], frame["true_seated_pose_p_qwxyz"],
            frame["percept_pose_p_qwxyz"], self.initial_wheel,
            frame["joint_positions"], self.joint_limits,
        ))
        first_contact = (force is not None and force > self.args.contact_epsilon_N
                         and c["first_contact_step"] is None)
        # JSON serialization also rejects NaN in nested pose/action lists.
        json_dumps(frame)
        c["success_ever"] |= success
        if force is not None:
            if not math.isfinite(force):
                raise RuntimeError("Non-finite contact force")
            c["peak_contact_force_N"] = max(c["peak_contact_force_N"], force)
            if force > self.args.contact_epsilon_N:
                c["contact_steps"] += 1
                if c["first_contact_step"] is None:
                    c["first_contact_step"] = c["step"]
        reason = None
        if truncated:
            reason = "episode_truncated"
        elif c["step"] >= self.args.max_steps:
            reason = "max_steps"
        elif force is not None and self.args.stop_at_force_N is not None and force >= self.args.stop_at_force_N:
            reason = "diagnostic_force_limit"
        if reason:
            c.update(done=True, stop_reason=reason, success_at_end=success,
                     final_align_mm=frame["align_mm"], final_axial_mm=frame["axial_mm"])
            frame.update(done=True, stop_reason=reason)
        self.save_snapshots(frame, first_contact)
        self.emit(frame)
        self.csv.writerow(frame)
        self.csv_file.flush()
        if reason:
            self.summaries.append(dict(c))
            self.emit({"event": "episode_complete", **c})
        self.write_summary()
        return frame

    def close(self, status="closed"):
        if self.closed:
            return
        self.closed = True
        self.status = status
        try:
            if self.vec is not None:
                self.vec.close()
        finally:
            try:
                self.write_summary()
                self.emit({"event": "session_closed", "status": status})
            finally:
                self.jsonl.close()
                self.csv_file.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--controller", choices=["policy", "zero"], default="policy")
    p.add_argument("--experiment-profile", choices=["legacy", "nominal", "small"], default="legacy")
    p.add_argument("--diagnostic-cameras", action="store_true")
    p.add_argument("--baseline-pair", default="")
    p.add_argument("--probe-detailed-contacts", action="store_true")
    p.add_argument("--snapshot-steps", type=int, nargs="+", default=list(range(11)))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--rpc", action="store_true")
    p.add_argument("--record-video", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-episodes", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--action-mode", choices=["deterministic", "sampled"], default="deterministic")
    p.add_argument("--contact-epsilon-N", type=float, default=0.01)
    p.add_argument("--stop-at-force-N", type=float)
    a = p.parse_args()
    if not (a.project_dir / "scripts/train_ppo.py").is_file():
        p.error("Check the project-dir path")
    if a.controller == "policy" and (a.checkpoint is None or not a.checkpoint.is_file()):
        p.error("Policy mode requires an existing checkpoint")
    if a.output_dir.exists():
        p.error("Output already exists; choose a new output directory")
    if a.num_episodes < 1 or not 1 <= a.max_steps <= 200:
        p.error("num-episodes must be positive; max-steps must be 1..200")
    if (not math.isfinite(a.contact_epsilon_N) or a.contact_epsilon_N < 0
            or (a.stop_at_force_N is not None
                and (not math.isfinite(a.stop_at_force_N) or a.stop_at_force_N <= 0))):
        p.error("Invalid contact threshold")
    if any(step < 0 or step > 200 for step in a.snapshot_steps):
        p.error("Snapshot steps must be between 0 and 200")
    return a


def reply(payload):
    sys.__stdout__.write(PREFIX + json_dumps(payload) + "\n")
    sys.__stdout__.flush()


def main():
    args = parse_args()
    session = None
    status = "closed"
    try:
        with contextlib.redirect_stdout(sys.stderr):
            session = Session.__new__(Session)
            session.__init__(args)
        if args.rpc:
            reply({"ok": True, "event": "ready", "metadata": session.metadata})
            for line in sys.stdin:
                request = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    op = request["op"]
                    if op == "reset":
                        result = session.reset(int(request["seed"]), int(request["episode"]))
                    elif op == "step":
                        result = session.step()
                    elif op == "close":
                        requested_status = request.get("status", "closed")
                        if requested_status not in {"complete", "interrupted", "error", "closed"}:
                            raise ValueError("Invalid close status")
                        if requested_status == "complete" and (not session.summaries or not session.current["done"]):
                            raise ValueError("Cannot mark an unfinished episode complete")
                        session.close(requested_status)
                        reply({"ok": True, "result": "closed"})
                        return
                    else:
                        raise ValueError(f"Unknown operation {op}")
                reply({"ok": True, "result": result})
        else:
            with contextlib.redirect_stdout(sys.stderr):
                for episode in range(args.num_episodes):
                    frame = session.reset(args.seed + episode, episode)
                    while not frame["done"]:
                        frame = session.step()
                    print(json_dumps(session.summaries[-1]), flush=True)
            status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        status = "error"
        traceback.print_exc(file=sys.stderr)
        if args.rpc:
            reply({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        raise SystemExit(1)
    finally:
        if session is not None and hasattr(session, "metadata"):
            with contextlib.redirect_stdout(sys.stderr):
                session.close(status)


if __name__ == "__main__":
    main()

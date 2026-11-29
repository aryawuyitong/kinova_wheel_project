"""Expose explicit mount-pose resets through the frozen nominal worker."""

from copy import deepcopy
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import random

import numpy as np


RESET_MODE = "explicit_mount_pose"
SEED = 0
RESET_ATOL = 2e-6
ACTOR_POSES = ("wheel_pose_p_qwxyz", "hub_pose_p_qwxyz", "leg_pose_p_qwxyz")
ROBOT_POSES = ("robot_pose_p_qwxyz", "tcp_pose_p_qwxyz")
WHEEL_VELOCITIES = ("wheel_linear_velocity_m_s", "wheel_angular_velocity_rad_s")


def _mount_values(mount_pose):
    values = tuple(mount_pose)
    if len(values) != 6 or any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value)
        for value in values
    ):
        raise ValueError("mount_pose must have six finite numbers in metres and radians")
    return tuple(float(value) for value in values)


def _difference(expected, actual, *, length=None, pose=False):
    a = np.asarray(expected, dtype=float)
    b = np.asarray(actual, dtype=float)
    if (a.ndim != 1 or a.size == 0 or a.shape != b.shape
            or (length is not None and a.size != length)
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Reset vectors must be finite and have the expected shape")
    if pose:
        if any(abs(np.linalg.norm(q) - 1.) > 1e-3 for q in (a[3:], b[3:])):
            raise ValueError("Reset poses must use unit quaternions")
        if np.dot(a[3:], b[3:]) < 0.:
            b = b.copy()
            b[3:] *= -1.
    delta = float(np.max(np.abs(a - b)))
    return {"max_abs_difference": delta, "passed": delta <= RESET_ATOL}


def compare_resets(expected, observed):
    """Compare measured reset fields within one case; ignore quaternion sign."""
    comparisons = {
        "reset_plan": {"passed": all(
            expected[key] == observed[key] for key in ("seed", "reset_mode", "mount_pose")
        )},
        "zero_steps": {"passed": all(
            snapshot["control_step"] == snapshot["physics_samples"] == 0
            for snapshot in (expected, observed)
        )},
        "observation": _difference(expected["observation"], observed["observation"],
                                   length=7, pose=True),
        "seated_pose_p_qwxyz": _difference(expected["seated_pose_p_qwxyz"],
                                            observed["seated_pose_p_qwxyz"], length=7, pose=True),
        "seated_axis_world": _difference(expected["seated_axis_world"],
                                         observed["seated_axis_world"], length=3),
    }
    for group, poses in (("robot_state", ROBOT_POSES), ("actor_states", ACTOR_POSES)):
        for key in poses:
            comparisons[key] = _difference(expected[group][key], observed[group][key],
                                           length=7, pose=True)
    for key in ("qpos", "qvel"):
        comparisons[key] = _difference(expected["robot_state"][key], observed["robot_state"][key])
    for key in WHEEL_VELOCITIES:
        comparisons[key] = _difference(expected["actor_states"][key], observed["actor_states"][key],
                                       length=3)
    return {
        "passed": all(result["passed"] for result in comparisons.values()),
        "component_atol": RESET_ATOL,
        "comparisons": comparisons,
        "hidden_solver_state_match_claimed": False,
    }


def _snapshot(session, robot, actors, observation, mount):
    from mani_skill.utils.geometry import rotation_conversions as rc

    seated = session.base.seated_pose
    axis = session.h.flat(rc.quaternion_to_matrix(seated.q)[:, :, 2])
    if abs(np.linalg.norm(axis) - 1.) > 1e-5:
        raise ValueError("The measured seated axis is not a unit vector")
    return {
        "seed": SEED,
        "reset_mode": RESET_MODE,
        "mount_pose": list(mount),
        "control_step": session.control,
        "physics_samples": session.recorder.batches,
        "robot_state": robot,
        "actor_states": actors,
        "observation": observation,
        "seated_pose_p_qwxyz": session.h.flat(seated.raw_pose),
        "seated_axis_world": axis,
    }


def session_factory(project, mount_pose, expected_reset=None, on_reset=None):
    """Bind one seed-0 layout and optional reset verification to a Session factory.

    on_reset receives (session, frame, snapshot) before control is enabled.
    """
    from probe_wheel_pose_observation import load_worker

    project = Path(project).resolve()
    mount = _mount_values(mount_pose)
    expected = deepcopy(expected_reset)
    worker_path = project / "scripts/diagnostics/insertion_safety/paired_nominal_worker.py"
    worker = load_worker(worker_path)
    adapter_path = Path(__file__).resolve()
    adapter_source = adapter_path.read_bytes()
    adapter_sha256 = hashlib.sha256(adapter_source).hexdigest()

    class HeldoutSession(worker.Session):
        def __init__(self, project_dir, reference, output, driver):
            if Path(project_dir).resolve() != project:
                raise ValueError("The reset plan is bound to a different project")
            self.reset_started = False
            super().__init__(project_dir, reference, output, driver)

        def reset(self):
            if self.reset_started or self.did_reset or self.closed:
                raise RuntimeError("Reset is allowed exactly once")
            self.reset_started = True
            random.seed(SEED)
            self.np.random.seed(SEED)
            self.torch.manual_seed(SEED)
            options = {"mount_pose": list(mount)}
            metadata = {
                "reset_mode": RESET_MODE,
                "reset_override_options": options,
                "heldout_session_sha256": adapter_sha256,
            }
            self.metadata.update(metadata)
            self.summary.update(metadata)
            (self.out / "sources" / adapter_path.name).write_bytes(adapter_source)
            self._save_metadata()
            self.observation, info = self.env.reset(seed=SEED, options=options)
            semantics = self.provenance.build_semantics(
                self.base, self.env.observation_space.shape, self.env.action_space.shape,
                env_id=self.h.ENV_ID, control_mode="pd_ee_delta_pose",
                experiment_profile=self.config["args"].get("experiment_profile", "legacy"),
            )
            if semantics != self.config["semantics"]:
                raise ValueError("Live controller, physics or observation semantics differ from the native checkpoint")
            robot, actors = self.h.robot_state(self.base), self._actors()
            observation = self.h.flat(self.observation)
            snapshot = _snapshot(self, robot, actors, observation, mount)
            self.h.save(self.out / "reset_snapshot.json", snapshot)
            same_start = compare_resets(snapshot if expected is None else expected, snapshot)
            initial = {
                **same_start,
                "comparison": "reset_field_validation" if expected is None else "matched_case_reset",
            }
            self.h.save(self.out / "initial_match.json", initial)
            self.metadata.update(live_semantics=semantics, initial_match=initial)
            self._save_metadata()
            if not initial["passed"]:
                raise ValueError("Measured reset failed the explicit mount-pose checks before control")

            self.episode = dict(
                seed=SEED, episode_id=0, controls_completed=0, native_success_once=False,
                native_success_at_end=None, native_terminated_once=False, stop_reason=None,
                reset_observation=observation, reset_robot_state=robot, reset_actor_states=actors,
                reset_info=self.observer.plain(info),
            )
            frame = self._frame(info, robot, actors)
            if on_reset is not None:
                on_reset(self, frame, snapshot)
            self.did_reset = True
            self.summary.update(status="running", episodes=[self.episode], initial_match=initial)
            self.rollout.write(json.dumps(self.metadata, allow_nan=False) + "\n")
            self.rollout.write(json.dumps(frame, allow_nan=False) + "\n")
            self.h.save(self.out / "evaluation_summary.json", self.summary)
            return frame

    return HeldoutSession

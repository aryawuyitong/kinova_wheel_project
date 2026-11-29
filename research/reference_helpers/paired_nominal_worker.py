"""Shared frozen-policy simulation worker for matched direct/live-ROS diagnostics.

Run manually using the simulation Python. This module imports no ROS packages.
RPC stdout contains only lines beginning PAIRED_RPC; library output goes to stderr.
"""
from contextlib import redirect_stdout
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys

PREFIX = "PAIRED_RPC "
HELPER_SHA = "c4f14c19d734e45a775076ce284c5a267ce637f213961fe0a00db1cf27477c5c"
CHECKPOINT_SHA = "cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf"
CONFIG_SHA = "ae75a9ffe6041b845557109c0181b0a131275263865a26a506829bfebd9e9615"
LOADER_SHA = "1a8b7a979980631516494002f9c9dae571866aa8c80276a3b0da672228840996"
STAGE = "post_training_paired_nominal_execution"
JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7", "finger_joint",
          "left_inner_knuckle_joint", "right_outer_knuckle_joint", "right_inner_knuckle_joint",
          "left_inner_finger_joint", "right_inner_finger_joint"]
ASSETS = {"robot_urdf": "kinova_wheel/assets/robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85.urdf",
    "wheel_mesh": "kinova_wheel/assets/custom/wheel_and_mount/wheel_gripper.stl",
    "hub_mesh": "kinova_wheel/assets/custom/wheel_and_mount/wheel_mount_hub.stl",
    "leg_mesh": "kinova_wheel/assets/custom/wheel_and_mount/wheel_mount_leg.stl"}

def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()
def read(path):
    return json.loads(Path(path).read_text())
def load_helper(path):
    sys.dont_write_bytecode = True  # Never create __pycache__ in the immutable reference recording.
    if digest(path) != HELPER_SHA:
        raise ValueError("Reference collector source SHA256 differs from the reviewed nominal collector")
    spec = importlib.util.spec_from_file_location("paired_nominal_reference_collector", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

class Session:
    def __init__(self, project_dir, reference_evaluation, output_dir, driver):
        self.project, self.reference, self.out = map(lambda p: Path(p).resolve(), (project_dir, reference_evaluation, output_dir))
        if driver not in ("direct", "ros") or self.reference.parent != self.project/"runs":
            raise ValueError("Expected direct|ros and a nominal reference in PROJECT/runs")
        if self.project/"runs/diagnostics" not in self.out.parents or not self.out.parent.is_dir() or self.out.exists():
            raise ValueError("Output must be fresh under PROJECT/runs/diagnostics with an existing parent")
        ref, ref_summary = read(self.reference/"run_config.json"), read(self.reference/"evaluation_summary.json")
        if (ref.get("evaluation_stage") != "post_training_nominal_layout_diagnostic" or ref.get("reset_mode") != "nominal_layout"
                or ref.get("checkpoint_sha256") != CHECKPOINT_SHA or ref.get("source_run_config_sha256") != CONFIG_SHA
                or ref.get("seeds") != [0] or ref_summary.get("status") != "complete" or ref_summary.get("errors")
                or ref_summary.get("evaluation_stage") != "post_training_nominal_layout_diagnostic"
                or ref_summary.get("checkpoint_sha256") != CHECKPOINT_SHA or ref_summary.get("source_run_config_sha256") != CONFIG_SHA
                or ref_summary.get("seeds") != [0] or len(ref_summary.get("episodes", [])) != 1
                or ref.get("loader_source_sha256") != LOADER_SHA
                or ref_summary.get("completed_episodes") != 1 or ref_summary.get("controls_completed") != 100
                or ref_summary.get("physics_samples") != 1000 or ref_summary.get("verification", {}).get("passed") is not True
                or digest(self.reference/"source_run_config.json") != CONFIG_SHA):
            raise ValueError("Requires the completed, verified nominal seed-0 final-policy reference")
        self.helper_path = self.reference/"sources/collector.py"
        self.h = load_helper(self.helper_path)
        project, self.native, self.config, checkpoint_meta, kwargs, observer_path = self.h.audit_inputs(ref["source_native_run"], [0])
        if project != self.project:
            raise ValueError("Reference, baseline checkpoint, and requested project differ")
        if any(path == self.out or path in self.out.parents or self.out in path.parents for path in (self.reference, self.native)):
            raise ValueError("Output must be separate from the reference and native checkpoint runs")
        reset_lines = [json.loads(s) for s in (self.reference/"measurements/evaluation/resets.jsonl").read_text().splitlines() if s.strip()]
        if len(reset_lines) != 1 or reset_lines[0]["env_idx"] != [0] or reset_lines[0]["episode_ids"] != [0]:
            raise ValueError("Unexpected reference reset mapping")
        self.reference_reset, self.reference_episode = reset_lines[0], ref_summary["episodes"][0]
        self.reference_options = ref["reset_override_options"]
        self.control, self.did_reset, self.closed = 0, False, False
        self.env = self.manager = self.trace = self.rollout = None
        self.summary = dict(status="initializing", evaluation_stage=STAGE, checkpoint_sha256=CHECKPOINT_SHA,
            source_run_config_sha256=CONFIG_SHA, seeds=[0], run_dir=str(self.out), driver=driver,
            completed_episodes=0, controls_completed=0, physics_samples=0, episodes=[], errors=[])
        self.out.mkdir(exist_ok=False)
        try:
            sys.dont_write_bytecode = True
            sys.path.insert(0, str(self.project))
            import numpy as np
            import torch
            import gymnasium as gym
            import kinova_wheel  # unchanged registration only; no training
            self.np, self.torch, self.gym = np, torch, gym
            torch.set_grad_enabled(False)
            torch.backends.cudnn.deterministic = self.config["args"].get("torch_deterministic", True)
            worker_path = self.project/"scripts/diagnostics/gripper_repro/gripper_worker.py"
            worker = self.h.load_module("paired_nominal_strict_actor", worker_path, LOADER_SHA)
            self.observer = self.h.load_module("paired_nominal_frozen_observer", observer_path, self.h.OBSERVER_SHA)
            provenance_path = self.project/"scripts/training_provenance.py"
            self.provenance = self.h.load_module("paired_nominal_provenance", provenance_path)
            assets = {key: self.project/value for key, value in ASSETS.items()}
            self.metadata = dict(schema_version=1, mode="evaluation", event="metadata", evaluation_stage=STAGE,
                driver=driver, project_dir=str(self.project), run_dir=str(self.out), source_native_run=str(self.native),
                reference_evaluation=str(self.reference), reference_config_sha256=digest(self.reference/"run_config.json"),
                reference_collector_source_sha256=HELPER_SHA, shared_worker_source_sha256=digest(Path(__file__)),
                source_run_config_sha256=CONFIG_SHA, checkpoint_sha256=CHECKPOINT_SHA,
                checkpoint=str(self.native/"final_ckpt.pt"), checkpoint_progress=checkpoint_meta["progress"], seeds=[0],
                expected_num_envs={"evaluation": 1}, effective_env_kwargs=kwargs, effective_ignore_terminations=True,
                effective_reconfiguration_freq=self.config["args"]["eval_reconfiguration_freq"], control_horizon=100,
                episode_limit=100, sim_freq=200, control_freq=20, physics_steps_per_control=10,
                reset_mode="nominal_layout", warmup_controls=0, reward_changes=False, extra_actor_observations=False,
                replay_mode="live_policy_execution", controller="frozen_ppo_deterministic_gpu", joint_names=JOINTS,
                robot_uid=self.config["semantics"]["robot_uid"], env_id=self.h.ENV_ID,
                force_limit_N=None, force_note="Actor-pair net normal forces; endpoint and interval peak are separate; no damage threshold",
                protocol="Identical shared Session for direct and live ROS; native terminations ignored, native 100-step truncation retained",
                **{key: str(path) for key, path in assets.items()}, asset_sha256={key: digest(path) for key, path in assets.items()})
            (self.out/"source_run_config.json").write_bytes((self.native/"run_config.json").read_bytes())
            (self.out/"source_checkpoint.metadata.json").write_bytes((self.native/"final_ckpt.pt.metadata.json").read_bytes())
            sources = self.out/"sources"
            sources.mkdir()
            for source, name in ((Path(__file__), "paired_nominal_worker.py"), (self.helper_path, "collector.py"),
                    (observer_path, "training_observer.py"), (worker_path, "gripper_worker.py"), (provenance_path, "training_provenance.py")):
                (sources/name).write_bytes(source.read_bytes())
            self._save_metadata()
            self.manager = self.observer.ObserverManager(self.out, self.metadata)
            self.env = gym.make(self.h.ENV_ID, num_envs=1, reconfiguration_freq=self.config["args"]["eval_reconfiguration_freq"], **kwargs)
            self.base = self.env.unwrapped
            if torch.device(self.base.device).type != "cuda":
                raise ValueError("Paired execution requires the original CUDA physics backend")
            chain, current = [], self.env
            while True:
                chain.append(dict(class_name=type(current).__module__+"."+type(current).__name__, max_episode_steps=vars(current).get("_max_episode_steps")))
                if not isinstance(current, gym.Wrapper):
                    break
                current = current.env
            limits = [c["max_episode_steps"] for c in chain if c["max_episode_steps"] is not None]
            if (not limits or any(v != 100 for v in limits) or int(self.base.num_envs) != 1
                    or int(self.base.sim_freq) != 200 or int(self.base.control_freq) != 20
                    or not math.isclose(float(self.base.scene.px.timestep), .005, abs_tol=1e-9)
                    or tuple(self.env.observation_space.shape)[-1] != 7 or tuple(self.env.action_space.shape)[-1] != 7
                    or [j.name for j in self.base.agent.robot.get_active_joints()] != JOINTS):
                raise ValueError("Live horizon/frequency/dimensions/joint ordering differ")
            live = dict(source_file_sha256={p: digest(self.project/p) for p in worker.NATIVE_SOURCE_PATHS},
                sim_freq=200, control_freq=20, environment_action_scale=float(self.base._action_scale))
            loaded = worker.PpoActor(torch, 7, 7, self.native/"final_ckpt.pt", self.native/"final_ckpt.pt.metadata.json", live)
            self.network = loaded.actor.to(self.base.device).eval()
            if not all(bool(torch.isfinite(p).all()) for p in self.network.parameters()):
                raise ValueError("Nonfinite actor weights")
            self.env = self.manager.wrap_env(self.env, "evaluation")
            self.recorder = self.manager.recorders["evaluation"]
            self.low = torch.as_tensor(self.env.action_space.low, device=self.base.device)
            self.high = torch.as_tensor(self.env.action_space.high, device=self.base.device)
            self.metadata.update(actor_compute_device=str(self.base.device), wrapper_chain=chain,
                packages=self.provenance.package_versions(), observer_source_sha256=self.h.OBSERVER_SHA,
                loader_source_sha256=digest(worker_path))
            self._save_metadata()
            self.trace = (self.out/"action_state_trace.jsonl").open("x", buffering=1)
            self.rollout = (self.out/"rollout.jsonl").open("x", buffering=1)
        except BaseException as error:
            self.close("error", error)
            raise

    def _save_metadata(self):
        self.h.save(self.out/"run_config.json", self.metadata)
        if self.manager is not None:
            self.manager.metadata = self.observer.plain(self.metadata)
            self.h.save(self.manager.path/"observer_metadata.json", self.manager.metadata)

    def _actors(self):
        return {name+"_pose_p_qwxyz": self.h.flat(actor.pose.raw_pose) for name, actor in
            (("wheel", self.base.wheel), ("hub", self.base.mount_hub), ("leg", self.base.mount_leg))} | {
            "wheel_linear_velocity_m_s": self.h.flat(self.base.wheel.linear_velocity),
            "wheel_angular_velocity_rad_s": self.h.flat(self.base.wheel.angular_velocity)}

    def _match_initial(self, observation, robot, actors):
        np = self.np
        comparisons = {}
        def pose(name, a, b):
            a, b = np.asarray(a, float), np.asarray(b, float)
            dot = abs(float(np.dot(a[3:]/np.linalg.norm(a[3:]), b[3:]/np.linalg.norm(b[3:]))))
            dp, angle = float(np.linalg.norm(a[:3]-b[:3])*1000), math.degrees(2*math.acos(min(1., dot)))
            comparisons[name] = dict(position_mm=dp, orientation_deg=angle, passed=dp <= .1 and angle <= .1)
        expected = self.np.asarray(self.reference_reset["poses_p_qwxyz"][0], float).reshape(3, 7)
        for i, name in enumerate(("wheel", "hub", "leg")):
            pose(name, actors[name+"_pose_p_qwxyz"], expected[i])
        reference_robot = self.reference_episode["reset_robot_state"]
        for name in ("robot_pose_p_qwxyz", "tcp_pose_p_qwxyz"):
            pose(name, robot[name], reference_robot[name])
        pose("observation", observation, self.reference_episode["reset_observation"])
        for key, unit in (("qpos", "rad"), ("qvel", "rad_s")):
            delta = float(np.max(np.abs(np.asarray(robot[key])-np.asarray(reference_robot[key]))))
            comparisons[key] = {"max_abs_difference_"+unit: delta, "passed": delta <= .001}
        result = dict(passed=all(c["passed"] for c in comparisons.values()), comparisons=comparisons,
            tolerances=dict(position_mm=.1, orientation_deg=.1, qpos_rad=.001, qvel_rad_s=.001),
            hidden_solver_state_match_claimed=False, reference_reset_sha256=digest(self.reference/"measurements/evaluation/resets.jsonl"))
        self.h.save(self.out/"initial_match.json", result)
        return result

    def _frame(self, info, robot, actors, action=None, window=None, term=False, trunc=False):
        f = dict(event="frame", episode=0, seed=0, step=self.control, done=self.control == 100,
            sim_time_s=self.control/20, source_physics_step=self.control*10, joint_positions=robot["qpos"],
            robot_pose_p_qwxyz=robot["robot_pose_p_qwxyz"], tcp_pose_p_qwxyz=robot["tcp_pose_p_qwxyz"],
            observation=self.h.flat(self.observation), action=action, native_terminated=term, native_truncated=trunc,
            native_success=bool(self.h.scalar(info["success"])), success=bool(self.h.scalar(info["success"])),
            is_grasped=bool(self.h.scalar(info["is_grasped"])), penetrating=bool(self.h.scalar(info["penetrating"])),
            hub_contact_force_N=None, leg_contact_force_N=None, hub_substep_peak_N=None, leg_substep_peak_N=None,
            tilt_deg=math.degrees(float(self.h.scalar(info["tilt"]))))
        f.update({key: actors[key] for key in ("wheel_pose_p_qwxyz", "hub_pose_p_qwxyz", "leg_pose_p_qwxyz")})
        for key in ("worst_hole_dist", "worst_align_dist", "worst_depth"):
            f[key+"_mm"] = 1000*float(self.h.scalar(info[key]))
        if window is not None:
            for pair, start in (("hub", 21), ("leg", 24)):
                forces = self.np.linalg.norm(window[:, start:start+3], axis=1)
                f[pair+"_contact_force_N"], f[pair+"_substep_peak_N"] = float(forces[-1]), float(forces.max())
        return f

    def reset(self):
        if self.did_reset or self.closed:
            raise RuntimeError("Reset is allowed exactly once")
        random.seed(0)
        self.np.random.seed(0)
        self.torch.manual_seed(0)
        options = self.h.nominal_reset_options(self.base)
        if options != self.reference_options:
            raise ValueError("Nominal reset layout differs from the reference")
        self.metadata["reset_override_options"] = options
        self._save_metadata()
        self.observation, info = self.env.reset(seed=0, options=options)
        semantics = self.provenance.build_semantics(self.base, self.env.observation_space.shape, self.env.action_space.shape,
            env_id=self.h.ENV_ID, control_mode="pd_ee_delta_pose", experiment_profile=self.config["args"].get("experiment_profile", "legacy"))
        if semantics != self.config["semantics"]:
            raise ValueError("Live full controller/physics/observation semantics differ from the native checkpoint")
        robot, actors = self.h.robot_state(self.base), self._actors()
        initial = self._match_initial(self.h.flat(self.observation), robot, actors)
        self.metadata.update(live_semantics=semantics, initial_match=initial)
        self._save_metadata()
        if not initial["passed"]:
            raise ValueError("Initial recorded mechanical state differs from the nominal reference; no control executed")
        self.did_reset = True
        self.episode = dict(seed=0, episode_id=0, controls_completed=0, native_success_once=False,
            native_success_at_end=None, native_terminated_once=False, stop_reason=None,
            reset_observation=self.h.flat(self.observation), reset_robot_state=robot, reset_actor_states=actors,
            reset_info=self.observer.plain(info))
        self.summary.update(status="running", episodes=[self.episode], initial_match=initial)
        frame = self._frame(info, robot, actors)
        self.rollout.write(json.dumps(self.metadata, allow_nan=False)+"\n")
        self.rollout.write(json.dumps(frame, allow_nan=False)+"\n")
        self.h.save(self.out/"evaluation_summary.json", self.summary)
        return frame

    def step(self, request_id):
        if self.closed or not self.did_reset or type(request_id) is not int or request_id != self.control+1 or request_id > 100:
            raise RuntimeError("Step request_id must be the next unused integer in 1..100")
        before, batches = self.h.flat(self.observation), self.recorder.batches
        with self.torch.no_grad():
            raw = self.network(self.observation)
            action = self.torch.clamp(raw, self.low, self.high)
        raw_values, action_values = self.h.flat(raw), self.h.flat(action)
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.recorder.batches-batches != 10:
            raise ValueError("A control did not record exactly ten physics samples")
        self.control, self.observation = request_id, observation
        self.summary.update(controls_completed=self.control, physics_samples=self.recorder.batches)
        term, trunc, success = bool(self.h.scalar(terminated)), bool(self.h.scalar(truncated)), bool(self.h.scalar(info["success"]))
        if trunc != (self.control == 100):
            raise ValueError("Unexpected native truncation timing")
        # Frozen e14 buffer is a 128-row ring; reading last ten rows also handles a control crossing a chunk flush.
        indices = self.torch.arange(self.recorder.batches-10, self.recorder.batches, device=self.base.device) % 128
        window = self.recorder.buffer[indices, 0].detach().cpu().numpy().astype(float, copy=True)
        if window.shape != (10, 27) or not self.np.isfinite(window).all():
            raise ValueError("Invalid owned physics snapshots")
        robot = self.h.robot_state(self.base)
        actors = {name+"_pose_p_qwxyz": window[-1, i*7:(i+1)*7].tolist() for i, name in enumerate(("wheel", "hub", "leg"))}
        self.episode.update(controls_completed=self.control, native_success_once=self.episode["native_success_once"] or success,
            native_success_at_end=success, native_terminated_once=self.episode["native_terminated_once"] or term,
            stop_reason="native_100_control_time_limit" if trunc else None)
        self.summary.update(controls_completed=self.control, physics_samples=self.recorder.batches, completed_episodes=int(trunc))
        record = dict(seed=0, episode_id=0, episode_control_step=self.control, control_id=self.control,
            observation_before=before, observation_after=self.h.flat(observation), raw_action=raw_values, action=action_values,
            native_reward=float(self.h.scalar(reward)), native_terminated=term, native_truncated=trunc, native_success=success,
            native_info={k: self.observer.plain(info[k]) for k in self.observer.INFO_KEYS if k in info}, robot_state_after=robot)
        self.trace.write(json.dumps(record, allow_nan=False)+"\n")
        frame = self._frame(info, robot, actors, action_values, window, term, trunc)
        self.rollout.write(json.dumps(frame, allow_nan=False)+"\n")
        if self.control % 10 == 0:
            self.h.save(self.out/"evaluation_summary.json", self.summary)
        return frame

    def close(self, status="complete", error=None):
        if self.closed:
            return self.summary
        self.closed = True
        errors = self.summary["errors"]
        if error is not None:
            errors.append(f"{type(error).__name__}: {error}")
        complete = status == "complete" and self.control == 100 and self.summary["completed_episodes"] == 1 and not errors
        final_status = "complete" if complete else "error" if errors or status == "error" else "incomplete"
        if self.env is not None:
            try:
                self.env.close()
            except BaseException as exc:
                errors.append(f"Environment close: {type(exc).__name__}: {exc}")
        for stream in (self.trace, self.rollout):
            if stream is not None:
                stream.close()
        verification = dict(passed=False, errors=[], expected_train_transitions=0, expected_eval_controls=100,
            expected_total_env_physics_samples=1000, roles={})
        if self.manager is not None:
            try:
                self.manager.finish(final_status, "; ".join(errors) if errors else None)
                if complete and not errors:
                    role = self.manager._verify_role("evaluation", 100)
                    verification["errors"].extend(role.pop("errors"))
                    verification["roles"]["evaluation"] = role
                    verification["passed"] = not verification["errors"]
                else:
                    verification["errors"].append("Planned paired execution was not completed successfully")
                errors.extend(verification["errors"])
                verification["passed"] = complete and not errors
                self.manager.verification = verification
                self.manager.finish("complete" if verification["passed"] else "error", "; ".join(errors) if errors else None)
            except BaseException as exc:
                errors.append(f"Observer finalization: {type(exc).__name__}: {exc}")
                verification["passed"] = False
        else:
            errors.append("Observer was not initialized")
        self.summary.update(status="complete" if verification["passed"] else "error" if status == "error" or error is not None else "incomplete",
            errors=errors, verification=verification, physics_samples=getattr(getattr(self, "recorder", None), "batches", 0))
        self.h.save(self.out/"evaluation_summary.json", self.summary)
        return self.summary

def respond(value):
    print(PREFIX+json.dumps(value, allow_nan=False, separators=(",", ":")), flush=True)
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--driver", choices=("direct", "ros"), required=True)
    args = parser.parse_args(argv)
    session = None
    try:
        with redirect_stdout(sys.stderr):
            session = Session(args.project_dir, args.reference_evaluation, args.output_dir, args.driver)
        respond(dict(ok=True, event="ready", metadata=session.metadata))
        for line in sys.stdin:
            request = json.loads(line)
            op = request.get("op")
            with redirect_stdout(sys.stderr):
                if op == "reset" and type(request.get("request_id")) is int and request["request_id"] == 0:
                    result = session.reset()
                elif op == "step":
                    result = session.step(request.get("request_id"))
                elif op == "close" and request.get("status", "complete") in ("complete", "interrupted", "error"):
                    result = session.close(request.get("status", "complete"))
                else:
                    raise ValueError("Invalid RPC operation/request_id/status")
            respond(dict(ok=True, result=result))
            if op == "close":
                return 0 if result["status"] == "complete" else 1
        with redirect_stdout(sys.stderr):
            result = session.close("interrupted")
        return 0 if result["status"] == "complete" else 1
    except BaseException as error:
        result = None
        if session is not None:
            with redirect_stdout(sys.stderr):
                result = session.close("error", error)
        respond(dict(ok=False, error=f"{type(error).__name__}: {error}", summary=result))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())

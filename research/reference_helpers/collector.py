"""One nominal-layout engineering diagnostic of the audited final Gripper PPO.

Only the mount reset layout is overridden. Keep the original model, controller,
reward, zero warmup and 100-control horizon. This is not randomized test data.
Run manually on Omega; analyze saved geometry separately after collection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import traceback
import uuid

CHECKPOINT_SHA = "cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf"
CONFIG_SHA = "ae75a9ffe6041b845557109c0181b0a131275263865a26a506829bfebd9e9615"
OBSERVER_SHA = "e14f1c01c5b26deb8b659d26b14ac793b7eac20ead1e20aa8c45db6350c16d0e"
STAGE = "post_training_nominal_layout_diagnostic"
ENV_ID = "KinovaWheelMountGripper-v1"
PLANNED_SEEDS = [0]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def emit(label, value):
    print(label, json.dumps(value, allow_nan=False, separators=(",", ":")), flush=True)


def load_module(name, path, expected_sha=None):
    path = Path(path)
    if expected_sha is not None and digest(path) != expected_sha:
        raise ValueError("Source SHA256 mismatch: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def audit_inputs(native_run, seeds):
    native_run = Path(native_run).resolve()
    if native_run.parent.name != "runs":
        raise ValueError("--native-run must be PROJECT/runs/BASELINE_RUN")
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in PLANNED_SEEDS for s in seeds):
        raise ValueError("This diagnostic requires the single seed 0")
    config_path, checkpoint = native_run / "run_config.json", native_run / "final_ckpt.pt"
    sidecar = native_run / "final_ckpt.pt.metadata.json"
    config, metadata = read(config_path), read(sidecar)
    if digest(config_path) != CONFIG_SHA or digest(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("This evaluator requires the audited final baseline config and checkpoint")
    if (metadata.get("schema_version") != 1 or metadata.get("format") != "raw_torch_state_dict"
            or metadata.get("checkpoint_sha256") != CHECKPOINT_SHA
            or metadata.get("run_config_sha256") != CONFIG_SHA
            or metadata.get("semantics") != config.get("semantics")
            or metadata.get("source") != config.get("source")):
        raise ValueError("Checkpoint sidecar does not bind the intended configuration")
    progress = metadata.get("progress", {})
    if (progress.get("global_step") != 1048576 or progress.get("completed_ppo_iterations") != 256
            or progress.get("reason") != "training_complete"):
        raise ValueError("Expected the completed 1,048,576-step / 256-update final checkpoint")
    args, kwargs = config["args"], dict(config["env_kwargs"])
    if (args.get("env_id") != ENV_ID or args.get("eval_partial_reset") is not False
            or args.get("num_eval_steps") != 100
            or config.get("env_spec", {}).get("max_episode_steps") != 100):
        raise ValueError("Expected native 100-step evaluation with ignored terminations")
    if set(kwargs) - {"obs_mode", "sim_backend", "render_backend", "render_mode", "control_mode"}:
        raise ValueError("Unexpected baseline env_kwargs; refusing hidden overrides")
    expected = {"obs_mode": "state", "control_mode": "pd_ee_delta_pose", "sim_backend": "physx_cuda"}
    if any(kwargs.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected observation/control/backend settings")
    kwargs["robot_uids"] = config["semantics"]["robot_uid"]
    project = native_run.parent.parent
    required = (
        "scripts/train_ppo.py", "scripts/training_provenance.py",
        "kinova_wheel/envs/wheel_mount_gripper.py",
        "kinova_wheel/robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85.py",
        "kinova_wheel/assets/robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85.urdf",
        "kinova_wheel/assets/custom/wheel_and_mount/wheel_disc.stl.coacd.ply",
        "kinova_wheel/assets/custom/wheel_and_mount/wheel_gripper.stl",
        "kinova_wheel/assets/custom/wheel_and_mount/wheel_mount_hub.stl",
        "kinova_wheel/assets/custom/wheel_and_mount/wheel_mount_leg.stl",
    )
    hashes = config["source"]["file_sha256"]
    changed = [p for p in required if not (project / p).is_file() or hashes.get(p) != digest(project / p)]
    if changed:
        raise ValueError("Live task/training sources differ from the baseline: " + ", ".join(changed))
    observer_path = project / "scripts/diagnostics/insertion_safety/validated/training_observer.py"
    if digest(observer_path) != OBSERVER_SHA:
        raise ValueError("Frozen physics observer SHA256 differs")
    return project, native_run, config, metadata, kwargs, observer_path


def scalar(value):
    if hasattr(value, "detach"):
        value = value.detach().reshape(-1).cpu().tolist()
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("Expected a single-environment scalar")
        value = value[0]
    if not isinstance(value, (int, float, bool)) or not math.isfinite(float(value)):
        raise ValueError("Invalid scalar measurement")
    return value


def flat(value):
    result = value.detach().reshape(-1).cpu().tolist()
    if not all(math.isfinite(v) for v in result):
        raise ValueError("Non-finite observation, action, or state")
    return result


def robot_state(base):
    return {"qpos": flat(base.agent.robot.get_qpos()), "qvel": flat(base.agent.robot.get_qvel()),
            "robot_pose_p_qwxyz": flat(base.agent.robot.pose.raw_pose),
            "tcp_pose_p_qwxyz": flat(base.agent.tcp.pose.raw_pose)}


def nominal_reset_options(base):
    """The mount_pose protocol uses the nominal seat origin, not hub actor origin."""
    return {"mount_pose": flat(base._nominal_seated.p[0]) + [0., 0., 0.]}


def collect(args):
    project, native_run, config, checkpoint_metadata, kwargs, observer_path = audit_inputs(args.native_run, args.seeds)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(project))
    import numpy as np
    import torch
    import gymnasium as gym
    import kinova_wheel  # Registers the unchanged task.

    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = config["args"].get("torch_deterministic", True)
    worker_path = project / "scripts/diagnostics/gripper_repro/gripper_worker.py"
    worker = load_module("final_eval_strict_worker", worker_path)
    observer = load_module("final_eval_frozen_observer", observer_path, OBSERVER_SHA)
    provenance_path = project / "scripts/training_provenance.py"
    provenance = load_module("final_eval_native_provenance", provenance_path)
    name = "gripper-nominal-final-policy-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:8]
    out = project / "runs" / name
    out.mkdir(exist_ok=False)
    (out / "source_run_config.json").write_bytes((native_run / "run_config.json").read_bytes())
    (out / "source_checkpoint.metadata.json").write_bytes((native_run / "final_ckpt.pt.metadata.json").read_bytes())
    declaration = {
        "schema_version": 1, "mode": "evaluation", "evaluation_stage": STAGE,
        "source_native_run": str(native_run), "source_run_config_sha256": CONFIG_SHA,
        "checkpoint": str(native_run / "final_ckpt.pt"), "checkpoint_sha256": CHECKPOINT_SHA,
        "checkpoint_progress": checkpoint_metadata["progress"], "seeds": args.seeds,
        "diagnostic_seeds": PLANNED_SEEDS, "expected_num_envs": {"evaluation": 1},
        "effective_env_kwargs": kwargs, "effective_ignore_terminations": True,
        "effective_reconfiguration_freq": config["args"]["eval_reconfiguration_freq"],
        "control_horizon": 100, "physics_steps_per_control": 10,
        "reset": "env.reset(seed=0, options=recorded nominal mount_pose); no warmup",
        "reset_mode": "nominal_layout", "distribution_shift": True,
        "evaluation_scope": "nominal_layout_engineering_diagnostic",
        "reference_randomized_evaluation": str(args.reference_evaluation.resolve()),
        "policy_execution": "Strict native actor weights; deterministic GPU mean; exact action-space clamp",
        "reward_changes": False, "extra_actor_observations": False, "force_limit_N": None,
        "force_note": "Net wheel-hub / wheel-leg actor-pair normal-contact forces; not local spoke sensing or a full wrench",
        "termination_note": "Ignore native terminations as in eval_partial_reset=False; stop at native 100-control truncation; no extra hold",
        "seed_note": "One nominal diagnostic; exclude from randomized seeds 0..19 statistics",
        "video_recorded": False, "collector_source_sha256": digest(Path(__file__)),
        "observer_source_sha256": OBSERVER_SHA, "loader_source_sha256": digest(worker_path),
        "source_snapshot_note": "source_run_config.json is the original training configuration; run_config.json declares this independent evaluation",
    }
    save(out / "run_config.json", declaration)
    source_dir = out / "sources"
    source_dir.mkdir()
    for source, name in ((Path(__file__), "collector.py"), (observer_path, "training_observer.py"),
                         (worker_path, "gripper_worker.py"), (provenance_path, "training_provenance.py")):
        (source_dir / name).write_bytes(source.read_bytes())
    manager = observer.ObserverManager(out, declaration)
    summary = {"status": "initializing", "evaluation_stage": STAGE, "checkpoint_sha256": CHECKPOINT_SHA,
               "source_run_config_sha256": CONFIG_SHA, "seeds": args.seeds, "run_dir": str(out),
               "completed_episodes": 0, "controls_completed": 0, "physics_samples": 0, "episodes": [], "errors": []}
    env = None
    emit("NOMINAL_POLICY_OUTPUT", {"run_dir": str(out), "seeds": args.seeds, "controls_per_seed": 100})
    save(out / "evaluation_summary.json", summary)
    try:
        env = gym.make(ENV_ID, num_envs=1,
                       reconfiguration_freq=config["args"]["eval_reconfiguration_freq"], **kwargs)
        base = env.unwrapped
        if torch.device(base.device).type != "cuda":
            raise ValueError("Final baseline inference must use the original GPU physics backend")
        chain, current = [], env
        while True:
            chain.append({"class": type(current).__module__ + "." + type(current).__name__,
                          "max_episode_steps": vars(current).get("_max_episode_steps")})
            if not isinstance(current, gym.Wrapper):
                break
            current = current.env
        limits = [r["max_episode_steps"] for r in chain if r["max_episode_steps"] is not None]
        if not limits or any(limit != 100 for limit in limits):
            raise ValueError("Native wrapper chain must enforce the original 100-control horizon")
        if (int(base.num_envs) != 1 or int(base.sim_freq) != 200 or int(base.control_freq) != 20
                or not math.isclose(float(base.scene.px.timestep), .005, abs_tol=1e-9)
                or tuple(env.observation_space.shape)[-1] != 7 or tuple(env.action_space.shape)[-1] != 7):
            raise ValueError("Live environment dimensions/frequencies differ from the audited task")
        live = {"source_file_sha256": {p: digest(project / p) for p in worker.NATIVE_SOURCE_PATHS},
                "sim_freq": 200, "control_freq": 20, "environment_action_scale": float(base._action_scale)}
        loaded = worker.PpoActor(torch, 7, 7, native_run / "final_ckpt.pt",
                                 native_run / "final_ckpt.pt.metadata.json", live)
        network = loaded.actor.to(base.device).eval()
        if not all(bool(torch.isfinite(p).all()) for p in network.parameters()):
            raise ValueError("Non-finite actor weights")
        env = manager.wrap_env(env, "evaluation")
        low = torch.as_tensor(env.action_space.low, device=base.device)
        high = torch.as_tensor(env.action_space.high, device=base.device)
        with (out / "action_state_trace.jsonl").open("x", buffering=1) as trace:
            for episode_id, seed in enumerate(args.seeds):
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                reset_options = nominal_reset_options(base)
                declaration["reset_override_options"] = reset_options
                save(out / "run_config.json", declaration)
                emit("NOMINAL_LAYOUT", reset_options)
                observation, reset_info = env.reset(seed=seed, options=reset_options)
                semantics = provenance.build_semantics(base, env.observation_space.shape, env.action_space.shape,
                    env_id=ENV_ID, control_mode="pd_ee_delta_pose",
                    experiment_profile=config["args"].get("experiment_profile", "legacy"))
                if semantics != config["semantics"]:
                    raise ValueError("Full live controller/physics/observation semantics differ from the checkpoint")
                ep = {"seed": seed, "episode_id": episode_id, "controls_completed": 0,
                      "native_success_once": False, "native_success_at_end": None,
                      "native_terminated_once": False, "stop_reason": None,
                      "reset_observation": flat(observation), "reset_robot_state": robot_state(base),
                      "reset_info": observer.plain(reset_info)}
                summary["episodes"].append(ep)
                if episode_id == 0:
                    declaration.update(actor_compute_device=str(base.device), wrapper_chain=chain,
                                       live_semantics=semantics, packages=provenance.package_versions())
                    save(out / "run_config.json", declaration)
                    manager.metadata = observer.plain(declaration)
                    save(manager.path / "observer_metadata.json", manager.metadata)
                emit("NOMINAL_POLICY_RESET", {"seed": seed, "episode_id": episode_id,
                                          "observation": ep["reset_observation"]})
                for control in range(1, 101):
                    before = flat(observation)
                    with torch.no_grad():
                        raw_action = network(observation)
                        action = torch.clamp(raw_action, low, high)
                    raw_values, action_values = flat(raw_action), flat(action)
                    observation, reward, terminated, truncated, info = env.step(action)
                    success, term, trunc = bool(scalar(info["success"])), bool(scalar(terminated)), bool(scalar(truncated))
                    ep.update(controls_completed=control, native_success_once=ep["native_success_once"] or success,
                              native_success_at_end=success, native_terminated_once=ep["native_terminated_once"] or term)
                    summary["controls_completed"] += 1
                    summary["physics_samples"] += 10
                    record = {"seed": seed, "episode_id": episode_id, "episode_control_step": control,
                              "control_id": summary["controls_completed"], "observation_before": before,
                              "observation_after": flat(observation), "raw_action": raw_values, "action": action_values,
                              "native_reward": float(scalar(reward)), "native_terminated": term,
                              "native_truncated": trunc, "native_success": success,
                              "native_info": {k: observer.plain(info[k]) for k in observer.INFO_KEYS if k in info},
                              "robot_state_after": robot_state(base)}
                    trace.write(json.dumps(record, allow_nan=False) + "\n")
                    if control == 1 or control % 20 == 0:
                        emit("NOMINAL_POLICY_CONTROL", {"seed": seed, "control": control, "success": success,
                            "depth_mm": float(scalar(info["worst_depth"]))*1000,
                            "align_mm": float(scalar(info["worst_align_dist"]))*1000})
                    if trunc:
                        if control != 100:
                            raise ValueError("Native horizon truncated before 100 controls")
                        ep["stop_reason"] = "native_100_control_time_limit"
                        summary["completed_episodes"] += 1
                        break
                if ep["stop_reason"] is None:
                    raise ValueError("Missing native truncation at control 100")
                emit("NOMINAL_POLICY_EPISODE", ep)
                save(out / "evaluation_summary.json", summary)
        summary["status"] = "complete"
    except BaseException as error:
        summary["status"] = "error"
        summary["errors"].append(f"{type(error).__name__}: {error}")
        traceback.print_exc()
    finally:
        if env is not None:
            try:
                env.close()
            except BaseException as error:
                summary["status"] = "error"
                summary["errors"].append(f"Close: {type(error).__name__}: {error}")
        try:
            manager.finish(summary["status"], "; ".join(summary["errors"]) if summary["errors"] else None)
        except Exception as error:
            summary["status"] = "error"
            summary["errors"].append(f"Observer finalization: {type(error).__name__}: {error}")
        errors, verification_role = list(summary["errors"]), None
        try:
            verification_role = manager._verify_role("evaluation", len(args.seeds)*100)
            errors.extend(verification_role.pop("errors"))
        except Exception as error:
            errors.append(f"Coverage verification: {type(error).__name__}: {error}")
        manager.verification = {"passed": not errors, "errors": errors,
            "expected_train_transitions": 0, "expected_eval_controls": len(args.seeds)*100,
            "expected_total_env_physics_samples": len(args.seeds)*1000,
            "roles": {"evaluation": verification_role} if verification_role is not None else {}}
        try:
            manager.finish("complete" if not errors else "error", "; ".join(errors) if errors else None)
        except Exception as error:
            errors.append(f"Observer summary: {type(error).__name__}: {error}")
            manager.verification["passed"] = False
        summary["verification"] = manager.verification
        summary["errors"] = errors
        if errors:
            summary["status"] = "error"
        try:
            save(out / "evaluation_summary.json", summary)
        except Exception as error:
            summary["status"] = "error"
            errors.append(f"Evaluation summary: {type(error).__name__}: {error}")
        emit("NOMINAL_POLICY_EVALUATION_SUMMARY", summary)
    return 0 if summary["status"] == "complete" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-evaluation", type=Path, required=True,
                        help="Completed audited randomized seed-0 final evaluation")
    args = parser.parse_args(argv)
    ref = args.reference_evaluation.resolve()
    if ref.parent.name != "runs":
        raise ValueError("Reference must be PROJECT/runs/COMPLETED_FINAL_EVAL")
    declaration, result = read(ref / "run_config.json"), read(ref / "evaluation_summary.json")
    if (declaration.get("evaluation_stage") != "post_training_final_checkpoint"
            or declaration.get("checkpoint_sha256") != CHECKPOINT_SHA
            or declaration.get("source_run_config_sha256") != CONFIG_SHA
            or result.get("status") != "complete" or result.get("errors")
            or result.get("seeds") != [0] or result.get("completed_episodes") != 1
            or result.get("verification", {}).get("passed") is not True
            or digest(ref / "source_run_config.json") != CONFIG_SHA):
        raise ValueError("Expected the verified randomized seed-0 final-model reference")
    args.native_run = declaration["source_native_run"]
    if Path(args.native_run).resolve().parent.parent != ref.parent.parent:
        raise ValueError("Reference evaluation and baseline must belong to the same project")
    args.seeds = [0]
    return collect(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        emit("NOMINAL_POLICY_ERROR", {"error": f"{type(error).__name__}: {error}"})
        raise SystemExit(1)

"""Run one nominal frozen-PPO diagnostic with original or wheel-adjusted input."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


WORKER_SHA256 = "481bff5b61d549ddd78bb26259dad4740a6da4c21e019e35c05f5914d15ac1ed"


def load_worker(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != WORKER_SHA256:
        raise ValueError(f"Unexpected nominal worker version: {path}")
    spec = importlib.util.spec_from_file_location("nominal_worker", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


def run(args):
    sys.dont_write_bytecode = True
    project = args.project_dir.resolve()
    worker_path = project / "scripts/diagnostics/insertion_safety/paired_nominal_worker.py"
    worker = load_worker(worker_path)
    session = worker.Session(project, args.reference_evaluation, args.output_dir, "direct")
    use_wheel = args.mode == "wheel-pose"
    run_info = {
        "evaluation_stage": "post_training_wheel_pose_observation_diagnostic",
        "protocol": "One nominal seed-zero rollout with a frozen PPO actor and 100 controls",
        "actor_input_mode": args.mode,
        "actor_input_dimension": 7,
        "privileged_wheel_pose_used": use_wheel,
        "extra_actor_observations": use_wheel,
    }
    frames = []
    try:
        session.metadata.update(run_info)
        session.metadata["controller"] = f"frozen_ppo_{args.mode}"
        session.summary.update(run_info)
        source = session.out / "sources" / Path(__file__).name
        source.write_bytes(Path(__file__).read_bytes())

        session.reset()
        base = session.base
        initial_wheel_to_tcp = base.wheel.pose.inv() * base.agent.tcp.pose if use_wheel else None
        initial_wheel_z = float(session.h.scalar((base._seated_inv * base.wheel.pose).p[..., 2]))

        with (session.out / "actor_inputs.jsonl").open("x") as log:
            def record_actor_input(_module, inputs):
                (original,) = inputs
                actor_input = original
                if use_wheel:
                    effective_tcp = base.wheel.pose * initial_wheel_to_tcp
                    actor_input = (base._seated_inv * effective_tcp).raw_pose
                    actor_input = actor_input.to(original)
                    if actor_input.shape != original.shape or not bool(actor_input.isfinite().all()):
                        raise ValueError("Invalid wheel-adjusted actor input")
                    if session.control == 0:
                        if not session.torch.allclose(actor_input, original, rtol=0, atol=2e-6):
                            raise ValueError("Wheel-adjusted input does not match the native input at reset")
                        actor_input = original
                log.write(json.dumps({
                    "control": session.control + 1,
                    "environment_observation": session.h.flat(original),
                    "actor_input": session.h.flat(actor_input),
                }, allow_nan=False) + "\n")
                return (actor_input,)

            hook = session.network.register_forward_pre_hook(record_actor_input)
            try:
                for control in range(1, 101):
                    frame = session.step(control)
                    wheel_z = float(session.h.scalar((base._seated_inv * base.wheel.pose).p[..., 2]))
                    frames.append({**frame, "wheel_axial_advance_mm": 1000 * (initial_wheel_z - wheel_z)})
            finally:
                hook.remove()
    except BaseException as error:
        session.close("error", error)
        raise

    summary = session.close("complete")
    if summary["status"] != "complete" or not summary["verification"]["passed"]:
        raise RuntimeError(f"Recording checks failed: {summary['errors']}")

    first_force = next((r for r in frames if r["hub_substep_peak_N"] > 0.0), None)
    first_success = next((r for r in frames if r["native_success"]), None)
    last_before_force = first_force["step"] - 1 if first_force else len(frames)
    selected_steps = sorted({40, 45, 100} | ({last_before_force} if last_before_force else set()))
    result = {
        "actor_input_mode": args.mode,
        "checkpoint_sha256": session.metadata["checkpoint_sha256"],
        "first_nonzero_hub_force_control": first_force["step"] if first_force else None,
        "last_control_before_nonzero_hub_force": last_before_force or None,
        "peak_hub_force_N": max(r["hub_substep_peak_N"] for r in frames),
        "first_native_success_control": first_success["step"] if first_success else None,
        "controls": [
            {key: frames[step - 1][key] for key in (
                "step", "worst_align_dist_mm", "worst_depth_mm", "wheel_axial_advance_mm", "native_success"
            )}
            for step in selected_steps
        ],
        "output_dir": str(session.out),
    }
    (session.out / "wheel_pose_probe_result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("WHEEL_POSE_PROBE " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("baseline", "wheel-pose"), required=True)
    run(parser.parse_args())

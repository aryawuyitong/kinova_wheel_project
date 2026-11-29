"""Check whether the fixed-wheel ManiSkill scene permits a controlled insertion.

This is a diagnostic controller, not a learned policy or a source of expert
demonstrations. It uses the simulator's true seated pose on purpose. Run it on
the lab GPU after installing this repository and the shared ManiSkill fork.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch

import kinova_wheel  # noqa: F401 - registers the environment and robot
from kinova_wheel.envs.wheel_mount_fixed import (
    WHEEL_IN_TCP,
    KinovaWheelMountFixedEnv,
)
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry import rotation_conversions as rc
from mani_skill.utils.structs import Pose
from mani_skill.utils.wrappers.record import RecordEpisode


def scalar(value: torch.Tensor) -> float:
    return float(value.detach().reshape(-1)[0].cpu())


def commanded_action(env: KinovaWheelMountFixedEnv, target_tcp: Pose, limit: float) -> torch.Tensor:
    """A bounded Cartesian P controller for the task's delta-pose action mode."""
    current = env.agent.tcp.pose
    root = env.agent.robot.root.pose
    root_inv_q = rc.quaternion_invert(root.q)

    position_error = rc.quaternion_apply(root_inv_q, target_tcp.p - current.p)
    current_root_q = rc.quaternion_multiply(root_inv_q, current.q)
    target_root_q = rc.quaternion_multiply(root_inv_q, target_tcp.q)
    rotation_error = rc.quaternion_to_axis_angle(
        rc.quaternion_multiply(target_root_q, rc.quaternion_invert(current_root_q))
    )

    # The environment scales each action by 0.1. The robot controller then
    # maps a unit normalized command to 0.1 m or -0.1 rad in its root frame.
    per_unit = env._action_scale * env.agent.ee_step_bound
    translation = (position_error / per_unit).clamp(-limit, limit)
    rotation = (-rotation_error / per_unit).clamp(-limit, limit)
    return torch.cat((translation, rotation), dim=-1).detach()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sim-backend", default="physx_cuda")
    parser.add_argument("--align-steps", type=int, default=30)
    parser.add_argument("--insert-steps", type=int, default=120)
    parser.add_argument("--hold-steps", type=int, default=50)
    parser.add_argument("--action-limit", type=float, default=0.4)
    parser.add_argument("--final-backoff-mm", type=float, default=0.0)
    parser.add_argument(
        "--target-lateral-mm", type=float, default=0.0,
        help="Offset the commanded wheel target along seated-frame +X (mm).",
    )
    parser.add_argument(
        "--stop-at-force-N", type=float,
        help="End the diagnostic after recording a wheel-mount force above this value.",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.sim_backend != "physx_cuda":
        parser.error("This check is intended for the lab's PhysX CUDA setup.")
    if min(args.align_steps, args.insert_steps, args.hold_steps) < 1:
        parser.error("All phase lengths must be positive.")
    if not 0 < args.action_limit <= 1:
        parser.error("--action-limit must be in (0, 1].")
    if not 0 <= args.final_backoff_mm < KinovaWheelMountFixedEnv._start_backoff * 1000:
        parser.error("--final-backoff-mm must be between 0 and the start backoff")
    if abs(args.target_lateral_mm) > 5:
        parser.error("--target-lateral-mm must be between -5 and 5")
    if args.stop_at_force_N is not None and args.stop_at_force_N <= 0:
        parser.error("--stop-at-force-N must be positive")
    total_steps = args.align_steps + args.insert_steps + args.hold_steps
    if total_steps > 200:
        parser.error("The environment episode limit is 200 steps.")

    output_dir = args.output_dir or Path("runs") / (
        "fixed-insertion-check-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    # Process-local overrides: the installed environment and PPO training
    # settings are untouched. Remove both mount randomization and observation
    # bias so this run answers the reachability/geometry question first.
    KinovaWheelMountFixedEnv._mount_xy_range = 0.0
    KinovaWheelMountFixedEnv._mount_yaw_range = 0.0
    KinovaWheelMountFixedEnv._percept_xy_bias = 0.0
    KinovaWheelMountFixedEnv._percept_yaw_bias = 0.0
    KinovaWheelMountFixedEnv._percept_clock_bias = 0.0

    env = gym.make(
        "KinovaWheelMountFixed-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_ee_delta_pose",
        sim_backend=args.sim_backend,
        render_backend="gpu",
        render_mode="rgb_array",
    )
    env = RecordEpisode(
        env,
        output_dir=str(output_dir),
        save_trajectory=True,
        trajectory_name="trajectory",
        save_video=True,
        max_steps_per_video=total_steps,
        record_env_state=False,
        video_fps=30,
        source_type="scripted",
        source_desc="Deterministic fixed-mount Cartesian insertion diagnostic",
    )

    rows: list[dict] = []
    contact_error = None
    stop_reason = "completed"
    try:
        env.reset(seed=args.seed)
        base: KinovaWheelMountFixedEnv = env.unwrapped
        wheel_link = sapien_utils.get_obj_by_name(
            base.agent.robot.get_links(), "wheel_link"
        )
        if wheel_link is None:
            raise RuntimeError("The wheel_link collision body was not found")

        seat = base.seated_pose
        axis = rc.quaternion_to_matrix(seat.q)[:, :, 2]
        backoff = base._start_backoff
        final_backoff = args.final_backoff_mm / 1000
        lateral_local = torch.tensor(
            [[args.target_lateral_mm / 1000, 0.0, 0.0]],
            dtype=seat.p.dtype, device=seat.p.device,
        )
        lateral_world = rc.quaternion_apply(seat.q, lateral_local)

        def record(step: int, phase: str, target_backoff: float) -> None:
            nonlocal contact_error
            info = base.evaluate()
            axial = base.hole_errors()[..., 2].abs().max(dim=1).values
            force = None
            if contact_error is None:
                try:
                    force_vector = base.scene.get_pairwise_contact_forces(
                        wheel_link, base.mount
                    )
                    force = scalar(torch.linalg.vector_norm(force_vector, dim=-1).max())
                except Exception as exc:
                    contact_error = f"{type(exc).__name__}: {exc}"
            rows.append(
                dict(
                    step=step,
                    phase=phase,
                    target_backoff_mm=target_backoff * 1000,
                    align_mm=scalar(info["worst_align_dist"]) * 1000,
                    axial_mm=scalar(axial) * 1000,
                    hole_mm=scalar(info["worst_hole_dist"]) * 1000,
                    success=int(bool(info["success"][0].item())),
                    contact_force_N=force,
                )
            )

        record(0, "reset", backoff)
        for step in range(total_steps):
            if step < args.align_steps:
                phase = "align"
                target_backoff = backoff
            elif step < args.align_steps + args.insert_steps:
                phase = "insert"
                insertion_step = step - args.align_steps + 1
                target_backoff = backoff + (final_backoff - backoff) * (
                    insertion_step / args.insert_steps
                )
            else:
                phase = "hold"
                target_backoff = final_backoff

            desired_wheel = Pose.create_from_pq(
                p=seat.p + axis * target_backoff + lateral_world, q=seat.q
            )
            target_tcp = desired_wheel * WHEEL_IN_TCP.inv()
            action = commanded_action(base, target_tcp, args.action_limit)
            _, _, _terminated, truncated, _ = env.step(action)
            record(step + 1, phase, target_backoff)
            if step == 0 or (step + 1) % 20 == 0 or bool(rows[-1]["success"]):
                row = rows[-1]
                print(
                    f"step={step + 1:3d} phase={phase:6s} "
                    f"align={row['align_mm']:7.2f} mm "
                    f"axial={row['axial_mm']:7.2f} mm "
                    f"hole={row['hole_mm']:7.2f} mm "
                    f"success={row['success']} contact={row['contact_force_N']}",
                    flush=True,
                )
            # ManiSkill reports termination as soon as the 5 mm geometric
            # success threshold is crossed. Continue this diagnostic run to
            # the fully seated target, then hold it; no reset is performed.
            # This HDF5 is diagnostic and is not an offline training demo.
            if bool(torch.as_tensor(truncated).any().item()):
                stop_reason = "episode_truncated"
                break
            if args.stop_at_force_N is not None and contact_error is not None:
                stop_reason = "contact_measurement_unavailable"
                break
            if (
                args.stop_at_force_N is not None
                and rows[-1]["contact_force_N"] is not None
                and rows[-1]["contact_force_N"] >= args.stop_at_force_N
            ):
                stop_reason = "wheel_mount_force_threshold"
                break
    finally:
        env.close()  # flush the MP4 and HDF5 even if the control loop fails
        if rows:
            with (output_dir / "metrics.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            summary = dict(
                seed=args.seed,
                final_backoff_mm=args.final_backoff_mm,
                target_lateral_mm=args.target_lateral_mm,
                stop_at_force_N=args.stop_at_force_N,
                stop_reason=stop_reason,
                steps=len(rows) - 1,
                success_ever=any(row["success"] for row in rows),
                first_success_step=next(
                    (row["step"] for row in rows if row["success"]), None
                ),
                success_at_end=bool(rows[-1]["success"]),
                min_align_mm=min(row["align_mm"] for row in rows),
                min_hole_mm=min(row["hole_mm"] for row in rows),
                final_align_mm=rows[-1]["align_mm"],
                final_axial_mm=rows[-1]["axial_mm"],
                final_hole_mm=rows[-1]["hole_mm"],
                first_contact_step=next(
                    (row["step"] for row in rows if (row["contact_force_N"] or 0) > 0),
                    None,
                ),
                max_contact_force_N=max(
                    (row["contact_force_N"] or 0.0) for row in rows
                ),
                contact_error=contact_error,
                output_dir=str(output_dir),
            )
            (output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

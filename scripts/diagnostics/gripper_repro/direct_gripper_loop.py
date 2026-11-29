"""Run the gripper ManiSkill worker directly, without a ROS process.

The worker writes metadata.json, rollout.jsonl, and summary.json. This driver
uses the same JSON RPC calls, seed sequence, controller, and horizon as
ros_gripper_loop.py, allowing a paired trajectory comparison.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ros_gripper_loop import Worker


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-python", required=True, type=Path)
    parser.add_argument("--project-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--controller", choices=("zero", "scripted_insert", "policy"),
                        default="policy")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-manifest", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)
    if not args.sim_python.is_file() or not args.project_dir.is_dir():
        parser.error("Simulation Python or project directory does not exist")
    if args.output_dir.exists():
        parser.error("Output directory already exists; use a fresh name")
    if args.num_episodes < 1 or not 1 <= args.max_steps <= 100:
        parser.error("Episode count must be positive and horizon must be in [1, 100]")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Timeout must be positive and finite")
    if args.controller == "policy":
        if (args.checkpoint is None or not args.checkpoint.is_file() or
                args.checkpoint_manifest is None or not args.checkpoint_manifest.is_file()):
            parser.error("Policy requires a checkpoint and its provenance manifest")
    elif args.checkpoint is not None or args.checkpoint_manifest is not None:
        parser.error("Checkpoint arguments require --controller policy")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    return args


def run(worker, *, seed: int, num_episodes: int, max_steps: int):
    """Return final frames; trust the worker's early termination flag."""
    finals = []
    for episode in range(num_episodes):
        frame = worker.call("reset", seed=seed + episode, episode=episode)
        if frame["step"] != 0 or frame["seed"] != seed + episode:
            raise RuntimeError("Worker reset returned an unexpected seed or step")
        while not frame["done"]:
            frame = worker.call("step")
            if frame["step"] > max_steps:
                raise RuntimeError("Worker exceeded the requested horizon")
        finals.append(frame)
        print(json.dumps({
            "episode": episode, "seed": frame["seed"], "steps": frame["step"],
            "stop_reason": frame.get("stop_reason"), "success_at_end": frame["success"],
            "is_grasped_at_end": frame["is_grasped"],
            "hub_contact_force_N_at_end": frame["hub_contact_force_N"],
            "leg_contact_force_N_at_end": frame["leg_contact_force_N"],
        }, allow_nan=False), flush=True)
    return finals


def main(argv=None):
    args = parse_args(argv)
    worker = Worker(args)
    status = "error"
    try:
        run(worker, seed=args.seed, num_episodes=args.num_episodes,
            max_steps=args.max_steps)
        status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        worker.close(status)


if __name__ == "__main__":
    main()

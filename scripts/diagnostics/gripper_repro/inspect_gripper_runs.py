"""Summarize gripper ROS or direct ManiSkill rollout results.

The worker reports wheel-hub and wheel-leg *actor-pair* contact. These metrics
cannot identify which wheel surface touched the hub.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def inspect_run(directory: Path):
    path = directory / "summary.json"
    if not path.is_file():
        raise ValueError(f"Summary file does not exist: {path}")
    summary = json.loads(path.read_text())
    if not isinstance(summary, dict) or not isinstance(summary.get("episodes"), list):
        raise ValueError("Summary has no episode list")
    metadata = summary.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Summary has no metadata")
    episodes = []
    for episode in summary["episodes"]:
        if not isinstance(episode, dict) or not episode.get("done"):
            raise ValueError("Summary contains an incomplete episode")
        episodes.append({
            "episode": episode["episode"], "seed": episode["seed"],
            "steps": episode["step"], "stop_reason": episode.get("stop_reason"),
            "success_ever": bool(episode["success_ever"]),
            "success_at_end": bool(episode["success_at_end"]),
            "is_grasped_at_end": bool(episode["is_grasped_at_end"]),
            "first_hub_actor_contact_step": episode.get("first_hub_contact_step"),
            "first_leg_actor_contact_step": episode.get("first_leg_contact_step"),
            "peak_hub_actor_pair_force_N": episode["peak_hub_force_N"],
            "peak_leg_actor_pair_force_N": episode["peak_leg_force_N"],
        })
    return {
        "run_dir": str(directory),
        "status": summary.get("status"),
        "environment": metadata.get("environment"),
        "controller": metadata.get("controller"),
        "checkpoint_sha256": metadata.get("checkpoint_sha256"),
        "contact_epsilon_N": metadata.get("contact_epsilon_N"),
        "completed_episodes": len(episodes),
        "success_ever_count": sum(item["success_ever"] for item in episodes),
        "hub_actor_contact_count": sum(item["first_hub_actor_contact_step"] is not None
                                       for item in episodes),
        "leg_actor_contact_count": sum(item["first_leg_actor_contact_step"] is not None
                                       for item in episodes),
        "grasp_retained_count": sum(item["is_grasped_at_end"] for item in episodes),
        "episodes": episodes,
        "interpretation": "Actor-pair contact does not prove wheel-spoke-to-hub collision.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(inspect_run(args.run_dir), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

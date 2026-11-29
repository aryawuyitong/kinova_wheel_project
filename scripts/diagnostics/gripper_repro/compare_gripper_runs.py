"""Compare seed-matched direct and ROS gripper rollouts frame by frame.

This checks provenance, actions, observations, joint state, and actor poses.
Actor-pair contact forces are reported separately because their magnitude does
not identify a wheel spoke or a collision surface.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


PROVENANCE_KEYS = (
    "environment", "robot_uid", "controller", "observation_mode",
    "observation_dim", "observation_semantics", "action_dim", "action_semantics",
    "control_mode", "control_freq", "sim_freq", "sim_backend",
    "environment_source_sha256", "robot_urdf_sha256", "checkpoint_sha256",
    "checkpoint_provenance", "maniskill_commit", "packages", "episode_limit",
)
POSE_KEYS = (
    "robot_pose_p_qwxyz", "wheel_pose_p_qwxyz", "hub_pose_p_qwxyz",
    "leg_pose_p_qwxyz",
)


def load_run(directory: Path, seed: int):
    path = directory / "rollout.jsonl"
    if not path.is_file():
        raise ValueError(f"Rollout file does not exist: {path}")
    metadata = None
    frames = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if record.get("event") == "metadata":
                if metadata is not None:
                    raise ValueError(f"Duplicate metadata record in {path}")
                metadata = record
            elif record.get("event") == "frame" and record.get("seed") == seed:
                frames.append(record)
    if metadata is None or not frames:
        raise ValueError(f"Metadata or seed {seed} frames missing from {path}")
    frames.sort(key=lambda frame: frame["step"])
    if [frame["step"] for frame in frames] != list(range(len(frames))):
        raise ValueError(f"Seed {seed} must have exactly one contiguous sequence from step 0")
    return metadata, frames


def max_abs_difference(left, right):
    if len(left) != len(right):
        raise ValueError("Compared vectors have different lengths")
    return max((abs(float(a) - float(b)) for a, b in zip(left, right)), default=0.0)


def pose_difference(left, right):
    if len(left) != 7 or len(right) != 7:
        raise ValueError("Expected position plus qwxyz quaternion")
    position_mm = 1000 * math.dist(left[:3], right[:3])
    qa, qb = left[3:], right[3:]
    norm = math.sqrt(sum(x * x for x in qa) * sum(x * x for x in qb))
    if norm == 0:
        raise ValueError("Pose quaternion has zero norm")
    cosine = min(1.0, abs(sum(a * b for a, b in zip(qa, qb)) / norm))
    rotation_deg = math.degrees(2 * math.acos(cosine))
    return position_mm, rotation_deg


def force_difference(left, right, name):
    a, b = left.get(name), right.get(name)
    return None if a is None or b is None else abs(float(a) - float(b))


def compare(reference, candidate, seed, max_step, tolerances):
    ref_metadata, ref_frames = load_run(reference, seed)
    cand_metadata, cand_frames = load_run(candidate, seed)
    mismatches = [key for key in PROVENANCE_KEYS
                  if ref_metadata.get(key) != cand_metadata.get(key)]
    if max_step is not None:
        ref_frames = [frame for frame in ref_frames if frame["step"] <= max_step]
        cand_frames = [frame for frame in cand_frames if frame["step"] <= max_step]
    common = min(len(ref_frames), len(cand_frames))
    maxima = {
        "position_mm": 0.0, "rotation_deg": 0.0,
        "joint_rad": 0.0, "observation": 0.0, "action": 0.0,
    }
    force_maxima = {"hub_contact_force_N": 0.0, "leg_contact_force_N": 0.0}
    unequal_flags = []
    first_divergent_step = None
    for index in range(common):
        left, right = ref_frames[index], cand_frames[index]
        if left["step"] != right["step"]:
            raise ValueError("Internal step alignment failed")
        step = left["step"]
        position_mm = rotation_deg = 0.0
        for key in POSE_KEYS:
            pos, rot = pose_difference(left[key], right[key])
            position_mm = max(position_mm, pos)
            rotation_deg = max(rotation_deg, rot)
        joints = max_abs_difference(left["joint_positions"], right["joint_positions"])
        observation = max_abs_difference(left["observation"], right["observation"])
        if (left["action"] is None) != (right["action"] is None):
            action = math.inf
        elif left["action"] is None:
            action = 0.0
        else:
            action = max_abs_difference(left["action"], right["action"])
        for key, value in (("position_mm", position_mm), ("rotation_deg", rotation_deg),
                           ("joint_rad", joints), ("observation", observation),
                           ("action", action)):
            maxima[key] = max(maxima[key], value)
        for key in force_maxima:
            difference = force_difference(left, right, key)
            if difference is not None:
                force_maxima[key] = max(force_maxima[key], difference)
        flags = ("success", "is_grasped", "penetrating", "done", "stop_reason")
        different = [flag for flag in flags if left.get(flag) != right.get(flag)]
        if different:
            unequal_flags.append({"step": step, "fields": different})
        if first_divergent_step is None and (different or any(
                value > tolerances[key] for key, value in (
                    ("position_mm", position_mm), ("rotation_deg", rotation_deg),
                    ("joint_rad", joints), ("observation", observation),
                    ("action", action)))):
            first_divergent_step = step
    if first_divergent_step is None and len(ref_frames) != len(cand_frames):
        first_divergent_step = common
    matches = not mismatches and first_divergent_step is None
    return {
        "seed": seed,
        "reference": str(reference), "candidate": str(candidate),
        "reference_frames": len(ref_frames), "candidate_frames": len(cand_frames),
        "steps_compared": common, "provenance_mismatches": mismatches,
        "max_differences": maxima,
        "max_actor_pair_force_differences_N": force_maxima,
        "state_flag_mismatches": unequal_flags[:10],
        "first_divergent_step": first_divergent_step,
        "prefix_matches_within_tolerance": matches,
        "tolerances": tolerances,
        "note": "Actor-pair force does not identify wheel-spoke-to-hub contact. "
                "Force magnitudes are reported but are not part of the trajectory match gate.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--max-step", type=int)
    parser.add_argument("--position-tolerance-mm", type=float, default=0.01)
    parser.add_argument("--rotation-tolerance-deg", type=float, default=0.01)
    parser.add_argument("--joint-tolerance-rad", type=float, default=1e-5)
    parser.add_argument("--value-tolerance", type=float, default=1e-5)
    args = parser.parse_args(argv)
    tolerances = {
        "position_mm": args.position_tolerance_mm,
        "rotation_deg": args.rotation_tolerance_deg,
        "joint_rad": args.joint_tolerance_rad,
        "observation": args.value_tolerance,
        "action": args.value_tolerance,
    }
    if any(not math.isfinite(value) or value < 0 for value in tolerances.values()):
        parser.error("Tolerances must be finite and nonnegative")
    if args.max_step is not None and args.max_step < 0:
        parser.error("--max-step must be nonnegative")
    report = compare(args.reference, args.candidate, args.seed, args.max_step,
                     tolerances)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["prefix_matches_within_tolerance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

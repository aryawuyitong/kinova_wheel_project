"""Check whether a new diagnostic replay follows an existing recorded prefix."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_run(path):
    metadata = None
    frames = {}
    with (Path(path) / "rollout.jsonl").open() as stream:
        for line in stream:
            value = json.loads(line)
            if value["event"] == "metadata":
                metadata = value
            elif value["event"] == "frame":
                frames[(value["seed"], value["step"])] = value
    if metadata is None or not frames:
        raise ValueError(f"Missing metadata or frames: {path}")
    return metadata, frames


def compare(reference, candidate, seed, max_step, position_tolerance_mm, action_tolerance):
    if (max_step < 1 or not all(math.isfinite(value) and value > 0
                               for value in (position_tolerance_mm, action_tolerance))):
        raise ValueError("Use positive finite tolerances and at least one action step")
    old_meta, old = load_run(reference)
    new_meta, new = load_run(candidate)
    for name in ("environment", "checkpoint_sha256", "action_mode", "control_mode"):
        if old_meta.get(name) != new_meta.get(name):
            raise ValueError(f"Different {name}; this is not a replay of the same experiment")
    maxima = {"wheel_position_difference_mm": 0.0, "mount_position_difference_mm": 0.0,
              "wheel_rotation_difference_deg": 0.0, "mount_rotation_difference_deg": 0.0,
              "perceived_target_position_difference_mm": 0.0,
              "perceived_target_rotation_difference_deg": 0.0,
              "true_target_position_difference_mm": 0.0,
              "true_target_rotation_difference_deg": 0.0, "action_difference": 0.0}
    for step in range(max_step + 1):
        key = (seed, step)
        if key not in old or key not in new:
            raise ValueError(f"Both runs must contain seed={seed} step={step}")
        left, right = old[key], new[key]
        for prefix, field in (("wheel", "wheel_pose_p_qwxyz"),
                              ("mount", "mount_pose_p_qwxyz"),
                              ("perceived_target", "percept_pose_p_qwxyz"),
                              ("true_target", "true_seated_pose_p_qwxyz")):
            for pose in (left[field], right[field]):
                if len(pose) != 7 or not all(math.isfinite(value) for value in pose):
                    raise ValueError(f"Invalid pose: {field}")
            difference = math.dist(left[field][:3], right[field][:3]) * 1000
            key_name = prefix + "_position_difference_mm"
            maxima[key_name] = max(maxima[key_name], difference)
            a, b = left[field][3:], right[field][3:]
            norm = math.sqrt(sum(v * v for v in a) * sum(v * v for v in b))
            if norm < 1e-12:
                raise ValueError(f"Invalid quaternion: {field}")
            cosine = min(1.0, abs(sum(x * y for x, y in zip(a, b))) / norm)
            angle = math.degrees(2 * math.acos(cosine))
            key_name = prefix + "_rotation_difference_deg"
            maxima[key_name] = max(maxima[key_name], angle)
        if step:
            a, b = left["action"], right["action"]
            if len(a) != len(b) or not a or not all(math.isfinite(v) for v in [*a, *b]):
                raise ValueError("Different action dimensions or invalid actions")
            maxima["action_difference"] = max(maxima["action_difference"], max(abs(x - y) for x, y in zip(a, b)))
    same_prefix = (all(value <= position_tolerance_mm for key, value in maxima.items()
                       if key.endswith("position_difference_mm"))
                   and all(value <= 0.05 for key, value in maxima.items()
                           if key.endswith("rotation_difference_deg"))
                   and maxima["action_difference"] <= action_tolerance)
    return {"seed": seed, "steps_compared": max_step + 1, **maxima,
            "prefix_matches_within_tolerance": same_prefix,
            "note": "A mismatch requires investigation; this check does not diagnose the cause or compare contact surfaces"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-step", type=int, default=10)
    parser.add_argument("--position-tolerance-mm", type=float, default=0.1)
    parser.add_argument("--action-tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    if (args.max_step < 1 or not all(math.isfinite(value) and value > 0
                                    for value in (args.position_tolerance_mm, args.action_tolerance))):
        parser.error("Use positive tolerances and at least one action step")
    result = compare(args.reference, args.candidate, args.seed, args.max_step,
                     args.position_tolerance_mm, args.action_tolerance)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["prefix_matches_within_tolerance"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

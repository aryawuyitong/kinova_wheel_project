"""Summarize recorded trials and create an initially unclassified review table."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    a = p.parse_args()
    summary = json.loads((a.run_dir / "summary.json").read_text())
    metadata = summary.get("metadata", {})
    print("Session status:", summary["status"])
    print("Environment:", metadata.get("environment"))
    print("Project:", metadata.get("project", {}).get("commit"))
    print("Controller:", metadata.get("controller", "policy (older recording)"))
    print("Experiment profile:", metadata.get("experiment_profile", "not recorded"))
    print("Checkpoint provenance:", metadata.get("checkpoint_provenance", {}).get("status", "not recorded"))
    print("Action mode:", metadata.get("action_mode"))
    print("Checkpoint SHA256:", metadata.get("checkpoint_sha256"))
    rows = []
    for ep in summary["episodes"]:
        row = {
            "episode": ep["episode"], "seed": ep["seed"], "steps": ep["step"],
            "first_contact_step": ep["first_contact_step"],
            "peak_pair_force_N": ep["peak_contact_force_N"],
            "success_ever": ep["success_ever"], "success_at_end": ep["success_at_end"],
            "stop_reason": ep["stop_reason"],
            "visual_classification": "NOT_REVIEWED",
            "evidence_screenshot_or_video": "", "review_notes": "",
        }
        rows.append(row)
        print(f"episode={ep['episode']} seed={ep['seed']} steps={ep['step']} "
              f"first_contact={ep['first_contact_step']} peak={ep['peak_contact_force_N']:.2f} N "
              f"success={ep['success_ever']} reason={ep['stop_reason']}")
    if summary.get("current") and not summary["current"]["done"]:
        print("PARTIAL EPISODE:", json.dumps(summary["current"]))
    target = a.run_dir / "visual_review.csv"
    if rows and not target.exists():
        with target.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("Created", target)
    elif target.exists():
        print("Preserved existing visual_review.csv")
    if (a.run_dir / "metrics.csv").is_file():
        with (a.run_dir / "metrics.csv").open() as stream:
            all_rows = list(csv.DictReader(stream))
        if all_rows and "signed_center_axial_mm" in all_rows[0]:
            fields = ["episode", "seed", "controller", "signed_center_axial_mm",
                      "center_lateral_mm", "axis_tilt_deg", "joint_limits_satisfied",
                      "center_at_or_beyond_seated_plane"]
            reset_rows = [{name: row[name] for name in fields}
                          for row in all_rows if row["step"] == "0"]
            with (a.run_dir / "reset_checks.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(reset_rows)
            for row in reset_rows:
                print(f"RESET seed={row['seed']} signed_center_axial={float(row['signed_center_axial_mm']):.2f} mm "
                      f"center_lateral={float(row['center_lateral_mm']):.2f} mm "
                      f"tilt={float(row['axis_tilt_deg']):.2f} deg joints_ok={row['joint_limits_satisfied']}")
            if metadata.get("controller") == "zero":
                drift = max(float(row["wheel_drift_from_reset_mm"]) for row in all_rows)
                print(f"ZERO-ACTION maximum wheel-origin drift: {drift:.3f} mm")
    print("Signed center separation is not mesh clearance or an overlap test.")
    print("Pairwise force does not identify spoke-to-hub contact; review geometry and views.")


if __name__ == "__main__":
    main()

"""Test earlier geometry recovery on one matched nominal rollout."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from check_f_offline import volume
from run_f_handoff_test import (
    ALIGN_MM, APPROACH_Z_M, ARM_GAIN_M, E_SOURCE_SHA, GEOMETRY_TOL, GeometryGuard,
    MATCHED_KEYS, ORIENTATION_DEG, ROTATION_GAIN_RAD, SCREEN_SHA, TASK_SOURCES,
    describe, digest, load_geometry, read, recorded_run, recovery_command,
    require, save, screen, verified_actions,
)

NO_RELEASE_SOURCE_SHA = "90c28973968f0003c924996ece365e63c8d4ecc6f71e5554033e52d59728ec81"


def early_entry(z, requested_dz, aligned, grasped):
    return grasped and not aligned and requested_dz < 0 and z + requested_dz <= APPROACH_Z_M


def run_filter(project, reference, output, reset_frame, geometry, model):
    from probe_wheel_pose_observation import load_worker

    worker = load_worker(project / "scripts/diagnostics/insertion_safety/paired_nominal_worker.py")
    session = worker.Session(project, reference, output, "direct")
    try:
        import check_f_offline as offline
        from mani_skill.utils.geometry import rotation_conversions as rc
        from mani_skill.utils.structs import Pose

        base, torch = session.base, session.torch
        arm = base.agent.controller.controllers["arm"].config
        require(np.isclose(float(base._action_scale) * float(arm.pos_upper), ARM_GAIN_M)
                and np.isclose(float(base._action_scale_rot) * float(arm.rot_lower), ROTATION_GAIN_RAD),
                "Action scales differ from the offline screen")
        metadata = dict(
            controller="frozen_ppo_wheel_pose_with_early_recovery",
            actor_input_mode="wheel-pose", privileged_wheel_pose_used=True, extra_actor_observations=True,
            filter_source_sha256=digest(Path(__file__)), offline_screen_sha256=SCREEN_SHA,
            e_source_sha256=E_SOURCE_SHA,
            candidate_rule="Use screened E recovery on a misaligned inward approach crossing the "
                "80 mm boundary. Otherwise use the original full, half, recovery order.",
            release_rule="Keep screened recovery active once entered, subject to existing hold rules",
            hold_rule="Zero arm action on unavailable grasp after reset, aligned native success, or blocked recovery",
            trace_action_semantics="Replay action is the PPO proposal; see filter_actions.jsonl for execution.",
        )
        session.metadata.update(metadata)
        session.summary.update(metadata)
        for source in (Path(__file__), Path(offline.__file__), Path(__file__).with_name("run_f_handoff_test.py")):
            (session.out / "sources" / source.name).write_bytes(source.read_bytes())
        latest = session.reset()
        for key in ("wheel_pose_p_qwxyz", "hub_pose_p_qwxyz", "leg_pose_p_qwxyz",
                    "robot_pose_p_qwxyz", "tcp_pose_p_qwxyz", "joint_positions", "observation"):
            require(np.allclose(latest[key], reset_frame[key], atol=2e-6, rtol=0), f"F reset mismatch: {key}")
        initial_grasp = base.wheel.pose.inv() * base.agent.tcp.pose
        axis = session.h.flat(rc.quaternion_to_matrix(base.seated_pose.q)[:, :, 2])
        save(session.out / "guard_geometry.json", {"seated_axis_world": axis})
        guard = None
        actor_input_values = None
        original_step = session.env.step

        def actor_input(_module, inputs):
            nonlocal actor_input_values
            (original,) = inputs
            effective = (base._seated_inv * (base.wheel.pose * initial_grasp)).raw_pose.to(original)
            require(effective.shape == original.shape and bool(effective.isfinite().all()),
                    "Invalid wheel-adjusted actor input")
            if session.control == 0:
                require(torch.allclose(effective, original, rtol=0, atol=2e-6), "Actor reset input differs")
                effective = original
            actor_input_values = session.h.flat(effective)
            return (effective,)

        with (session.out / "filter_actions.jsonl").open("x") as log:
            def filtered_step(proposed):
                nonlocal guard
                start = perf_counter()
                control = session.control + 1
                seat, wheel, tcp = base.seated_pose, base.wheel.pose, base.agent.tcp.pose
                relative = base._seated_inv * wheel
                z = float(session.h.scalar(relative.p[:, 2]))
                lateral = float(latest["worst_align_dist_mm"])
                orientation = float(np.degrees(2. * np.arccos(
                    min(1., abs(float(session.h.scalar(relative.q[:, 0])))))))
                aligned = lateral <= ALIGN_MM and orientation <= ORIENTATION_DEG
                grasped = bool(latest["is_grasped"])
                success = bool(latest["native_success"])
                current = volume(geometry, model, latest["wheel_pose_p_qwxyz"], latest["hub_pose_p_qwxyz"])
                proposal = session.h.flat(proposed)
                checks = {"full": screen(latest, np.asarray(proposal), current, geometry, model)}
                entry_reason = None
                phase = None
                executed = proposed.clone()
                executed[:, :6] = 0
                if control > 1 and not grasped:
                    choice = "hold_grasp_unconfirmed"
                    guard = None
                elif success and aligned:
                    choice = "hold_native_success"
                else:
                    if guard is None and early_entry(z, ARM_GAIN_M * proposal[2], aligned, grasped):
                        guard = GeometryGuard()
                        guard.phase = "align"
                        entry_reason = "misaligned_inward_approach"
                    full_clear = checks["full"]["status"] == "clear"
                    if guard is None and full_clear:
                        executed, choice = proposed, "ppo_full"
                    else:
                        choice = "hold_blocked_recovery"
                        if guard is None:
                            half = proposed.clone()
                            half[:, :6] *= .5
                            checks["half"] = screen(latest, np.asarray(session.h.flat(half)),
                                                    current, geometry, model)
                            if checks["half"]["status"] == "clear":
                                executed, choice = half, "ppo_half"
                            else:
                                guard = GeometryGuard()
                                guard.phase = "align"
                                entry_reason = "full_and_half_blocked"
                        if guard is not None:
                            phase = guard.select(control, z, ARM_GAIN_M * proposal[2],
                                                 lateral, orientation, grasped, success)
                            if phase in ("align", "advance", "retreat"):
                                candidate = recovery_command(
                                    session, proposed, phase, z, wheel, tcp, seat, rc, Pose)
                                require(bool(candidate.isfinite().all()), "Nonfinite E recovery command")
                                checks["recovery"] = screen(latest, np.asarray(session.h.flat(candidate)),
                                                            current, geometry, model)
                                if checks["recovery"]["status"] == "clear":
                                    executed, choice = candidate, "e_recovery"
                                else:
                                    guard.phase, guard.aligned_count = "align", 0
                log.write(json.dumps(dict(
                    control=control, decision=choice, recovery_phase=phase,
                    recovery_entered=entry_reason is not None, entry_reason=entry_reason, released_to_ppo=False,
                    near_hub=z <= APPROACH_Z_M, wheel_z_mm=z*1000.,
                    worst_lateral_mm=lateral, orientation_error_deg=orientation,
                    current_overlap_mm3=current, checks=checks,
                    ppo_proposal=proposal, executed_action=session.h.flat(executed),
                    actor_input=actor_input_values, filter_wall_ms=1000.*(perf_counter()-start),
                ), allow_nan=False) + "\n")
                if entry_reason:
                    print(f"F_ENTRY control={control} reason={entry_reason} phase={phase} "
                          f"wheel_z_mm={1000*z:.2f} lateral_mm={lateral:.2f}", flush=True)
                return original_step(executed)

            hook = session.network.register_forward_pre_hook(actor_input)
            session.env.step = filtered_step
            try:
                for control in range(1, 101):
                    latest = session.step(control)
                    if control % 20 == 0:
                        print(f"F_PROGRESS control={control} success={latest['native_success']} "
                              f"depth_mm={latest['worst_depth_mm']:.2f}", flush=True)
            finally:
                session.env.step = original_step
                hook.remove()
    except BaseException as error:
        session.close("error", error)
        raise
    summary = session.close("complete")
    require(summary["status"] == "complete" and summary["verification"]["passed"], "F recording incomplete")


def compare(reference_path, reference, output, geometry, model):
    variant = recorded_run(output)
    require(all(reference[0][key] == variant[0][key] for key in MATCHED_KEYS)
            and np.allclose(reference[3], variant[3], rtol=0, atol=2e-6), "F protocol or reset mismatch")
    original = verified_actions(reference_path, reference)
    decisions = verified_actions(output, variant)
    require(not any(r["released_to_ppo"] for r in original + decisions), "Unexpected PPO release")
    rule_entry = next((r["control"] for r in decisions
                       if r["entry_reason"] == "misaligned_inward_approach"), None)
    first_difference = next((a["control"] for a, b in zip(original, decisions)
                             if a["decision"] != b["decision"] or a["recovery_phase"] != b["recovery_phase"]
                             or not np.allclose(a["executed_action"], b["executed_action"], atol=2e-6, rtol=0)), None)
    prefix = rule_entry - 1 if rule_entry is not None else 100
    matched_prefix = (first_difference is None or first_difference > prefix) and all(
        np.allclose(a[key], b[key], atol=2e-6, rtol=0)
        for a, b in zip(original[:min(prefix+1, 100)], decisions[:min(prefix+1, 100)])
        for key in ("actor_input", "ppo_proposal")
    ) and bool(np.allclose(reference[2][:prefix*10], variant[2][:prefix*10], atol=2e-6, rtol=0))
    axis = np.asarray(read(output / "guard_geometry.json")["seated_axis_world"])
    require(axis.shape == (3,) and abs(np.linalg.norm(axis)-1.) < 1e-5, "Invalid seat axis")
    cases = {}
    with (output / "filter_geometry.jsonl").open("x") as log:
        for label, run, actions in (("F_no_release", reference, original),
                                    ("F_early_entry", variant, decisions)):
            print(f"F_GEOMETRY {label} 1001 frames", flush=True)
            cases[label] = describe(label, run, geometry, model, axis, log)
            cases[label].update(
                recovery_entries=[
                    {key: r[key] for key in ("control", "wheel_z_mm", "worst_lateral_mm", "orientation_error_deg")}
                    | {"reason": r.get("entry_reason", "full_and_half_blocked")}
                    for r in actions if r["recovery_entered"]
                ],
                retreat_controls=sum(r["decision"] == "e_recovery" and r["recovery_phase"] == "retreat"
                                     for r in actions),
                choice_counts=dict(Counter(r["decision"] for r in actions)),
                near_hub_controls=sum(r["near_hub"] for r in actions),
                near_hub_unchanged_controls=sum(r["near_hub"] and r["ppo_proposal"] == r["executed_action"]
                                               for r in actions),
            )
    result = dict(
        status="complete", output=str(output), reference_no_release=str(reference_path),
        checkpoint_sha256=variant[0]["checkpoint_sha256"],
        early_rule_first_trigger=rule_entry, checked_prefix_controls=prefix,
        matched_before_early_entry=matched_prefix, first_decision_or_action_difference=first_difference,
        filter_wall_ms_p95=float(np.percentile([r["filter_wall_ms"] for r in decisions], 95)),
        reference_overlap_tolerance_mm3=GEOMETRY_TOL, cases=cases,
    )
    save(output / "filter_comparison.json", result)
    print("F_EARLY_ENTRY_TEST " + json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-dir", "no-release-run", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    project, reference_path, output = (
        p.resolve() for p in (args.project_dir, args.no_release_run, args.output_dir)
    )
    diagnostics = project / "runs/diagnostics"
    require(all(diagnostics in p.parents for p in (reference_path, output))
            and not output.exists() and output.parent.is_dir()
            and reference_path != output and reference_path not in output.parents
            and output not in reference_path.parents,
            "Use a fresh, separate output folder under project runs/diagnostics")
    require(digest(Path(__file__).with_name("check_f_offline.py")) == SCREEN_SHA,
            "The uploaded offline screen differs from the evaluated version")
    require(digest(Path(__file__).with_name("probe_lateral_priority.py")) == E_SOURCE_SHA,
            "The uploaded E source differs from the evaluated version")
    require(digest(Path(__file__).with_name("run_f_handoff_test.py")) == NO_RELEASE_SOURCE_SHA,
            "The uploaded no-release source differs from the evaluated version")
    reference = recorded_run(reference_path)
    require(reference[0]["filter_source_sha256"] == NO_RELEASE_SOURCE_SHA
            and reference[0]["offline_screen_sha256"] == SCREEN_SHA
            and reference[0]["e_source_sha256"] == E_SOURCE_SHA, "Expected the completed F-no-release rollout")
    source_config = reference_path / "source_run_config.json"
    require(digest(source_config) == reference[0]["source_run_config_sha256"], "Changed source config")
    hashes = read(source_config)["source"]["file_sha256"]
    for name in TASK_SOURCES:
        require(digest(project / name) == hashes[name], f"Changed task/controller source: {name}")
    geometry = load_geometry(project)
    model = geometry.build_reference_model(project)
    run_filter(project, Path(reference[0]["reference_evaluation"]).resolve(),
               output, reference[1][0], geometry, model)
    compare(reference_path, reference, output, geometry, model)


if __name__ == "__main__":
    main()

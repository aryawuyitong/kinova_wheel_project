"""Isolate the effect of returning to PPO after geometric recovery."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from check_f_offline import (
    GEOMETRY_TOL, TASK_SOURCES, classify, digest, known_peak, load_geometry,
    predict, read, recorded_run, require, rows, save, volume,
)
from probe_lateral_priority import (
    ALIGN_MM, APPROACH_Z_M, GeometryGuard, ORIENTATION_DEG,
    REALIGN_Z_M, bound_norm, describe, lateral_priority_translation,
)

SCREEN_SHA = "b39ab35d90bdd353654dc2facf21781cbd2a01bfa96b38508471c7e0ffff791e"
E_SOURCE_SHA = "5d7659f2a1bd793e0ee56ecdc15ab93fed0d0cdbeaa872af33e93dc5967aef1e"
F_SOURCE_SHA = "19c5c84ecedb752658f67be313b25ccf2e892673f2f508ac88aaa756ea8b20c1"
FRACTIONS = np.arange(1, 11) / 10.
MATCHED_KEYS = ("checkpoint_sha256", "source_run_config_sha256", "reference_evaluation",
                "effective_env_kwargs", "reset_override_options", "shared_worker_source_sha256")
ARM_GAIN_M = 0.025
ROTATION_GAIN_RAD = -0.05


def screen(pre, action, current, geometry, model):
    if classify([current]) != "clear":
        return {"status": classify([current]), "predicted_peak_mm3": None}
    poses, _ = predict(pre, action, FRACTIONS)
    samples = [volume(geometry, model, wheel, pre["hub_pose_p_qwxyz"]) for wheel in poses]
    return {"status": classify(samples), "predicted_peak_mm3": known_peak(samples)}


def recovery_command(session, proposed, phase, z, wheel, tcp, seat, rc, pose_cls):
    """E's full-pose feedback and lateral-priority translation allocation."""
    torch = session.torch
    rs, rr, rt = (rc.quaternion_to_matrix(pose.q)
                  for pose in (seat, session.base.agent.robot.root.pose, tcp))
    axis = rs[:, :, 2]
    if phase == "retreat":
        delta_world = axis * (REALIGN_Z_M - z)
        rotation = torch.zeros_like(proposed[:, 3:6])
    else:
        target_z = 0. if phase == "advance" else z
        target = pose_cls.create_from_pq(p=seat.p + axis * target_z, q=seat.q) * (wheel.inv() * tcp)
        delta_world = target.p - tcp.p
        target_r = rc.quaternion_to_matrix(target.q)
        error_root = (rr.transpose(1, 2) @ target_r) @ (rr.transpose(1, 2) @ rt).transpose(1, 2)
        euler_root = rc.matrix_to_euler_angles(error_root, "XYZ")
        root_from_seat = rr.transpose(1, 2) @ rs
        rotation = (root_from_seat.transpose(1, 2) @ (.5 * euler_root)[:, :, None]).squeeze(-1)
        rotation = bound_norm(torch, rotation / ROTATION_GAIN_RAD, .5)
    translation = (rs.transpose(1, 2) @ delta_world[:, :, None]).squeeze(-1)
    raw = .7 * translation / ARM_GAIN_M
    cap = .4 if phase == "align" and z > APPROACH_Z_M else .16
    bounded = (lateral_priority_translation(torch, raw, cap) if phase == "advance"
               else bound_norm(torch, raw, cap))
    return torch.clamp(torch.cat((bounded, rotation, proposed[:, 6:7]), dim=-1), session.low, session.high)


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
            controller="frozen_ppo_wheel_pose_with_proposal_screen_no_release",
            actor_input_mode="wheel-pose", privileged_wheel_pose_used=True, extra_actor_observations=True,
            filter_source_sha256=digest(Path(__file__)), offline_screen_sha256=SCREEN_SHA,
            e_source_sha256=E_SOURCE_SHA,
            candidate_rule="Full PPO, then half arm action, then screened E recovery",
            release_rule="Keep screened recovery active once entered, subject to existing hold rules",
            hold_rule="Zero arm action on unavailable grasp after reset, aligned native success, or blocked recovery",
            trace_action_semantics="Replay action is the PPO proposal; see filter_actions.jsonl for execution.",
        )
        session.metadata.update(metadata)
        session.summary.update(metadata)
        for source in (Path(__file__), Path(offline.__file__)):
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
                started_recovery = False
                phase = None
                executed = proposed.clone()
                executed[:, :6] = 0
                if control > 1 and not grasped:
                    choice = "hold_grasp_unconfirmed"
                    guard = None
                elif success and aligned:
                    choice = "hold_native_success"
                else:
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
                                started_recovery = True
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
                    recovery_entered=started_recovery, released_to_ppo=False,
                    near_hub=z <= APPROACH_Z_M, wheel_z_mm=z*1000.,
                    worst_lateral_mm=lateral, orientation_error_deg=orientation,
                    current_overlap_mm3=current, checks=checks,
                    ppo_proposal=proposal, executed_action=session.h.flat(executed),
                    actor_input=actor_input_values, filter_wall_ms=1000.*(perf_counter()-start),
                ), allow_nan=False) + "\n")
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


def verified_actions(directory, run):
    decisions = rows(directory / "filter_actions.jsonl")
    observed = rows(directory / "measurements/evaluation/controls.jsonl")
    require([r["control"] for r in decisions] == list(range(1, 101))
            and [r["control_id"] for r in observed] == list(range(1, 101)), "Incomplete action logs")
    for decision, action, frame in zip(decisions, observed, run[1][1:]):
        require(decision["ppo_proposal"] == frame["action"]
                and np.array_equal(decision["executed_action"], np.asarray(action["action_at_wrapper"]).reshape(-1)),
                "Action records disagree")
    return decisions


def compare(reference_path, reference, output, geometry, model):
    variant = recorded_run(output)
    require(all(reference[0][key] == variant[0][key] for key in MATCHED_KEYS)
            and np.allclose(reference[3], variant[3], rtol=0, atol=2e-6), "F protocol or reset mismatch")
    original = verified_actions(reference_path, reference)
    decisions = verified_actions(output, variant)
    handoff = next((r["control"] for r in original if r["released_to_ppo"]), None)
    require(handoff is not None and not any(r["released_to_ppo"] for r in decisions),
            "Unexpected handoff records")
    first_difference = next((a["control"] for a, b in zip(original, decisions)
                             if a["decision"] != b["decision"] or a["recovery_phase"] != b["recovery_phase"]
                             or not np.allclose(a["executed_action"], b["executed_action"], atol=2e-6, rtol=0)), None)
    prefix = handoff - 1
    matched_prefix = (first_difference is None or first_difference >= handoff) and all(
        np.allclose(a[key], b[key], atol=2e-6, rtol=0)
        for a, b in zip(original[:handoff], decisions[:handoff])
        for key in ("actor_input", "ppo_proposal")
    ) and bool(np.allclose(reference[2][:prefix*10], variant[2][:prefix*10], atol=2e-6, rtol=0))
    axis = np.asarray(read(output / "guard_geometry.json")["seated_axis_world"])
    require(axis.shape == (3,) and abs(np.linalg.norm(axis)-1.) < 1e-5, "Invalid seat axis")
    cases = {}
    with (output / "filter_geometry.jsonl").open("x") as log:
        for label, run in (("F_original", reference), ("F_no_release", variant)):
            print(f"F_GEOMETRY {label} 1001 frames", flush=True)
            cases[label] = describe(label, run, geometry, model, axis, log)
            cases[label]["frames_at_original_handoff"] = {
                str(k): {
                    "lateral_mm": run[1][k]["worst_align_dist_mm"],
                    "depth_mm": run[1][k]["worst_depth_mm"],
                }
                for k in (handoff - 1, handoff, min(handoff + 1, 100), 100)
            }
    near = [r for r in decisions if r["near_hub"]]
    result = dict(
        status="complete", output=str(output), reference_f=str(reference_path),
        checkpoint_sha256=variant[0]["checkpoint_sha256"],
        original_handoff_control=handoff, checked_prefix_controls=prefix,
        matched_before_original_handoff=matched_prefix, first_decision_or_action_difference=first_difference,
        choice_counts=dict(Counter(r["decision"] for r in decisions)),
        near_hub_choice_counts=dict(Counter(r["decision"] for r in near)),
        near_hub_unchanged_controls=sum(r["ppo_proposal"] == r["executed_action"] for r in near),
        recovery_entries=[r["control"] for r in decisions if r["recovery_entered"]],
        releases_to_ppo=[r["control"] for r in decisions if r["released_to_ppo"]],
        executed_retreat_controls=[r["control"] for r in decisions if
                                   r["decision"] == "e_recovery" and r["recovery_phase"] == "retreat"],
        mean_arm_action_change=float(np.mean([
            np.linalg.norm(np.asarray(r["executed_action"][:6])-r["ppo_proposal"][:6]) for r in decisions
        ])),
        filter_wall_ms_p95=float(np.percentile([r["filter_wall_ms"] for r in decisions], 95)),
        reference_overlap_tolerance_mm3=GEOMETRY_TOL, cases=cases,
    )
    save(output / "filter_comparison.json", result)
    print("F_HANDOFF_TEST " + json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-dir", "f-run", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    project, reference_path, output = (
        p.resolve() for p in (args.project_dir, args.f_run, args.output_dir)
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
    reference = recorded_run(reference_path)
    require(reference[0]["filter_source_sha256"] == F_SOURCE_SHA
            and reference[0]["offline_screen_sha256"] == SCREEN_SHA
            and reference[0]["e_source_sha256"] == E_SOURCE_SHA, "Expected the original completed F rollout")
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

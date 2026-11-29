"""Compare D with E, which prioritizes lateral correction during advance.

Run the simulation on Omega. The offline analysis reads recorded poses/forces.
The guard uses simulator wheel pose and is a single-case diagnostic prototype.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np


GEOMETRY_SHA = "92cbca6116fe35f0b7a404843a4e3290c6674d74e9c2839f693e1344468615de"
GEOMETRY_TOL = 0.001
APPROACH_Z_M = 0.080
REALIGN_Z_M = 0.065
ALIGN_MM = 2.0
ADVANCE_EXIT_MM = 2.15
ADVANCE_LATERAL_CAP = 0.08
ORIENTATION_DEG = 2.0
ALIGN_CONTROLS = 3
STALL_PROGRESS_MM = 1.0
FILTER_PARAMETERS = {
    "approach_zone_seated_z_mm": APPROACH_Z_M * 1000,
    "realignment_standoff_seated_z_mm": REALIGN_Z_M * 1000,
    "worst_hole_lateral_gate_mm": ALIGN_MM,
    "full_orientation_gate_deg": ORIENTATION_DEG,
    "consecutive_alignment_controls": ALIGN_CONTROLS,
    "near_translation_action_norm_cap": 0.16,
    "rotation_action_norm_cap": 0.5,
}
POSES = ("wheel_pose_p_qwxyz", "hub_pose_p_qwxyz", "leg_pose_p_qwxyz")
D_PARAMETERS = {**FILTER_PARAMETERS, "advance_exit_lateral_mm": ADVANCE_EXIT_MM}
E_PARAMETERS = {**D_PARAMETERS, "advance_lateral_action_norm_cap": ADVANCE_LATERAL_CAP}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_geometry(project):
    path = project / "scripts/diagnostics/insertion_safety/validated/reference_geometry.py"
    require(digest(path) == GEOMETRY_SHA, f"Reference geometry helper differs: {path}")
    spec = importlib.util.spec_from_file_location("insertion_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bound_norm(torch, vector, limit):
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-12)
    return vector * (limit / norm).clamp(max=1.)


def lateral_priority_translation(torch, translation, total_cap):
    lateral = bound_norm(torch, translation[:, :2], ADVANCE_LATERAL_CAP)
    remaining = (total_cap**2 - lateral.square().sum(dim=-1, keepdim=True)).clamp_min(0).sqrt()
    axial = torch.clamp(translation[:, 2:3], -remaining, remaining)
    return torch.cat((lateral, axial), dim=-1)


class GeometryGuard:
    """Pass PPO during approach, then latch into guarded alignment and insertion."""

    def __init__(self):
        self.phase = "ppo"
        self.aligned_count = 0
        self.first_intervention = None

    def select(self, control, z, requested_dz, lateral, orientation, grasped, success):
        aligned = lateral <= ALIGN_MM and orientation <= ORIENTATION_DEG
        if self.phase == "ppo":
            if requested_dz >= 0 or z + requested_dz > APPROACH_Z_M:
                return self.phase
            self.first_intervention = control
            self.phase = "align"
        if not grasped:
            self.aligned_count = 0
            return "hold_grasp_unconfirmed"
        if success and aligned:
            self.phase = "hold_native_success"
            return self.phase
        if (self.phase == "advance" and not success
                and self.aligned_count >= ALIGN_CONTROLS
                and ALIGN_MM < lateral <= ADVANCE_EXIT_MM and orientation <= ORIENTATION_DEG):
            return "advance"
        if not aligned:
            self.aligned_count = 0
            self.phase = "retreat" if z < REALIGN_Z_M else "align"
        else:
            self.aligned_count += 1
            self.phase = "advance" if self.aligned_count >= ALIGN_CONTROLS else "align"
        return self.phase


def source_check(config, summary):
    require(config["actor_input_mode"] == "wheel-pose"
            and config["privileged_wheel_pose_used"] is True
            and config["seeds"] == [0]
            and config["reset_mode"] == "nominal_layout"
            and config["warmup_controls"] == 0
            and config["control_horizon"] == 100
            and config["reward_changes"] is False,
            "Expected the recorded seed-0 nominal wheel-pose experiment")
    require(summary["status"] == "complete"
            and summary["verification"]["passed"] is True
            and (summary["completed_episodes"], summary["controls_completed"],
                 summary["physics_samples"]) == (1, 100, 1000),
            "Incomplete experiment")


def run_filtered(project, reference, baseline, output):
    from probe_wheel_pose_observation import load_worker

    baseline_config, baseline_frames, _, _ = recorded_run(baseline)
    require(baseline_config.get("filter_parameters") == D_PARAMETERS,
            "Baseline must be the recorded D hysteresis guard")
    worker = load_worker(project / "scripts/diagnostics/insertion_safety/paired_nominal_worker.py")
    require(Path(baseline_config["reference_evaluation"]).resolve() == reference
            and baseline_config["checkpoint_sha256"] == worker.CHECKPOINT_SHA
            and baseline_config["source_run_config_sha256"] == worker.CONFIG_SHA,
            "D and E reference or weights differ")
    session = worker.Session(project, reference, output, "direct")

    try:
        from mani_skill.utils.geometry import rotation_conversions as rc
        from mani_skill.utils.structs import Pose

        base, torch = session.base, session.torch
        arm = base.agent.controller.controllers["arm"].config
        position_scale = float(base._action_scale) * float(arm.pos_upper)
        rotation_scale = float(base._action_scale_rot) * float(arm.rot_lower)
        require(math.isclose(position_scale, .025, rel_tol=1e-6)
                and math.isclose(rotation_scale, -.05, rel_tol=1e-6),
                "Unexpected controller action scale")
        metadata = {
            "evaluation_stage": "post_training_geometry_guard_diagnostic",
            "controller": "frozen_ppo_wheel_pose_with_lateral_priority",
            "actor_input_mode": "wheel-pose",
            "privileged_wheel_pose_used": True,
            "extra_actor_observations": True,
            "filter_parameters": E_PARAMETERS,
            "filter_baseline_dir": str(baseline),
            "filter_source_sha256": digest(Path(__file__)),
            "trace_action_semantics": "Worker trace and replay actions are PPO proposals. "
                "See filter_actions.jsonl and observer action_at_wrapper for executed actions.",
        }
        session.metadata.update(metadata)
        session.summary.update(metadata)
        (session.out / "sources" / Path(__file__).name).write_bytes(Path(__file__).read_bytes())

        initial_frame = session.reset()
        for key in (*POSES, "joint_positions", "tcp_pose_p_qwxyz", "observation"):
            require(np.allclose(initial_frame[key], baseline_frames[0][key], rtol=0, atol=2e-6),
                    f"D/E reset mismatch: {key}")
        initial_grasp = base.wheel.pose.inv() * base.agent.tcp.pose
        axis = session.h.flat(rc.quaternion_to_matrix(base.seated_pose.q)[:, :, 2])
        save(session.out / "guard_geometry.json", {"seated_axis_world": axis})
        guard = GeometryGuard()
        original_step = session.env.step
        actor_input_values = None

        def update_actor_input(_module, inputs):
            nonlocal actor_input_values
            (original,) = inputs
            effective_tcp = base.wheel.pose * initial_grasp
            actor_input = (base._seated_inv * effective_tcp).raw_pose.to(original)
            require(actor_input.shape == original.shape and bool(actor_input.isfinite().all()),
                    "Invalid wheel-adjusted actor input")
            if session.control == 0:
                require(torch.allclose(actor_input, original, rtol=0, atol=2e-6),
                        "Wheel-adjusted input does not match original input at reset")
                actor_input = original
            actor_input_values = session.h.flat(actor_input)
            return (actor_input,)

        def recovery_action(proposed, seat, wheel, tcp, target_z, z, phase):
            rs, rr, rt = (rc.quaternion_to_matrix(pose.q)
                          for pose in (seat, base.agent.robot.root.pose, tcp))
            axis_world = rs[:, :, 2]
            if phase == "retreat":
                delta_world = axis_world * (target_z - z)
                rotation = torch.zeros_like(proposed[:, 3:6])
            else:
                target_wheel = Pose.create_from_pq(p=seat.p + axis_world * target_z, q=seat.q)
                target_tcp = target_wheel * (wheel.inv() * tcp)
                delta_world = target_tcp.p - tcp.p
                target_r = rc.quaternion_to_matrix(target_tcp.q)
                error_root = (rr.transpose(1, 2) @ target_r) @ (rr.transpose(1, 2) @ rt).transpose(1, 2)
                euler_root = rc.matrix_to_euler_angles(error_root, "XYZ")
                root_from_seat = rr.transpose(1, 2) @ rs
                rotation = (root_from_seat.transpose(1, 2) @ (.5 * euler_root)[:, :, None]).squeeze(-1)
                rotation = bound_norm(torch, rotation / rotation_scale, .5)
            translation = (rs.transpose(1, 2) @ delta_world[:, :, None]).squeeze(-1)
            cap = .4 if phase == "align" and z > .060 else .16
            if phase == "align":
                # Correct lateral position and attitude while guarding wheel-z advance.
                # The TCP z term can compensate for rotation about the held wheel.
                cap = .16 if z <= APPROACH_Z_M else cap
            raw_translation = .7 * translation / position_scale
            uniform = bound_norm(torch, raw_translation, cap)
            translation = (lateral_priority_translation(torch, raw_translation, cap)
                           if phase == "advance" else uniform)
            return torch.cat((translation, rotation, proposed[:, 6:7]), dim=-1), raw_translation, uniform

        with (session.out / "filter_actions.jsonl").open("x") as log:
            def filtered_step(proposed):
                control = session.control + 1
                seat, wheel, tcp = base.seated_pose, base.wheel.pose, base.agent.tcp.pose
                rel = base._seated_inv * wheel
                z = float(session.h.scalar(rel.p[:, 2]))
                info = base.evaluate()
                lateral = float(session.h.scalar(info["worst_align_dist"])) * 1000
                w = min(1., abs(float(session.h.scalar(rel.q[:, 0]))))
                orientation = math.degrees(2 * math.acos(w))
                predicted_tcp_dz = position_scale * float(session.h.scalar(proposed[:, 2]))
                phase = guard.select(control, z, predicted_tcp_dz, lateral, orientation,
                                     bool(session.h.scalar(info["is_grasped"])),
                                     bool(session.h.scalar(info["success"])))
                executed = proposed
                target_z = None
                raw_translation = uniform = None
                if phase.startswith("hold_"):
                    executed = proposed.clone()
                    executed[:, :6] = 0
                elif phase != "ppo":
                    target_z = {"advance": 0., "align": z, "retreat": REALIGN_Z_M}[phase]
                    executed, raw_translation, uniform = recovery_action(
                        proposed, seat, wheel, tcp, target_z, z, phase)
                    executed = torch.clamp(executed, session.low, session.high)
                require(bool(executed.isfinite().all()), "Invalid executed guard action")
                log.write(json.dumps(dict(
                    control=control, phase=phase, latched=guard.first_intervention is not None,
                    wheel_z_mm=1000*z, worst_lateral_mm=lateral, orientation_error_deg=orientation,
                    strict_aligned=lateral <= ALIGN_MM and orientation <= ORIENTATION_DEG,
                    used_relaxed_lateral_limit=(phase == "advance" and lateral > ALIGN_MM),
                    requested_tcp_axial_delta_mm=1000*predicted_tcp_dz,
                    target_wheel_z_mm=None if target_z is None else 1000*target_z,
                    actor_input=actor_input_values,
                    raw_translation_action=None if raw_translation is None else session.h.flat(raw_translation),
                    uniform_cap_translation_action=None if uniform is None else session.h.flat(uniform),
                    ppo_proposal=session.h.flat(proposed), executed_action=session.h.flat(executed),
                ), allow_nan=False) + "\n")
                if control == guard.first_intervention:
                    print(f"FILTER_INTERVENTION control={control} phase={phase}", flush=True)
                return original_step(executed)

            hook = session.network.register_forward_pre_hook(update_actor_input)
            session.env.step = filtered_step
            try:
                for control in range(1, 101):
                    frame = session.step(control)
                    if control % 20 == 0:
                        print(f"FILTER_PROGRESS control={control} depth_mm={frame['worst_depth_mm']:.2f} "
                              f"native_success={frame['native_success']}", flush=True)
            finally:
                session.env.step = original_step
                hook.remove()
    except BaseException as error:
        session.close("error", error)
        raise
    summary = session.close("complete")
    require(summary["status"] == "complete" and summary["verification"]["passed"],
            "E recording failed its coverage checks")


def recorded_run(path):
    config = read(path / "run_config.json")
    source_check(config, read(path / "evaluation_summary.json"))
    folder = path / "measurements/evaluation"
    manifest = read(folder / "manifest.json")
    require(manifest["closed"] and not manifest["errors"]
            and (manifest["num_envs"], manifest["sim_freq"], manifest["control_freq"],
                 manifest["physics_batches"], manifest["control_calls"]) == (1, 200, 20, 1000, 100),
            f"Invalid measurement manifest in {path}")
    require(manifest["channels"][21:27] == [
        "hub_force_x_N", "hub_force_y_N", "hub_force_z_N",
        "leg_force_x_N", "leg_force_y_N", "leg_force_z_N",
    ], "Unexpected force channel layout")
    frames = [r for r in rows(path / "rollout.jsonl") if r.get("event") == "frame"]
    require([r["step"] for r in frames] == list(range(101)), f"Missing replay frames in {path}")
    chunks, cursor = [], 1
    for chunk in manifest["chunks"]:
        name = chunk["file"]
        file = folder / name
        require(Path(name).name == name and digest(file) == chunk["sha256"], "Invalid chunk binding")
        data = np.load(file, allow_pickle=False)
        require(data.shape == (chunk["batches"], 1, 27) and np.isfinite(data).all()
                and chunk["start_physics_batch"] == cursor
                and chunk["end_physics_batch"] == cursor + len(data) - 1, f"Invalid chunk {file}")
        chunks.append(data[:, 0, :])
        cursor += len(data)
    require(cursor == 1001, "Expected 1000 physics samples")
    raw = np.concatenate(chunks).astype(float)
    reset_rows = rows(folder / "resets.jsonl")
    require(len(reset_rows) == 1, "Expected one reset")
    reset = np.asarray(reset_rows[0]["poses_p_qwxyz"][0], dtype=float)
    require(reset.shape == (21,) and np.isfinite(reset).all(), "Invalid reset geometry")
    for index, key in enumerate(POSES):
        sl = slice(7*index, 7*(index+1))
        require(np.allclose(frames[0][key], reset[sl], rtol=0, atol=2e-6)
                and np.array_equal([row[key] for row in frames[1:]], raw[9::10, sl]),
                f"Replay pose differs from physics records: {key}")
    return config, frames, raw, reset


def describe(label, run, geometry, model, axis, geometry_log):
    _, frames, raw, reset = run
    hub_force = np.linalg.norm(raw[:, 21:24], axis=1)
    leg_force = np.linalg.norm(raw[:, 24:27], axis=1)
    known, peak, above = 0, None, 0
    for i, poses in enumerate(np.vstack((reset, raw[:, :21]))):
        result = geometry.measure_reference_frame(model, poses[:7], poses[7:14])
        result.update(case=label, physics_sample=i)
        geometry_log.write(json.dumps(result, allow_nan=False) + "\n")
        if result["geometry_valid"]:
            known += 1
            volume = result["reference_total_wheel_hub_overlap_mm3"]
            peak = volume if peak is None else max(volume, peak)
            above += volume > GEOMETRY_TOL
    first_force = next((i for i, value in enumerate(hub_force, 1) if value > 0), None)
    first_success = next((f["step"] for f in frames[1:] if f["native_success"]), None)
    final = frames[-1]
    wheel_positions = np.asarray([f["wheel_pose_p_qwxyz"][:3] for f in frames])
    advance = (wheel_positions[0] - wheel_positions) @ axis * 1000
    late_advance = float(advance[-1] - advance[80])
    success = final["native_success"]
    return dict(
        native_success_at_end=success, first_native_success_control=first_success,
        best_worst_depth_mm=min(f["worst_depth_mm"] for f in frames[1:]),
        worst_depth_at_end_mm=final["worst_depth_mm"],
        worst_lateral_at_end_mm=final["worst_align_dist_mm"],
        wheel_axial_advance_mm=float(advance[-1]), axial_advance_controls_81_100_mm=late_advance,
        late_stall_flag=(not success and late_advance < STALL_PROGRESS_MM),
        first_nonzero_hub_force_sample=first_force, peak_hub_net_force_N=float(hub_force.max()),
        peak_leg_net_force_N=float(leg_force.max()), hub_force_magnitude_integral_Ns=float(hub_force.sum() / 200),
        reference_overlap_above_tol_frames=above, peak_reference_overlap_mm3=peak,
        valid_geometry_frames=known, unknown_geometry_frames=1001-known,
    )


def compare(project, baseline, output):
    from collections import Counter

    d, e = recorded_run(baseline), recorded_run(output)
    matched_keys = ("checkpoint_sha256", "source_run_config_sha256", "effective_env_kwargs",
                    "reset_override_options", "shared_worker_source_sha256")
    require(all(d[0][key] == e[0][key] for key in matched_keys)
            and d[0].get("filter_parameters") == D_PARAMETERS
            and e[0]["filter_parameters"] == E_PARAMETERS
            and Path(e[0]["filter_baseline_dir"]).resolve() == baseline, "D/E protocols do not match")
    require(np.allclose(d[3], e[3], rtol=0, atol=2e-6), "Recorded resets differ")

    def verified_actions(path, run):
        actions = rows(path / "filter_actions.jsonl")
        observer_actions = rows(path / "measurements/evaluation/controls.jsonl")
        require([r["control"] for r in actions] == list(range(1, 101))
                and [r["control_id"] for r in observer_actions] == list(range(1, 101)),
                f"Incomplete action logs in {path}")
        for action, observed, frame in zip(actions, observer_actions, run[1][1:]):
            require(np.array_equal(action["executed_action"], np.asarray(observed["action_at_wrapper"]).reshape(-1))
                    and action["ppo_proposal"] == frame["action"], f"Action evidence differs in {path}")
        return actions

    uniform = verified_actions(baseline, d)
    priority = verified_actions(output, e)
    first_budget_change = next((r["control"] for r in priority if r["phase"] == "advance"
                                and not np.allclose(r["executed_action"][:3],
                                                    r["uniform_cap_translation_action"],
                                                    rtol=0, atol=2e-6)), None)
    prefix = first_budget_change - 1 if first_budget_change is not None else 100
    common_prefix = all(
        a["phase"] == b["phase"] and all(
            np.allclose(a[key], b[key], rtol=0, atol=2e-6)
            for key in ("actor_input", "ppo_proposal", "executed_action")
        )
        for a, b in zip(uniform[:prefix], priority[:prefix])
    ) and bool(np.allclose(d[2][:prefix*10], e[2][:prefix*10], rtol=0, atol=2e-6))
    divergence = next(
        ({"control": a["control"], "D_phase": a["phase"], "E_phase": b["phase"],
          "D_lateral_mm": a["worst_lateral_mm"], "E_lateral_mm": b["worst_lateral_mm"]}
         for a, b in zip(uniform, priority) if a["phase"] != b["phase"]),
        None,
    )
    axis = np.asarray(read(output / "guard_geometry.json")["seated_axis_world"])
    require(axis.shape == (3,) and abs(np.linalg.norm(axis) - 1) < 1e-5, "Invalid seated axis")

    geometry = load_geometry(project)
    model = geometry.build_reference_model(project)
    temp_log = output / "filter_geometry.jsonl.partial"
    with temp_log.open("w") as log:
        measures = {}
        for label, run, actions in (("D_hysteresis", d, uniform), ("E_lateral_priority", e, priority)):
            print(f"FILTER_GEOMETRY {label} 1001 frames", flush=True)
            measures[label] = describe(label, run, geometry, model, axis, log)
            measures[label]["phase_counts"] = dict(Counter(r["phase"] for r in actions))
            measures[label]["retreat_entries"] = [
                row["control"] for prev, row in zip(actions, actions[1:])
                if prev["phase"] != "retreat" and row["phase"] == "retreat"
            ]
            lateral_change = [
                after["worst_lateral_mm"] - before["worst_lateral_mm"]
                for before, after in zip(actions, actions[1:]) if before["phase"] == "advance"
            ]
            if actions[-1]["phase"] == "advance":
                lateral_change.append(run[1][-1]["worst_align_dist_mm"] - actions[-1]["worst_lateral_mm"])
            measures[label]["mean_lateral_change_per_advance_mm"] = (
                float(np.mean(lateral_change)) if lateral_change else None
            )
    temp_log.replace(output / "filter_geometry.jsonl")
    result = dict(
        status="complete", protocol="one matched nominal seed-0 case",
        checkpoint_sha256=d[0]["checkpoint_sha256"], baseline=str(baseline), filtered=str(output),
        reference_overlap_tolerance_mm3=GEOMETRY_TOL,
        late_stall_rule="Native failure and net axial gain below 1 mm from control 80 to control 100, including retreat",
        force_damage_limit_N=None, first_budget_change_control=first_budget_change,
        first_phase_difference=divergence, checked_prefix_controls=prefix,
        matched_prefix_before_budget_change=common_prefix, cases=measures,
    )
    save(output / "filter_comparison.json", result)
    print("LATERAL_PRIORITY_COMPARISON " + json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    project, reference, baseline, output = (p.resolve() for p in (
        args.project_dir, args.reference_evaluation, args.baseline, args.output_dir))
    require(project / "runs/diagnostics" in output.parents
            and all(p != output and p not in output.parents and output not in p.parents
                    for p in (baseline, reference)), "Use a separate project diagnostics directory")
    if not args.compare_only:
        # Preflight the read-only dependencies before allocating a simulation.
        load_geometry(project)
        run_filtered(project, reference, baseline, output)
    compare(project, baseline, output)


if __name__ == "__main__":
    main()

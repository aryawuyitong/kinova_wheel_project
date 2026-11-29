"""Same saved measurement definitions, with a declared 110-control horizon.

Late progress uses the last 20 controls (90 to 110). Original 100-control
outcomes remain in their immutable source archive and comparison table.
"""
import json
import numpy as np
GEOMETRY_TOL=.001
STALL_PROGRESS_MM=1.

def describe_horizon(label, run, geometry, model, axis, geometry_log):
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
    late_advance = float(advance[-1] - advance[-21])
    success = final["native_success"]
    return dict(
        native_success_at_end=success, first_native_success_control=first_success,
        best_worst_depth_mm=min(f["worst_depth_mm"] for f in frames[1:]),
        worst_depth_at_end_mm=final["worst_depth_mm"],
        worst_lateral_at_end_mm=final["worst_align_dist_mm"],
        wheel_axial_advance_mm=float(advance[-1]), axial_advance_controls_91_110_mm=late_advance,
        late_stall_flag=(not success and late_advance < STALL_PROGRESS_MM),
        first_nonzero_hub_force_sample=first_force, peak_hub_net_force_N=float(hub_force.max()),
        peak_leg_net_force_N=float(leg_force.max()), hub_force_magnitude_integral_Ns=float(hub_force.sum() / 200),
        reference_overlap_above_tol_frames=above, peak_reference_overlap_mm3=peak,
        valid_geometry_frames=known, unknown_geometry_frames=len(raw)+1-known,
    )


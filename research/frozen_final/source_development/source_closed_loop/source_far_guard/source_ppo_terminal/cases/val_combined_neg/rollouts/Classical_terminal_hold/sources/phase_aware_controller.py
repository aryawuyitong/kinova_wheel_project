"""Development V2: admit gradual learned alignment outside the existing standoff.

The original controller's phases, candidate order, classical fallback, numerical
configuration and geometry screen remain intact. Only the learned near-candidate
admission policy changes. This is an empirical development rule, not a safety
certificate or a promise of successful insertion.
"""
from __future__ import annotations

import copy
import numpy as np

from runtime_filter import Controller, estimate_from_pose


POLICY_SPEC = {
    "version": "phase_aware_learned_alignment_v2",
    "change_scope": "Near learned candidate admission only; existing phase machine and fallback retained",
    "geometry_required": "The unchanged 63-scenario geometry screen must pass before admission",
    "misaligned_rule": "Both nominal endpoint alignment errors must not increase; at least one must decrease",
    "misaligned_axial_rule": "Above standoff, sampled nominal wheel z must stay at or above existing standoff; below it, no further inward motion",
    "aligned_rule": "Original endpoint lateral/orientation and minimum inward release gates",
    "alignment_numerical_tolerance": 1e-6,
    "axial_numerical_tolerance_mm": 1e-6,
    "tolerance_provenance": "Fixed numerical comparison tolerance, not fitted from trajectory outcomes",
    "standoff_provenance": "Unchanged realignment_standoff_mm in the frozen V1 controller configuration",
    "nominal_axial_sample_fractions": [0., .25, .5, .75, 1.],
    "input_scope": "Declared runtime TCP/joint/action packet and existing fixed calibration/CAD only",
    "trained_model_changed": False,
    "geometry_screen_changed": False,
    "classical_fallback_changed": False,
    "safety_guarantee": False,
}


def phase_alignment_gate(current_state, predicted_endpoint_state, config, predicted_min_wheel_z_mm=None):
    """Pure nominal policy diagnostic; callers must independently require geometry.

    Supplying endpoint z alone does not check intermediate axial samples. The
    live controller supplies the minimum of all five fixed nominal fractions.
    This function reads no observations, simulator objects or model weights.
    """
    current, predicted = current_state, predicted_endpoint_state
    keys = ("estimated_worst_lateral_mm", "estimated_orientation_error_deg", "estimated_wheel_z_mm")
    if not all(np.isfinite(float(state[key])) for state in (current, predicted) for key in keys):
        raise ValueError("Nonfinite nominal admission state")
    tolerance = POLICY_SPEC["alignment_numerical_tolerance"]
    lateral_gain = float(current[keys[0]] - predicted[keys[0]])
    orientation_gain = float(current[keys[1]] - predicted[keys[1]])
    alignment_improves = (lateral_gain >= -tolerance and orientation_gain >= -tolerance and
                          (lateral_gain > tolerance or orientation_gain > tolerance))
    minimum_allowed_z = min(float(current[keys[2]]), float(config["realignment_standoff_mm"]))
    minimum_predicted_z = float(predicted[keys[2]] if predicted_min_wheel_z_mm is None else predicted_min_wheel_z_mm)
    if not np.isfinite(minimum_predicted_z):
        raise ValueError("Nonfinite nominal minimum axial position")
    axial_clear = minimum_predicted_z >= minimum_allowed_z - POLICY_SPEC["axial_numerical_tolerance_mm"]
    passed = bool(alignment_improves and axial_clear)
    result = dict(
        passed=passed,
        admission_rule="progressive_alignment_with_existing_standoff",
        admission_passed=passed,
        predicted_lateral_gain_mm=lateral_gain,
        predicted_orientation_gain_deg=orientation_gain,
        predicted_minimum_wheel_z_mm=minimum_predicted_z,
        minimum_allowed_wheel_z_mm=minimum_allowed_z,
        predicted_alignment_improves=bool(alignment_improves),
        predicted_axial_standoff_preserved=bool(axial_clear),
        intermediate_axial_samples_supplied=predicted_min_wheel_z_mm is not None,
    )
    if not passed:
        result["reason"] = ("progressive_alignment_rejection" if not alignment_improves else
                            "misaligned_standoff_crossing_rejection")
    return result


class PhaseAwareController(Controller):
    """Use an isolated first-candidate context without modifying V1 sources."""

    @staticmethod
    def policy_spec():
        return copy.deepcopy(POLICY_SPEC)

    def decide(self, obs, *, residual_arm=None):
        self._learned_check_pending = residual_arm is not None
        try:
            result = super().decide(obs, residual_arm=residual_arm)
            result["candidate_admission_policy"] = POLICY_SPEC["version"]
            return result
        finally:
            self._learned_check_pending = False

    def _check(self, obs, action, *, alignment_release=False):
        learned = bool(getattr(self, "_learned_check_pending", False))
        self._learned_check_pending = False
        try:
            action = np.asarray(action, dtype=float)
            check = dict(self.geometry_screen.screen(obs, action))
            if type(check.get("passed")) is not bool:
                raise ValueError("Geometry screen omitted a Boolean passed flag")
            check.update(
                geometry_passed=check["passed"],
                geometry_status=check.get("status"),
                geometry_reason=check.get("reason"),
                alignment_release_required=bool(alignment_release),
            )
            # Never overwrite a geometry rejection with a later policy reason.
            if not check["passed"]:
                check["admission_rule"] = "geometry_rejection_preserved"
                return check
            if not alignment_release:
                check["admission_rule"] = "unchanged_geometry_only_candidate"
                return check

            current = self.geometry_screen.estimated_state(obs)
            progressive = learned and not self._aligned(current)
            fractions = np.asarray(POLICY_SPEC["nominal_axial_sample_fractions"] if progressive else [1.])
            predicted_poses = self.geometry_screen.predict_wheel(obs, action, fractions)
            predicted_states = [estimate_from_pose(pose, self.fixture) for pose in predicted_poses]
            predicted = predicted_states[-1]
            inward = float(current["estimated_wheel_z_mm"] - predicted["estimated_wheel_z_mm"])
            check.update(predicted_endpoint_state=predicted, predicted_inward_mm=inward)
            if not progressive:
                check["admission_rule"] = "unchanged_strict_alignment_and_inward"
                passed = (self._aligned(predicted, release=True) and
                          inward >= self.config["minimum_release_inward_mm"])
                check["admission_passed"] = bool(passed)
                if not passed:
                    check.update(passed=False, reason="predicted_alignment_or_progress_rejection")
                return check

            minimum_predicted_z = min(float(state["estimated_wheel_z_mm"]) for state in predicted_states)
            check.update(phase_alignment_gate(current, predicted, self.config, minimum_predicted_z))
            return check
        except Exception as error:
            return dict(passed=False, status="unknown", reason=f"candidate_check_error:{type(error).__name__}:{error}")

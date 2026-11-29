"""Estimation-branch nominal-geometry feasibility diagnostic.

This is a different declared empirical method, not a robust replacement for the
failed global envelope. It keeps the frozen V2 phase/admission rules and changes
the grasp estimate used by both targeting and the nominal geometry screen.
"""
from __future__ import annotations

import copy

import numpy as np

from phase_aware_controller import PhaseAwareController
from runtime_filter import RuntimeObservation

NOMINAL_SCOPE = ('Current declared grasp point estimate only; no residual '
                 'uncertainty envelope, bounded-range guarantee or deployment claim')


def nominal_calibration(original):
    """Declare zero uncertainty for this named diagnostic, without changing CAD."""
    result = copy.deepcopy(original)
    envelope = result['empirical_envelope']
    envelope.update(translation_error_tcp_axis_bounds_mm={axis:dict(min=0., max=0.) for axis in 'xyz'},
        orientation_geodesic_radius_deg=0., validation_used_for_fitting=False,
        bound_type='Diagnostic nominal point; not a fitted residual envelope',
        diagnostic_nominal_only=True, uncertainty_scope=NOMINAL_SCOPE)
    return result


class EstimatedPoseController(PhaseAwareController):
    """Apply the same current pose estimate to classical targets and geometry."""

    @staticmethod
    def policy_spec():
        result = PhaseAwareController.policy_spec()
        result.update(source_phase_admission_policy=result['version'],
            version='estimated_pose_nominal_geometry_diagnostic',
            change_scope='Frozen V2 phase/admission rules with current learned grasp feedback and nominal geometry',
            geometry_required='The known-clear nominal learned-pose screen must pass at all five fixed fractions',
            geometry_screen_changed=True, phase_admission_rules_changed=False,
            current_grasp_estimate_updates_classical_target_and_screen=True,
            input_scope='Existing causal proprioceptive feature prefix, declared grasp estimator and fixed fixture/CAD',
            uncertainty_scope=NOMINAL_SCOPE, safety_guarantee=False)
        return result

    def __init__(self, fixture_world_p_qwxyz, calibration_json, geometry_screen,
                 *, pose_estimator, config=None):
        super().__init__(fixture_world_p_qwxyz, calibration_json, geometry_screen, config=config)
        self.pose_estimator = pose_estimator
        scenarios = np.asarray(geometry_screen._scenario_grasps, dtype=float)
        if (not np.all(np.asarray(geometry_screen._bounds_mm) == 0.)
                or float(geometry_screen._radius_deg) != 0.):
            raise ValueError('This diagnostic requires explicitly declared zero residual bounds')
        if (scenarios.ndim != 2 or scenarios.shape[1] != 7 or not len(scenarios)
                or not np.array_equal(scenarios, np.repeat(scenarios[:1], len(scenarios), axis=0))):
            raise ValueError('Nominal scenarios are not exact duplicates')
        self.original_duplicate_nominal_scenarios = int(len(scenarios))
        geometry_screen._scenario_grasps = scenarios[:1].copy()
        geometry_screen._bounds_mm = np.zeros((3, 2))
        geometry_screen._radius_deg = 0.
        geometry_screen._cache.clear()
        geometry_screen.parameters.update(screen_type='learned_pose_nominal_geometry_diagnostic',
            scenario_translations=1, scenario_rotations_per_translation=1, scenario_count=1,
            sampled_states_planned=5, uncertainty_scope=NOMINAL_SCOPE,
            duplicate_zero_scenarios_collapsed=self.original_duplicate_nominal_scenarios,
            nominal_pose_source=getattr(pose_estimator, 'estimator_kind', 'frozen_learned_grasp_mlp'),
            empirical_validation_coverage_reference=None,
            empirical_validation_coverage_source='No uncertainty coverage claim for nominal diagnostic')

    def update_estimated_grasp(self, grasp7):
        grasp = np.asarray(grasp7, dtype=float)
        if (grasp.shape != (7,) or not np.isfinite(grasp).all()
                or abs(float(np.linalg.norm(grasp[3:]))-1.) > 1e-3):
            raise ValueError('Invalid current estimated grasp')
        grasp = grasp.copy()
        grasp[3:] /= np.linalg.norm(grasp[3:])
        self.grasp = grasp.copy()
        self.geometry_screen._grasp = grasp.copy()
        self.geometry_screen._scenario_grasps = grasp[None, :].copy()
        # The inherited cache key lacks the grasp estimate; never reuse stale entries.
        self.geometry_screen._cache.clear()

    def _check(self, obs, action, *, alignment_release=False):
        result = super()._check(obs, action, alignment_release=alignment_release)
        status = result.get('geometry_status', result.get('status'))
        known_clear = status == 'clear' and result.get('unknown_geometry_states', 0) == 0
        if not known_clear:
            if result.get('passed') is True:
                result['reason'] = 'nominal_geometry_not_known_clear'
            result.update(passed=False, geometry_passed=False)
        result['uncertainty_scope'] = NOMINAL_SCOPE
        return result

    def decide_from_features(self, obs, features90, *, residual_arm=None):
        if type(obs) is not RuntimeObservation:
            return self.decide(obs, residual_arm=residual_arm)
        try:
            estimate = self.pose_estimator.estimate(features90)
            self.update_estimated_grasp(estimate['grasp_p_qwxyz'])
        except Exception as error:
            return dict(executed_arm=[0.]*6, decision='fallback_invalid_pose_estimate', phase='invalid',
                selected_check=dict(passed=False, status='unknown',
                    reason=f'pose_estimate_error:{type(error).__name__}:{error}'),
                candidate_checks={}, estimated_state=None, runtime_grasp_estimate=None,
                fallback_not_guaranteed_safe=True, guarantee='None', uncertainty_scope=NOMINAL_SCOPE)
        decision = self.decide(obs, residual_arm=residual_arm)
        if decision.get('estimated_state') is not None:
            decision['estimated_state']['state_source'] = ('Runtime TCP composed with fixed training-reset calibration'
                if estimate.get('estimator_kind') == 'fixed_calibration' else
                'Runtime TCP composed with current frozen learned grasp estimate')
        decision.update(runtime_grasp_estimate=estimate, uncertainty_scope=NOMINAL_SCOPE,
            runtime_method_version='estimated_pose_nominal_diagnostic',
            target_grasp_updated_p_qwxyz=self.grasp.tolist(),
            screen_nominal_grasp_p_qwxyz=self.geometry_screen._grasp.tolist(),
            bounded_range_guarantee=False, true_state_used_for_decision=False)
        return decision

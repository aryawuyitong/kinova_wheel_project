"""Synthetic guard tests; no trained weights, geometry engine or physics."""
from __future__ import annotations

import copy
import unittest
import numpy as np

from far_progress_controller import FarProgressController,GUARD_VERSION
from terminal_hold_controller import TerminalHoldController
from runtime_filter import RuntimeObservation,DEFAULT_CONFIG


class FakeScreen:
    def __init__(self,current_z=.1,predicted_z=0.,status='clear',passed=True,cached=True):
        self.current_z=current_z;self.predicted_z=predicted_z
        self.status=status;self.passed=passed;self.cached=cached
        self.predict_calls=0;self.estimate_calls=0;self.raise_prediction=False

    def screen(self,obs,action):
        value=dict(passed=self.passed,status=self.status,reason='synthetic_geometry',
            unknown_geometry_states=1 if self.status=='unknown' else 0)
        if self.cached:
            value['endpoint_wheel_pose_p_qwxyz']=[0.,0.,self.predicted_z/1000.,1.,0.,0.,0.]
        return value

    def estimated_state(self,obs):
        self.estimate_calls+=1
        if self.raise_prediction:raise ValueError('synthetic_prediction_failure')
        return dict(estimated_wheel_z_mm=self.current_z,estimated_worst_lateral_mm=0.,
                    estimated_orientation_error_deg=0.)

    def predict_wheel(self,obs,action,fractions):
        self.predict_calls+=1
        if self.raise_prediction:raise ValueError('synthetic_prediction_failure')
        return np.asarray([[0.,0.,self.predicted_z/1000.,1.,0.,0.,0.] for _ in fractions])


class GuardTests(unittest.TestCase):
    def controller(self,screen=None,phase='ppo',pending=True):
        c=FarProgressController.__new__(FarProgressController)
        c.geometry_screen=screen if screen is not None else FakeScreen()
        c.fixture=np.asarray([0.,0.,0.,1.,0.,0.,0.]);c.config=dict(DEFAULT_CONFIG)
        c.phase=phase;c._learned_check_pending=pending
        return c

    def obs(self):
        return RuntimeObservation(tcp_world_p_qwxyz=(0.,0.,0.,1.,0.,0.,0.),
            joint_positions=(0.,)*13,previous_arm=(0.,)*6,ppo_arm=(0.,)*6)

    def check(self,c,near=False):
        return c._check(self.obs(),np.zeros(6),alignment_release=near)

    def parent_check(self,c,near=False):
        return TerminalHoldController._check(c,self.obs(),np.zeros(6),alignment_release=near)

    def test_exact_existing_threshold_and_positive_progress_pass(self):
        for current_z in (.1,.2):
            c=self.controller(FakeScreen(current_z=current_z,predicted_z=0.))
            result=self.check(c)
            self.assertTrue(result['passed'])
            self.assertEqual(result['minimum_predicted_inward_mm'],DEFAULT_CONFIG['minimum_release_inward_mm'])
            self.assertTrue(result['approach_progress_guard_applied'])
            self.assertFalse(c._learned_check_pending)

    def test_captures_pending_before_parent_consumes_it(self):
        c=self.controller(FakeScreen(current_z=0.,predicted_z=0.))
        result=self.check(c)
        self.assertFalse(c._learned_check_pending)
        self.assertFalse(result['passed'])
        self.assertEqual(result['reason'],'approach_learned_inward_below_existing_minimum')

    def test_zero_outward_and_below_threshold_are_rejected(self):
        for current_z,predicted_z in ((0.,0.),(0.,.1),(.099,0.)):
            result=self.check(self.controller(FakeScreen(current_z,predicted_z)))
            self.assertFalse(result['passed'])
            self.assertFalse(result['approach_progress_guard_passed'])
            self.assertTrue(result['geometry_passed'])

    def test_alignment_retreat_and_hold_phases_keep_parent_results(self):
        for phase in ('align','retreat','advance','hold_estimated_target','terminal_hold'):
            left=self.controller(FakeScreen(current_z=100.,predicted_z=100.),phase=phase)
            right=self.controller(FakeScreen(current_z=100.,predicted_z=100.),phase=phase)
            with self.subTest(phase=phase):
                self.assertEqual(self.check(left),self.parent_check(right))
                self.assertEqual(left.geometry_screen.estimate_calls,0)

    def test_original_half_classical_and_terminal_candidates_are_exempt(self):
        c=self.controller(FakeScreen(current_z=100.,predicted_z=101.),pending=False)
        expected=self.parent_check(self.controller(FakeScreen(current_z=100.,predicted_z=101.),pending=False))
        self.assertEqual(self.check(c),expected)
        self.assertEqual(c.geometry_screen.estimate_calls,0)

    def test_near_learned_check_is_identical_to_parent(self):
        c=self.controller();expected=self.parent_check(self.controller(),near=True)
        self.assertEqual(self.check(c,near=True),expected)

    def test_geometry_rejection_and_unknown_are_not_promoted(self):
        for status in ('unknown','overlap','invalid_input'):
            left=self.controller(FakeScreen(status=status,passed=False))
            right=self.controller(FakeScreen(status=status,passed=False))
            with self.subTest(status=status):
                self.assertEqual(self.check(left),self.parent_check(right))
                self.assertEqual(left.geometry_screen.estimate_calls,0)
                self.assertEqual(left.geometry_screen.predict_calls,0)

    def test_unresolved_prediction_rejects_without_erasing_geometry(self):
        s=FakeScreen();s.raise_prediction=True
        result=self.check(self.controller(s))
        self.assertFalse(result['passed'])
        self.assertEqual(result['status'],'unknown')
        self.assertTrue(result['geometry_passed'])
        self.assertEqual(result['geometry_status'],'clear')

    def test_cached_endpoint_and_frozen_predictor_fallback_agree(self):
        a=self.controller(FakeScreen(cached=True));b=self.controller(FakeScreen(cached=False))
        left,right=self.check(a),self.check(b)
        self.assertEqual(left['predicted_inward_mm'],right['predicted_inward_mm'])
        self.assertEqual(a.geometry_screen.predict_calls,0)
        self.assertEqual(b.geometry_screen.predict_calls,1)

    def test_metadata_copy_does_not_change_terminal_or_frozen_defaults(self):
        before=copy.deepcopy(DEFAULT_CONFIG)
        self.assertEqual(FarProgressController.terminal_spec(),TerminalHoldController.terminal_spec())
        spec=FarProgressController.guard_spec();spec['version']='changed'
        self.assertEqual(FarProgressController.guard_spec()['version'],GUARD_VERSION)
        self.assertEqual(FarProgressController.policy_spec()['version'],GUARD_VERSION)
        self.assertEqual(DEFAULT_CONFIG,before)


if __name__=='__main__':unittest.main()

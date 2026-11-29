"""Synthetic terminal-controller checks; no physics, neural model or CAD."""
import copy
import unittest
import numpy as np
from estimated_pose_controller import EstimatedPoseController
from runtime_filter import RuntimeObservation,estimate_from_pose
from terminal_hold_controller import TerminalHoldController

IDENTITY=[0.,0.,0.,1.,0.,0.,0.]
CALIBRATION={'calibration':{'position_TCP_W_m':[0.,0.,0.],'quaternion_TCP_W_wxyz':[1.,0.,0.,0.]}}

class Estimator:
    estimator_kind='training_mean'

class Screen:
    robot_root_world_p_qwxyz=IDENTITY
    def __init__(self):
        self._bounds_mm=np.zeros((3,2));self._radius_deg=0.
        self._scenario_grasps=np.asarray([IDENTITY]);self._grasp=np.asarray(IDENTITY)
        self._cache={};self.parameters={};self.reject=False
    def estimated_state(self,obs):
        result=estimate_from_pose(obs.tcp_world_p_qwxyz,IDENTITY)
        result['estimated_worst_depth_mm']=abs(obs.tcp_world_p_qwxyz[2])*1000
        return result
    def screen(self,obs,action):
        return dict(passed=not self.reject,status='unknown' if self.reject else 'clear',
            reason='synthetic_unknown' if self.reject else 'synthetic_clear',unknown_geometry_states=int(self.reject),
            max_sampled_overlap_mm3=None if self.reject else 0.)
    def predict_wheel(self,obs,action,fractions):
        result=np.tile(np.asarray(obs.tcp_world_p_qwxyz),(len(fractions),1))
        result[:,:3]+=np.asarray(fractions)[:,None]*.025*np.asarray(action)[:3]
        return result

def packet(z=.005,x=0.):
    return RuntimeObservation((x,0.,z,1.,0.,0.,0.),(0.,)*13,(0.,)*6,(0.,0.,-.05,0.,0.,0.))

def make(kind=TerminalHoldController):return kind(IDENTITY,CALIBRATION,Screen(),pose_estimator=Estimator())

class Tests(unittest.TestCase):
    def test_first_hold_is_zero_and_target_is_observable_tcp(self):
        controller=make();obs=packet();result=controller.decide(obs)
        self.assertEqual(result['executed_arm'],[0.]*6)
        self.assertEqual(result['decision'],'terminal_active_hold')
        self.assertEqual(result['terminal_hold_state']['target_tcp_world_p_qwxyz'],list(obs.tcp_world_p_qwxyz))
        self.assertFalse(result['selected_check']['alignment_release_required'])
    def test_hold_corrects_drift_without_moving_target(self):
        controller=make();controller.decide(packet());target=controller.terminal_target_tcp.copy()
        result=controller.decide(packet(x=.001))
        self.assertAlmostEqual(result['executed_arm'][0],-.028)
        np.testing.assert_array_equal(target,controller.terminal_target_tcp)
    def test_above_entry_gate_matches_original_controller(self):
        current,old=make(),make(EstimatedPoseController)
        a,b=current.decide(packet(z=.0061)),old.decide(packet(z=.0061))
        for key in ('executed_arm','decision','phase','selected_check','candidate_checks','estimated_state'):
            self.assertEqual(a[key],b[key])
        self.assertFalse(a['terminal_hold_state']['active'])
    def test_unknown_geometry_is_unresolved_fallback(self):
        controller=make();controller.geometry_screen.reject=True
        result=controller.decide(packet())
        self.assertEqual(result['decision'],'terminal_fallback_zero_unresolved')
        self.assertTrue(result['fallback_not_guaranteed_safe'])
        self.assertFalse(result['selected_check']['passed'])
    def test_invalid_input_preserves_explicit_fallback(self):
        result=make().decide({'true_wheel_pose':IDENTITY})
        self.assertEqual(result['decision'],'fallback_invalid_input')
    def test_nonfinite_terminal_state_does_not_admit_motion(self):
        controller=make();original=controller.geometry_screen.estimated_state
        def invalid(obs):
            result=original(obs);result['estimated_worst_depth_mm']=float('nan');return result
        controller.geometry_screen.estimated_state=invalid
        result=controller.decide(packet())
        self.assertEqual(result['decision'],'terminal_fallback_unknown_state')
        self.assertFalse(result['selected_check']['passed'])

if __name__=='__main__':unittest.main()

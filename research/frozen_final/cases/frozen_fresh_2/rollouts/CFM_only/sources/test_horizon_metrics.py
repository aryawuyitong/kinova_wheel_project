"""Synthetic saved-measurement arithmetic; no physics or CAD engine."""
import io
import unittest
import numpy as np
from horizon_metrics import describe_horizon

class FakeGeometry:
    def __init__(self,invalid_first=False):self.calls=0;self.invalid_first=invalid_first
    def measure_reference_frame(self,*_args):
        self.calls+=1
        return dict(geometry_valid=not(self.invalid_first and self.calls==1),reference_total_wheel_hub_overlap_mm3=0.)

def fixture(success=False):
    frames=[dict(step=k,native_success=success and k>=101,worst_depth_mm=120.-k,
        worst_align_dist_mm=.5,wheel_pose_p_qwxyz=[0.,0.,.12-k*.001,1.,0.,0.,0.]) for k in range(111)]
    raw=np.zeros((1100,27));reset=np.zeros(21)
    for start in (0,7,14):raw[:,start+3]=1.;reset[start+3]=1.
    return {},frames,raw,reset

class MetricsTests(unittest.TestCase):
    def test_1101_geometry_states_have_no_negative_unknown_count(self):
        m=describe_horizon('synthetic',fixture(),FakeGeometry(),None,np.array([0,0,1.]),io.StringIO())
        self.assertEqual((m['valid_geometry_frames'],m['unknown_geometry_frames']),(1101,0))
        self.assertNotIn('axial_advance_controls_81_100_mm',m)
        self.assertAlmostEqual(m['axial_advance_controls_91_110_mm'],20.)
        self.assertFalse(m['native_success_at_end']);self.assertFalse(m['late_stall_flag'])
    def test_unknown_is_retained_in_horizon_measurements(self):
        m=describe_horizon('synthetic',fixture(),FakeGeometry(True),None,np.array([0,0,1.]),io.StringIO())
        self.assertEqual((m['valid_geometry_frames'],m['unknown_geometry_frames']),(1100,1))
    def test_new_success_does_not_change_the_control100_flag(self):
        run=fixture(True);m=describe_horizon('synthetic',run,FakeGeometry(),None,np.array([0,0,1.]),io.StringIO())
        self.assertFalse(run[1][100]['native_success'])
        self.assertTrue(m['native_success_at_end']);self.assertEqual(m['first_native_success_control'],101)

if __name__=='__main__':unittest.main()

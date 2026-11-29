"""Synthetic standard-library tests; no real models, simulation or SSH."""
from pathlib import Path
import math
import struct
import tempfile
import unittest
from verify_training_mean import (read_npy, independent_metrics, verify_snapshot,
    digest, INDEX, validate_force_timing, training_mean)


def write_npy(path, values):
    header = repr({'descr': '<f4', 'fortran_order': False, 'shape': (1, 1, 27)})+'\n'
    path.write_bytes(b'\x93NUMPY\x01\x00'+struct.pack('<H', len(header))+header.encode()+
        struct.pack('<27f', *values))


class BackupTests(unittest.TestCase):
    def manifest(self):
        return dict(channels=['unused']*21+[f'{p}_force_{a}_N' for p in ('hub', 'leg') for a in 'xyz'],
            sim_freq=200, control_freq=20, physics_dt_s=1./200)

    def test_dt_accepts_only_exact_double_or_rounded_float32(self):
        value = self.manifest()
        self.assertEqual(validate_force_timing(value)['encoding'], 'float64_canonical')
        value['physics_dt_s'] = struct.unpack('<f', struct.pack('<f', 1./200))[0]
        self.assertGreater(abs(value['physics_dt_s']-1./200), 1e-12)
        self.assertEqual(validate_force_timing(value)['encoding'], 'float32_rounded')
        for wrong in (0.005+1e-12, 0.005-1e-12, math.nextafter(0.005, math.inf),
            0.004, 0.01, float('nan'), float('inf'), '0.005', True):
            with self.subTest(wrong=wrong):
                value['physics_dt_s'] = wrong
                with self.assertRaises(ValueError):
                    validate_force_timing(value)

    def test_force_channels_and_frequencies_stay_strict(self):
        for key, wrong in (('sim_freq', 201), ('control_freq', 10)):
            value = self.manifest(); value[key] = wrong
            with self.assertRaises(ValueError): validate_force_timing(value)
        for index in (21, 24, 26):
            value = self.manifest(); value['channels'][index] = 'wrong_force_channel'
            with self.assertRaises(ValueError): validate_force_timing(value)
        value = self.manifest(); value['channels'] = value['channels'][:-1]
        with self.assertRaises(ValueError): validate_force_timing(value)

    def test_finite_numeric_npy_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sample.npy'; write_npy(path, list(range(27)))
            self.assertEqual(read_npy(path, (1, 1, 27))[0][-1], 26.)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError): read_npy(path, (1, 1, 27))
            write_npy(path, [float('nan')]+[0.]*26)
            with self.assertRaises(ValueError): read_npy(path, (1, 1, 27))

    def test_metrics_keep_unknown_geometry_grasp_losses_and_terminal_streak(self):
        frames = [dict(step=k, native_success=k >= 98, is_grasped=0 < k < 99,
            wheel_pose_p_qwxyz=[0, 0, -.001*k, 1, 0, 0, 0],
            worst_depth_mm=100-k, worst_align_dist_mm=.5) for k in range(101)]
        raw = [[0.]*21+[3., 4., 0.]+[0., 0., 12.] for _ in range(1000)]
        geometry = [dict(physics_sample=k, geometry_valid=True,
            reference_total_wheel_hub_overlap_mm3=0.) for k in range(1001)]
        geometry[1]['geometry_valid'] = False
        geometry[2]['reference_total_wheel_hub_overlap_mm3'] = .01
        metric = independent_metrics(frames, raw, geometry, [0, 0, 0, 1, 0, 0, 0])
        self.assertTrue(metric['native_success_at_end'])
        self.assertFalse(metric['final_is_grasped'])
        self.assertEqual(metric['grasp_loss_controls'], [99, 100])
        self.assertEqual(metric['grasp_loss_control_count'], 2)
        self.assertEqual(metric['terminal_native_success_streak_controls'], 3)
        self.assertEqual(metric['unknown_geometry_frames'], 1)
        self.assertEqual(metric['reference_overlap_above_tol_frames'], 1)
        self.assertEqual(metric['peak_hub_net_force_N'], 5.)
        self.assertEqual(metric['peak_leg_net_force_N'], 12.)
        self.assertEqual(metric['hub_force_magnitude_integral_Ns'], 25.)
        self.assertAlmostEqual(metric['axial_advance_controls_81_100_mm'], 20.)
        self.assertFalse(metric['late_stall_flag'])

    def test_family_weighted_markley_mean_ignores_quaternion_sign(self):
        q = math.sqrt(.5)
        poses = [[0., 0., 0., 1., 0., 0., 0.], [0., 0., 0., -1., 0., 0., 0.],
            [2., 0., 0., q, 0., 0., q]]
        mean = training_mean(poses, ['a', 'a', 'b'])
        self.assertAlmostEqual(mean[0], 1.)
        self.assertAlmostEqual(mean[3], math.cos(math.pi/8))
        self.assertAlmostEqual(mean[6], math.sin(math.pi/8))

    def test_snapshot_rejects_extra_files_tampering_and_wrong_anchor(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); path = root/'data.txt'; path.write_text('recorded\n')
            index = root/INDEX; index.write_text(digest(path)+'  data.txt\n'); anchor = digest(index)
            self.assertEqual(set(verify_snapshot(root, anchor)), {'data.txt'})
            with self.assertRaises(ValueError): verify_snapshot(root, '0'*64)
            extra = root/'extra.txt'; extra.write_text('unexpected')
            with self.assertRaises(ValueError): verify_snapshot(root, anchor)
            extra.unlink(); path.write_text('changed')
            with self.assertRaises(ValueError): verify_snapshot(root, anchor)


if __name__ == '__main__': unittest.main()

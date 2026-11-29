"""Synthetic backup-integrity checks; no model inference or physical rollouts."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import saved_measurement_checks as measured
from verify_cfm_closed_loop import verify_actor_execution, verify_metrics, verify_snapshot


def synthetic_actor_records():
    frames = []
    for k in range(101):
        native = [k * .0001, 0., .1, 1., 0., 0., 0.]
        frames.append(dict(step=k, observation=native, tcp_pose_p_qwxyz=native,
            joint_positions=[0.] * 13, action=None))
    actions, actors, cfm, trace, controls = [], [], [], [], []
    previous = [0.] * 6
    for k in range(100):
        pre = [.1, -.1, -.2, 0., 0., 0., 1.3]
        proposal = [.1, -.1, -.2, 0., 0., 0., .8]
        features = []
        for lag in range(3):
            state = k-lag
            if state < 0:
                features += [0.] * 28
            else:
                features += frames[state]['observation'] + frames[state]['joint_positions']
                features += actions[state-1]['executed_action'][:6] if state else [0.] * 6
                features += [1., float(state >= 1)]
        features = list(map(measured.f32, features + proposal[:6]))
        actions.append(dict(control=k+1, proposer='CFM', native_actor_input=frames[k]['observation'],
            proposal_action=proposal.copy(), ppo_proposal=proposal.copy(), executed_action=proposal.copy(),
            executed_arm=proposal[:6], learned_residual_arm=None, runtime_features_90=features,
            runtime_observation=dict(tcp_world_p_qwxyz=frames[k]['tcp_pose_p_qwxyz'],
                joint_positions=frames[k]['joint_positions'], previous_arm=previous.copy(), ppo_arm=proposal[:6])))
        actors.append(dict(control=k+1, input_unchanged=True, actor_input=frames[k]['observation'],
            environment_observation=frames[k]['observation']))
        cfm.append(dict(control=k+1, native_observation7=frames[k]['observation'], noise_seed=785001+k,
            initial_noise7=[.2] * 7, pre_clip_action7=pre,
            clipped_proposal7=[.1, -.1, -.2, 0., 0., 0., 1.],
            native_action_low7=[-1.] * 6 + [0.], native_action_high7=[1.] * 6 + [.8],
            native_clipped_proposal7=proposal.copy()))
        trace.append(dict(control_id=k+1, raw_action=pre.copy(), action=proposal.copy(),
            observation_before=frames[k]['observation'], observation_after=frames[k+1]['observation']))
        controls.append(dict(control_id=k+1, action_at_wrapper=[proposal.copy()]))
        frames[k+1]['action'] = proposal.copy()
        previous = proposal[:6]
    return frames, actions, actors, cfm, trace, controls


def write_npy(path, values, shape, dtype='<f4'):
    header = repr(dict(descr=dtype, fortran_order=False, shape=shape)).encode('ascii')
    header += b' ' * ((16-(10+len(header)+1)%16)%16) + b'\n'
    Path(path).write_bytes(b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header
        + struct.pack('<' + str(len(values)) + 'f', *values))


class Tests(unittest.TestCase):
    def test_native_gripper_bounds_are_distinct_from_model_clip(self):
        records = synthetic_actor_records()
        report = verify_actor_execution(*records, 'CFM_only')
        self.assertEqual(report['changed_arm_controls'], 0)
        self.assertEqual(len(report['noise_seeds']), 100)
        self.assertEqual(records[3][0]['clipped_proposal7'][6], 1.)
        self.assertEqual(records[1][0]['proposal_action'][6], .8)

    def test_privileged_condition_noise_seed_and_wrong_wrapper_rejected(self):
        for mutation in ('condition', 'seed', 'execution'):
            records = synthetic_actor_records()
            if mutation == 'condition':
                records[3][0]['native_observation7'] = [999.] * 7
            elif mutation == 'seed':
                records[3][0]['noise_seed'] += 1
            else:
                records[5][0]['action_at_wrapper'][0][0] += .01
            with self.assertRaises(ValueError):
                verify_actor_execution(*records, 'CFM_only')

    def test_current_proposal_and_actual_history_are_bound(self):
        records = synthetic_actor_records()
        records[1][25]['runtime_observation']['previous_arm'][2] = .7
        with self.assertRaisesRegex(ValueError, 'causal'):
            verify_actor_execution(*records, 'CFM_only')
        records = synthetic_actor_records()
        records[1][25]['runtime_features_90'][84] += .01
        with self.assertRaisesRegex(ValueError, 'history'):
            verify_actor_execution(*records, 'CFM_only')

    def test_float32_physics_period_accepted_but_wrong_period_rejected(self):
        manifest = dict(channels=['pose'] * 21 + [f'{p}_force_{a}_N' for p in ('hub', 'leg') for a in 'xyz'],
            sim_freq=200, control_freq=20, physics_dt_s=struct.unpack('<f', struct.pack('<f', .005))[0])
        result = measured.validate_force_timing(manifest)
        self.assertEqual(result['canonical_physics_dt_s'], .005)
        manifest['physics_dt_s'] = .0051
        with self.assertRaises(ValueError):
            measured.validate_force_timing(manifest)

    def test_npy_shape_and_nonfinite_values_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary) / 'sample.npy'
            write_npy(p, [0.] * 27, (1, 1, 27))
            self.assertEqual(len(measured.read_npy(p, (1, 1, 27))), 1)
            with self.assertRaises(ValueError):
                measured.read_npy(p, (2, 1, 27))
            write_npy(p, [float('nan')] + [0.] * 26, (1, 1, 27))
            with self.assertRaises(ValueError):
                measured.read_npy(p, (1, 1, 27))

    def test_unknown_geometry_cannot_be_promoted_to_successful_task_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            folder = run / 'measurements/evaluation'
            folder.mkdir(parents=True)
            pose = [0., 0., 0., 1., 0., 0., 0.]
            (folder / 'resets.jsonl').write_text(json.dumps(dict(poses_p_qwxyz=[[pose + pose + pose]])) + '\n')
            raw = [tuple(pose + pose + pose + [0.] * 6)] * 1000
            frames = [dict(step=k, native_success=True, is_grasped=k>0, worst_depth_mm=0.,
                worst_align_dist_mm=0., wheel_pose_p_qwxyz=pose, hub_pose_p_qwxyz=pose, leg_pose_p_qwxyz=pose)
                for k in range(101)]
            geometry = [dict(physics_sample=k, geometry_valid=k!=500,
                reference_total_wheel_hub_overlap_mm3=0. if k!=500 else None) for k in range(1001)]
            (run / 'reference_geometry.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in geometry))
            metric = measured.independent_metrics(frames, raw, geometry, pose)
            metric.update(task_acceptance_passed=False, zero_measured_contact_force=True,
                native_success_without_sampled_overlap=None, force_damage_limit_N=None)
            with patch.object(measured, 'physics_rows', return_value=raw):
                result = verify_metrics(run, frames, metric, pose)
                self.assertEqual(result['unknown_geometry_frames'], 1)
                metric['task_acceptance_passed'] = True
                with self.assertRaises(ValueError):
                    verify_metrics(run, frames, metric, pose)

    def test_snapshot_mutation_and_extra_file_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'record.txt').write_text('source')
            sha = hashlib.sha256((root / 'record.txt').read_bytes()).hexdigest()
            index = root / 'index.sha256'
            index.write_text(sha + '  record.txt\n')
            anchor = hashlib.sha256(index.read_bytes()).hexdigest()
            verify_snapshot(root, index.name, anchor)
            (root / 'extra.txt').write_text('unbound')
            with self.assertRaises(ValueError):
                verify_snapshot(root, index.name, anchor)
            (root / 'extra.txt').unlink()
            (root / 'record.txt').write_text('changed')
            with self.assertRaises(ValueError):
                verify_snapshot(root, index.name, anchor)


if __name__ == '__main__':
    unittest.main()

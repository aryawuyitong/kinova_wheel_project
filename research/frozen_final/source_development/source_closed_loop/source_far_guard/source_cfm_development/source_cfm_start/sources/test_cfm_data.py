"""Synthetic policy-data contract tests; no neural model or simulation."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from data_export import fit_train_normalization, reconstruct_split


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def fixture(root):
    run = root / 'collection/cases/train_synthetic/rollout'
    frames = [dict(event='frame', step=k, observation=[k / 1000., 0., .1, 1., 0., 0., 0.]) for k in range(101)]
    action_rows = [dict(control=k, executed_action=[.1, 0., 0., 0., 0., 0., .2],
        ppo_proposal=[-.9] * 7, actor_input=[99.] * 7) for k in range(1, 101)]
    observed = [dict(control_id=k, action_at_wrapper=[action_rows[k-1]['executed_action']]) for k in range(1, 101)]
    write_rows(run / 'rollout.jsonl', frames)
    write_rows(run / 'filter_actions.jsonl', action_rows)
    write_rows(run / 'measurements/evaluation/controls.jsonl', observed)
    x = np.zeros((100, 90), dtype=np.float32)
    x[:, :7] = np.asarray([r['observation'] for r in frames[:-1]], dtype=np.float32)
    x[:, 84:] = -.9
    arrays = dict(X=x, teacher_arm=np.asarray([r['executed_action'][:6] for r in action_rows], dtype=np.float32),
        control=np.arange(1, 101, dtype=np.int32))
    index = [dict(split='train', teacher_eligible='True', teacher_row=str(k-1),
        case_id='train_synthetic', family='train_synthetic', control=str(k), pre_action_frame=str(k-1),
        role='offline_oracle_teacher_target') for k in range(1, 101)]
    return run, arrays, index


class Tests(unittest.TestCase):
    def test_absolute_actions_and_native_pre_action_condition(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, arrays, index = fixture(root)
            result, metadata = reconstruct_split(root, 'train', arrays, index)
            self.assertEqual(result['obs'].shape, (100, 7))
            self.assertEqual(result['actions'].shape, (100, 7))
            np.testing.assert_array_equal(result['obs'], arrays['X'][:, :7])
            np.testing.assert_allclose(result['actions'][0], [.1, 0., 0., 0., 0., 0., .2])
            self.assertEqual(len(json.loads(metadata[0]['observation_native_tcp7'])), 7)
            self.assertEqual(len(json.loads(metadata[0]['executed_wrapper_action7'])), 7)

    def test_proposal_and_privileged_actor_input_cannot_enter_condition(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, arrays, index = fixture(root)
            expected, _ = reconstruct_split(root, 'train', arrays, index)
            arrays['X'][:, 84:] = .75
            rows = [json.loads(line) for line in (run / 'filter_actions.jsonl').read_text().splitlines()]
            for row in rows:
                row['ppo_proposal'] = [.88] * 7
                row['actor_input'] = [-999.] * 7
            write_rows(run / 'filter_actions.jsonl', rows)
            observed, _ = reconstruct_split(root, 'train', arrays, index)
            np.testing.assert_array_equal(expected['obs'], observed['obs'])
            np.testing.assert_array_equal(expected['actions'], observed['actions'])

    def test_observer_action_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, arrays, index = fixture(root)
            path = run / 'measurements/evaluation/controls.jsonl'
            content = [json.loads(line) for line in path.read_text().splitlines()]
            content[0]['action_at_wrapper'][0][0] = .9
            write_rows(path, content)
            with self.assertRaisesRegex(ValueError, 'physics wrapper'):
                reconstruct_split(root, 'train', arrays, index)

    def test_future_observation_and_duplicate_row_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, arrays, index = fixture(root)
            index[0]['pre_action_frame'] = '1'
            with self.assertRaisesRegex(ValueError, 'timing'):
                reconstruct_split(root, 'train', arrays, index)
            index[0]['pre_action_frame'] = '0'
            index[1]['teacher_row'] = '0'
            with self.assertRaisesRegex(ValueError, 'gaps or duplicates'):
                reconstruct_split(root, 'train', arrays, index)

    def test_normalizer_fits_float32_train_only_and_floors_constant_features(self):
        train = dict(obs=np.asarray([[1.] * 7, [3.] * 7], dtype=np.float32),
            actions=np.asarray([[.25] * 7, [.25] * 7], dtype=np.float32))
        normalization = fit_train_normalization(train)
        np.testing.assert_array_equal(normalization['obs_mean'], [2.] * 7)
        np.testing.assert_array_equal(normalization['obs_scale'], [1.] * 7)
        np.testing.assert_array_equal(normalization['action_scale'], [1e-6] * 7)
        self.assertEqual(normalization['validation_rows_used'], 0)
        self.assertEqual(normalization['held_out_rows_used'], 0)


if __name__ == '__main__':
    unittest.main()

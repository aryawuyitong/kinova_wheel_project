"""Synthetic checks only: no saved model, CAD engine, rollout or GPU access."""
import copy
import unittest
import numpy as np
import torch
from torch import nn
from action_target_adapter import ActionTargetResidualAdapter
from recording_checks import validate_target_record
from runtime_filter import Controller, RuntimeObservation

COMPONENT = '7' * 64
DATASET = '4' * 64


class ConstantTarget(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('target', torch.tensor([3., -.3, -.5, -3., 0., .1]))

    def forward(self, features):
        if features.shape[1] != 84:
            raise ValueError('Current proposal leaked into target model')
        return self.target.expand(len(features), -1)


class ToyScreen:
    def __init__(self, clear=True):
        self.clear = clear
        self.seen_actions = []

    def estimated_state(self, _observation):
        return dict(estimated_wheel_z_mm=150., estimated_worst_lateral_mm=1.,
                    estimated_orientation_error_deg=0.,
                    wheel_seat_p_qwxyz=[0., 0., .15, 1., 0., 0., 0.])

    def screen(self, _observation, action):
        self.seen_actions.append(np.asarray(action).copy())
        return dict(passed=self.clear, status='clear' if self.clear else 'unknown',
                    reason='synthetic_known' if self.clear else 'synthetic_unknown')


def records(proposal, method='PPO_action_target'):
    proposal = np.asarray(proposal, dtype=np.float32)
    features = torch.zeros(1, 90)
    features[0, 84:] = torch.from_numpy(proposal)
    adapter = ActionTargetResidualAdapter(ConstantTarget())
    with torch.inference_mode():
        residual = adapter(features)[0].tolist()
    logged = adapter.last_record
    bounded = logged['bounded_target6'][0]
    record = dict(control=1, primary_method=method,
        proposer='PPO' if method.startswith('PPO') else 'CFM',
        component_checkpoint_sha256=COMPONENT, training_dataset_sha256=DATASET,
        neural_input_dimension=84, wrapper_input_dimension=90,
        feature84=features[0, :84].tolist(), current_proposal6=proposal.tolist(),
        pre_clip_target6=logged['pre_clip_target6'][0], bounded_target6=bounded,
        residual6=residual,
        reconstructed_candidate6=np.clip(proposal.astype(float) + residual, -1., 1.).tolist(),
        residual_clipped=False, current_proposal_used_by_neural_model=False,
        ground_truth_used_by_neural_model=False)
    decision = dict(control=1, runtime_features_90=features[0].tolist(),
        ppo_proposal=proposal.tolist() + [.8], learned_residual_arm=residual,
        executed_action=bounded + [.8], decision='learned_candidate',
        candidate_checks={'learned_candidate': dict(passed=True, status='clear')})
    return record, decision


class IntegrationTests(unittest.TestCase):
    def test_same_absolute_candidate_for_two_policy_proposals(self):
        candidates = []
        for method, proposal in [('PPO_action_target', [-1., 1., -.2, 1., 0., -.1]),
                                 ('CFM_action_target', [.5, -.2, .3, -.5, .1, .2])]:
            record, decision = records(proposal, method)
            target = validate_target_record(record, decision, method, COMPONENT, DATASET)
            screen = ToyScreen()
            controller = Controller([0., 0., 0., 1., 0., 0., 0.],
                {'calibration': {'position_TCP_W_m': [0., 0., 0.],
                    'quaternion_TCP_W_wxyz': [1., 0., 0., 0.]}}, screen)
            observation = RuntimeObservation((0., 0., .15, 1., 0., 0., 0.),
                tuple([0.] * 13), tuple([0.] * 6), tuple(proposal))
            result = controller.decide(observation, residual_arm=record['residual6'])
            self.assertEqual(result['decision'], 'learned_candidate')
            np.testing.assert_allclose(result['executed_arm'], target, rtol=0, atol=1e-7)
            np.testing.assert_allclose(screen.seen_actions[0], target, rtol=0, atol=1e-7)
            candidates.append(target)
        np.testing.assert_array_equal(candidates[0], candidates[1])

    def test_target_bounded_before_subtraction_and_residual_not_clipped(self):
        record, decision = records([-1., 1., -.2, 1., 0., -.1])
        self.assertEqual(record['pre_clip_target6'][0], 3.)
        self.assertEqual(record['bounded_target6'][0], 1.)
        self.assertEqual(record['residual6'][0], 2.)
        self.assertEqual(record['residual6'][3], -2.)
        validate_target_record(record, decision, 'PPO_action_target', COMPONENT, DATASET)
        record['residual6'] = np.clip(record['residual6'], -1., 1.).tolist()
        decision['learned_residual_arm'] = record['residual6']
        with self.assertRaises(ValueError):
            validate_target_record(record, decision, 'PPO_action_target', COMPONENT, DATASET)

    def test_history_timing_or_current_proposal_mutation_is_detected(self):
        for field, coordinate in [('feature84', 0), ('current_proposal6', 1)]:
            record, decision = records([0.] * 6)
            record[field][coordinate] = .01
            with self.assertRaises(ValueError):
                validate_target_record(record, decision, 'PPO_action_target', COMPONENT, DATASET)

    def test_old_checkpoint_or_privileged_input_claim_is_rejected(self):
        for field, value in [('component_checkpoint_sha256', 'a' * 64),
                             ('ground_truth_used_by_neural_model', True),
                             ('current_proposal_used_by_neural_model', True),
                             ('residual_clipped', True)]:
            record, decision = records([0.] * 6)
            record[field] = value
            with self.assertRaises(ValueError):
                validate_target_record(record, decision, 'PPO_action_target', COMPONENT, DATASET)

    def test_geometry_unknown_does_not_become_an_admitted_target(self):
        record, _decision = records([0.] * 6)
        screen = ToyScreen(clear=False)
        controller = Controller([0., 0., 0., 1., 0., 0., 0.],
            {'calibration': {'position_TCP_W_m': [0., 0., 0.],
                'quaternion_TCP_W_wxyz': [1., 0., 0., 0.]}}, screen)
        observation = RuntimeObservation((0., 0., .15, 1., 0., 0., 0.),
            tuple([0.] * 13), tuple([0.] * 6), tuple([0.] * 6))
        result = controller.decide(observation, residual_arm=record['residual6'])
        self.assertEqual(result['decision'], 'fallback_hold_unresolved')
        self.assertEqual(result['candidate_checks']['learned_candidate']['status'], 'unknown')
        self.assertIs(result['candidate_checks']['learned_candidate']['passed'], False)
        self.assertEqual(result['executed_arm'], [0.] * 6)

    def test_only_admitted_learned_execution_must_equal_target(self):
        record, decision = records([0.] * 6)
        modified = copy.deepcopy(decision)
        modified['decision'] = 'classical_align'
        modified['executed_action'] = [0.] * 6 + [.8]
        modified['candidate_checks']['learned_candidate']['passed'] = False
        validate_target_record(record, modified, 'PPO_action_target', COMPONENT, DATASET)
        modified['decision'] = 'learned_candidate'
        with self.assertRaises(ValueError):
            validate_target_record(record, modified, 'PPO_action_target', COMPONENT, DATASET)


if __name__ == '__main__':
    unittest.main()

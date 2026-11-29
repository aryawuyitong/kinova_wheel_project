"""Saved-evidence verifier regressions; no policy, geometry engine or simulation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import saved_measurement_checks as measured
from far_guard_checks import inward_mm
from verify_far_progress_guard import verify_far_admission, verify_ppo_execution, verify_prefix
from test_cfm_backup import synthetic_actor_records


class Tests(unittest.TestCase):
    def actor_records(self):
        frames, actions, actors, _, trace, controls = synthetic_actor_records()
        for action in actions:
            action.pop('proposer')
            action.pop('proposal_action')
        config = dict(native_action_low7=[-1.] * 6 + [0.], native_action_high7=[1.] * 6 + [.8])
        return frames, actions, actors, trace, controls, config

    def test_legacy_ppo_rows_bind_native_actor_and_executed_history(self):
        records = self.actor_records()
        self.assertEqual(verify_ppo_execution(*records)['changed_arm_controls'], 0)
        records[1][26]['runtime_features_90'][84] += .01
        with self.assertRaisesRegex(ValueError, 'history'):
            verify_ppo_execution(*records)

    def test_ppo_current_packet_and_wrapper_tampering_rejected(self):
        records = self.actor_records()
        records[1][40]['runtime_observation']['previous_arm'] = [9.] * 6
        with self.assertRaisesRegex(ValueError, 'causal'):
            verify_ppo_execution(*records)
        records = self.actor_records()
        records[4][40]['action_at_wrapper'] = [[9.] * 7]
        with self.assertRaisesRegex(ValueError, 'execution'):
            verify_ppo_execution(*records)

    def guard_action(self, inward=True):
        proposal = [0., 0., -.1 if inward else .1, 0., 0., 0., .2]
        return dict(control=1, phase='ppo', decision='learned_candidate' if inward else 'ppo_full',
            ppo_proposal=proposal, learned_residual_arm=[0.] * 6,
            runtime_observation=dict(tcp_world_p_qwxyz=[0., 0., .2, 1., 0., 0., 0.]),
            candidate_checks=dict(learned_candidate=dict(alignment_release_required=False,
                geometry_passed=True, geometry_status='clear', unknown_geometry_states=0,
                passed=inward, approach_progress_guard_applied=True, approach_progress_guard_passed=inward,
                admission_rule='approach_learned_minimum_inward', minimum_predicted_inward_mm=.1)))

    def test_far_phase_ppo_gate_independently_recomputed(self):
        frames = [dict(robot_pose_p_qwxyz=[0., 0., 0., 1., 0., 0., 0.])]
        fixture = [0., 0., 0., 1., 0., 0., 0.]
        for passing in (True, False):
            action = self.guard_action(passing)
            report = verify_far_admission([action], frames, fixture)
            self.assertEqual(report['tested_far_approach_learned_controls'], [1])
            self.assertEqual(report['rejected_far_approach_learned_controls'], [] if passing else [1])
        action = self.guard_action(False)
        action['candidate_checks']['learned_candidate']['passed'] = True
        with self.assertRaisesRegex(ValueError, '0.1 mm'):
            verify_far_admission([action], frames, fixture)

    def test_alignment_and_near_checks_are_exempt(self):
        frames = [dict(robot_pose_p_qwxyz=[0., 0., 0., 1., 0., 0., 0.])]
        fixture = [0., 0., 0., 1., 0., 0., 0.]
        for phase in ('align', 'retreat', 'advance', 'terminal_hold'):
            action = self.guard_action(False)
            action['phase'] = phase
            action['candidate_checks']['learned_candidate']['passed'] = True
            self.assertEqual(verify_far_admission([action], frames, fixture)['tested_far_approach_learned_controls'], [])
        action = self.guard_action(False)
        action['candidate_checks']['learned_candidate'].update(alignment_release_required=True, passed=True)
        self.assertEqual(verify_far_admission([action], frames, fixture)['tested_far_approach_learned_controls'], [])

    def test_stdlib_progress_uses_root_fixture_and_existing_gain(self):
        identity = [0., 0., 0., 1., 0., 0., 0.]
        tcp = [0., 0., .2, 1., 0., 0., 0.]
        grasp = [0., 0., 0., 1., 0., 0., 0.]
        self.assertAlmostEqual(inward_mm(tcp, [0., 0., -.1, 0., 0., 0.], grasp, identity, identity), 2.5)
        half_turn_x = [0., 0., 0., 0., 1., 0., 0.]
        self.assertAlmostEqual(inward_mm(tcp, [0., 0., -.1, 0., 0., 0.], grasp, identity, half_turn_x), 2.5)

    def write_run(self, root, changed_at=None, state_mutation=None):
        fields = ('observation', 'joint_positions', 'tcp_pose_p_qwxyz', 'wheel_pose_p_qwxyz', 'hub_pose_p_qwxyz', 'leg_pose_p_qwxyz')
        frames = [dict(event='frame', step=k, native_success=False, is_grasped=True,
            **{name: [float(k), 0.] for name in fields}) for k in range(101)]
        actions = [dict(control=k, phase='ppo', decision='learned_candidate',
            ppo_proposal=[0.] * 7, executed_action=[0.] * 7) for k in range(1, 101)]
        if changed_at:
            actions[changed_at-1]['executed_action'][0] = .1
        if state_mutation is not None:
            frames[state_mutation]['wheel_pose_p_qwxyz'][0] += .1
        root.mkdir()
        for name, value in (('rollout.jsonl', frames), ('filter_actions.jsonl', actions)):
            (root/name).write_text(''.join(json.dumps(r)+'\n' for r in value))

    def test_prefix_ppo100_and_cfm11_first12_strict(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            self.write_run(base/'old')
            self.write_run(base/'ppo')
            self.write_run(base/'cfm', changed_at=12)
            self.assertTrue(verify_prefix(base/'old', base/'ppo', 'PPO')['full_100_control_preservation'])
            self.assertEqual(verify_prefix(base/'old', base/'cfm', 'CFM')['first_action_difference'], 12)
            self.write_run(base/'bad', changed_at=12, state_mutation=11)
            with self.assertRaisesRegex(ValueError, 'prefix state'):
                verify_prefix(base/'old', base/'bad', 'CFM')


if __name__ == '__main__':
    unittest.main()

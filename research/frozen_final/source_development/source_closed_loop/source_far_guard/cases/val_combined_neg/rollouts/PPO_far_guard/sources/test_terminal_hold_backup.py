"""Synthetic backup-integrity tests; no model, physics, training or SSH."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify_terminal_hold_trial as verify


class TerminalBackupTests(unittest.TestCase):
    def frames(self):
        pose = [0., 0., 0., 1., 0., 0., 0.]
        return [dict(step=k, observation=list(pose), joint_positions=[0.]*13,
            tcp_pose_p_qwxyz=list(pose), wheel_pose_p_qwxyz=list(pose),
            hub_pose_p_qwxyz=list(pose), leg_pose_p_qwxyz=list(pose),
            native_success=False, is_grasped=k>0) for k in range(101)]

    def actions(self):
        return [dict(control=k, executed_action=[0.]*7, ppo_proposal=[0.]*7,
            phase='advance', decision='classical_advance') for k in range(1,101)]

    def terminal_actions(self, entry=97):
        result = self.actions(); target = [0., 0., 0., 1., 0., 0., 0.]
        for a in result:
            active = a['control'] >= entry
            a['estimated_state'] = dict(estimated_worst_depth_mm=6.1 if not active else 6.,
                estimated_worst_lateral_mm=.5, estimated_orientation_error_deg=.5)
            a['runtime_observation'] = dict(tcp_world_p_qwxyz=target)
            a['terminal_hold_state'] = dict(active=active, entry_control=entry if active else None,
                target_tcp_world_p_qwxyz=target if active else None,
                active_hold_candidate_admitted=active, native_success_used=False,
                actual_wheel_pose_used=False, contact_force_used=False)
            if active:
                a.update(phase='terminal_hold',decision='terminal_active_hold',selected_check={'passed':True})
        return result

    def config(self):
        return {'terminal_hold_spec': dict(entry_estimated_worst_depth_mm=6.,
            entry_lateral_gate_mm=2., entry_orientation_gate_deg=2.)}

    def test_runtime_entry_is_earliest_eligible_and_stays_latched(self):
        a = self.terminal_actions()
        result = verify.verify_terminal_log(a, self.config())
        self.assertEqual(result['terminal_entry_control'],97)
        self.assertEqual(result['admitted_active_hold_controls'],[97,98,99,100])
        a[98]['estimated_state']['estimated_worst_lateral_mm'] = 5.
        self.assertEqual(verify.verify_terminal_log(a,self.config())['terminal_entry_control'],97)
        a[97]['terminal_hold_state']['target_tcp_world_p_qwxyz'] = [1.,0.,0.,1.,0.,0.,0.]
        with self.assertRaises(ValueError): verify.verify_terminal_log(a,self.config())

    def test_rejects_early_entry_unchecked_hold_and_privileged_trigger(self):
        for corruption in ('early','unchecked','privileged'):
            a = self.terminal_actions()
            if corruption=='early': a[95]['estimated_state']['estimated_worst_depth_mm']=6.
            elif corruption=='unchecked': a[96]['selected_check']['passed']=False
            else: a[96]['terminal_hold_state']['native_success_used']=True
            with self.subTest(corruption=corruption):
                with self.assertRaises(ValueError): verify.verify_terminal_log(a,self.config())

    def test_native_geometry_has_depth_and_penetration_consistency(self):
        seated = [0.,0.,0.,1.,0.,0.,0.]
        good=verify.independent_native_state([0.,0.,.007,1.,0.,0.,0.],seated)
        self.assertAlmostEqual(good['worst_depth_mm'],7.)
        self.assertTrue(good['native_success'])
        shallow=verify.independent_native_state([0.,0.,.009,1.,0.,0.,0.],seated)
        self.assertFalse(shallow['native_success'])
        penetrating=verify.independent_native_state([.009,0.,.007,1.,0.,0.,0.],seated)
        self.assertFalse(penetrating['native_success'])
        self.assertAlmostEqual(penetrating['worst_depth_mm'],40.)

    def test_prefix_rejects_preentry_state_or_action_change(self):
        previous, actions = self.actions(), self.actions()
        actions[96]['executed_action'][2] = .01
        f, original = self.frames(), self.frames()
        result = verify.verify_prefix(original,previous,f,actions,97,False)
        self.assertEqual(result['checked_controls'],96)
        self.assertEqual(result['first_action_difference'],97)
        bad = copy.deepcopy(actions);bad[40]['executed_action'][2]=.000003
        with self.assertRaises(ValueError): verify.verify_prefix(original,previous,f,bad,97,False)
        f[40]['wheel_pose_p_qwxyz'][0]=.000003
        with self.assertRaises(ValueError): verify.verify_prefix(original,previous,f,actions,97,False)

    def test_classical_full_baseline_is_verified_without_success_selection(self):
        result=verify.verify_prefix(self.frames(),self.actions(),self.frames(),self.actions(),None,True)
        self.assertEqual(result['checked_controls'],100)
        self.assertTrue(result['full_baseline_reproduction_expected'])
        self.assertIsNone(result['first_action_difference'])

    def test_snapshot_rejects_extra_file_and_changed_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=root/'data.json';data.write_text('{}\n')
            index=root/verify.INDEX;index.write_text(verify.digest(data)+'  data.json\n')
            sha=verify.digest(index)
            self.assertEqual(set(verify.verify_snapshot(root,sha)),{'data.json'})
            extra=root/'extra.txt';extra.write_text('unlisted')
            with self.assertRaises(ValueError):verify.verify_snapshot(root,sha)
            extra.unlink();data.write_text('modified\n')
            with self.assertRaises(ValueError):verify.verify_snapshot(root,sha)

    def test_copied_baseline_is_bound_to_original_paths_not_new_declarations(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source_baseline';source.mkdir()
            values={'training_mean_comparison.json':{},'protocol.json':{},
                'training_mean_calibration.json':dict(mean_grasp_tcp_p_qwxyz=verify.old.TRAINING_MEAN7,
                    training_mean_pose_sha256=verify.old.TRAINING_MEAN_POSE_SHA,
                    development_used_to_fit_mean=False)}
            entries={}
            for name,value in values.items():
                path=source/name;path.write_text(json.dumps(value)+'\n');entries[name]=verify.digest(path)
            for case in verify.CASES:
                for method in verify.METHODS:
                    for name in ('rollout.jsonl','filter_actions.jsonl','run_config.json','reset_snapshot.json'):
                        path=root/'baseline_reference'/case/method/name;path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_text('{}\n')
                        entries[f'cases/{case}/rollouts/{verify.BASELINE_METHODS[method]}/{name}']=verify.digest(path)
            index=source/'training_mean_files.sha256'
            index.write_text(''.join(f'{sha}  {name}\n' for name,sha in sorted(entries.items())))
            with patch.object(verify,'BASELINE_SHA',verify.digest(index)):
                self.assertEqual(len(verify.verify_baseline_sources(root)[1]),19)
                changed=root/'baseline_reference'/verify.CASES[0]/verify.METHODS[0]/'rollout.jsonl'
                changed.write_text('{"changed":true}\n')
                with self.assertRaises(ValueError):verify.verify_baseline_sources(root)


if __name__=='__main__':unittest.main()

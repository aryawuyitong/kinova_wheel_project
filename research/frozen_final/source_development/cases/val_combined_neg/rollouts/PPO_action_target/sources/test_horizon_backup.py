"""Synthetic110-control backup checks; no model, CAD or physics execution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import saved_measurement_checks as measured
import verify_action_target_horizon as horizon


def targets():
    records=[];actions=[]
    for k in range(1,111):
        proposal=[1.,-1.,0.,0.,0.,0.];raw=[-1.2,1.3,0.,0.,0.,0.];target=[-1.,1.,0.,0.,0.,0.];residual=[-2.,2.,0.,0.,0.,0.]
        records.append(dict(control=k,primary_method=horizon.METHODS[0],proposer='PPO',
            component_checkpoint_sha256=horizon.COMPONENT_SHA,training_dataset_sha256=horizon.DATASET_SHA,
            source_training_index_sha256=horizon.TRAINING_SHA,neural_input_dimension=84,wrapper_input_dimension=90,
            residual_clipped=False,current_proposal_used_by_neural_model=False,ground_truth_used_by_neural_model=False,
            feature84=[0.]*84,current_proposal6=proposal.copy(),pre_clip_target6=raw.copy(),
            bounded_target6=target.copy(),residual6=residual.copy(),reconstructed_candidate6=target.copy()))
        actions.append(dict(control=k,phase='advance',runtime_features_90=[0.]*84+proposal,ppo_proposal=proposal+[.25],
            learned_residual_arm=residual.copy(),decision='learned_candidate',executed_arm=target.copy(),
            executed_action=target+[.25],candidate_checks=dict(learned_candidate=dict(passed=True))))
    return records,actions


def metric_fixture():
    frames=[dict(step=k,native_success=False,is_grasped=True,wheel_pose_p_qwxyz=[0.,0.,.2-k*.001,1.,0.,0.,0.],
        worst_depth_mm=200.-k,worst_align_dist_mm=.2) for k in range(111)]
    raw=[[0.]*27 for _ in range(1100)]
    geometry=[dict(physics_sample=k,geometry_valid=True,reference_total_wheel_hub_overlap_mm3=0.) for k in range(1101)]
    return frames,raw,geometry,[0.,0.,0.,1.,0.,0.,0.]


def write_rows(path,data):path.write_text(''.join(json.dumps(r)+'\n' for r in data),encoding='ascii')


class BackupTests(unittest.TestCase):
    def test_110_targets_and_unclipped_residual_two(self):
        report=horizon.verify_target_records(*targets(),horizon.METHODS[0])
        self.assertEqual(report['target_evaluations'],110)
        self.assertEqual(len(report['selected_learned_target_controls']),110)
        self.assertEqual(report['maximum_absolute_residual'],2.)

    def test_target_mutation_after100_is_checked(self):
        records,actions=targets();records[-1]['residual6'][0]=0.
        with self.assertRaises(ValueError):horizon.verify_target_records(records,actions,horizon.METHODS[0])

    def test_metrics_use1101_geometry_and1100_force_samples(self):
        frames,raw,geometry,fixture=metric_fixture();raw[-1][21]=4.;geometry[-1]['geometry_valid']=False
        result=horizon.independent_metrics(frames,raw,geometry,fixture)
        self.assertEqual((result['valid_geometry_frames'],result['unknown_geometry_frames']),(1100,1))
        self.assertEqual(result['peak_hub_net_force_N'],4.)
        self.assertEqual(result['hub_force_magnitude_integral_Ns'],.02)
        self.assertEqual(result['first_nonzero_hub_force_sample'],1100)

    def test_late_stall_uses91_to110(self):
        frames,raw,geometry,fixture=metric_fixture()
        for frame in frames[90:]:frame['wheel_pose_p_qwxyz']=frames[90]['wheel_pose_p_qwxyz'].copy()
        result=horizon.independent_metrics(frames,raw,geometry,fixture)
        self.assertEqual(result['axial_advance_controls_91_110_mm'],0.)
        self.assertTrue(result['late_stall_flag'])
        self.assertGreater(frames[80]['wheel_pose_p_qwxyz'][2]-frames[100]['wheel_pose_p_qwxyz'][2],.001)

    def test_terminal_latch_tracks109_and110(self):
        actions=[];pose=[0.,0.,0.,1.,0.,0.,0.]
        for k in range(1,111):
            active=k>=109
            actions.append(dict(control=k,phase='terminal_hold' if active else 'advance',
                estimated_state=dict(estimated_worst_depth_mm=5. if active else 7.,estimated_worst_lateral_mm=1.,estimated_orientation_error_deg=1.),
                runtime_observation=dict(tcp_world_p_qwxyz=pose),decision='terminal_active_hold' if active else 'learned_candidate',
                selected_check=dict(passed=True),terminal_hold_state=dict(active=active,entry_control=109 if active else None,
                    target_tcp_world_p_qwxyz=pose if active else None,native_success_used=False,actual_wheel_pose_used=False,
                    contact_force_used=False,active_hold_candidate_admitted=True)))
        report=horizon.verify_terminal_log(actions,dict(terminal_hold_spec=dict(entry_estimated_worst_depth_mm=6.,entry_lateral_gate_mm=2.,entry_orientation_gate_deg=2.)))
        self.assertEqual(report['terminal_controls'],[109,110]);self.assertEqual(report['admitted_active_hold_controls'],[109,110])

    def test_prefix_binds_saved_targets_and_keeps_tail_separate(self):
        records,actions=targets();fields=('observation','joint_positions','tcp_pose_p_qwxyz','wheel_pose_p_qwxyz','hub_pose_p_qwxyz','leg_pose_p_qwxyz')
        frames=[dict(event='frame',step=k,native_success=False,is_grasped=True,**{name:[0.]*7 for name in fields}) for k in range(111)]
        raw=[[0.]*27 for _ in range(1100)]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);old=root/'old';new=root/'new';old.mkdir();new.mkdir()
            write_rows(old/'rollout.jsonl',frames[:101]);write_rows(old/'filter_actions.jsonl',actions[:100])
            write_rows(old/'learned_action_targets.jsonl',records[:100]);write_rows(new/'learned_action_targets.jsonl',records)
            with patch.object(measured,'physics_rows',return_value=raw[:1000]):
                self.assertTrue(horizon.verify_prefix(old,new,frames,actions,raw)['matched_first100_controls'])
                changed=copy.deepcopy(records);changed[-1]['bounded_target6'][0]=.3;write_rows(new/'learned_action_targets.jsonl',changed)
                self.assertTrue(horizon.verify_prefix(old,new,frames,actions,raw)['matched_first100_controls'])
                changed[99]['bounded_target6'][0]=.3;write_rows(new/'learned_action_targets.jsonl',changed)
                with self.assertRaisesRegex(ValueError,'target numerical prefix'):horizon.verify_prefix(old,new,frames,actions,raw)

    def test_presentation_copy_is_valid_json_with_real_newlines(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'source';output=Path(folder)/'presentation';root.mkdir()
            for name in ('action_target_horizon_comparison.json','paired_metrics.csv','protocol.json'):
                (root/name).write_text('{}\n',encoding='ascii')
            for case in horizon.CASES:
                target=root/'cases'/case;target.mkdir(parents=True)
                (target/'curves.csv').write_text('control\n110\n',encoding='ascii')
            horizon.presentation_copy(root,output,dict(snapshot_sha256='1'*64))
            manifest=json.loads((output/'presentation_sources.json').read_text())
            self.assertEqual(manifest['source_index_sha256'],'1'*64)
            self.assertTrue((output/'PRESENTATION_README_EN.txt').read_text().endswith('\n'))

    def test_110_success_does_not_rewrite100_failure(self):
        frames,raw,geometry,fixture=metric_fixture();frames[110]['native_success']=True;frames[110]['worst_depth_mm']=7.9
        result=horizon.independent_metrics(frames,raw,geometry,fixture)
        self.assertEqual(result['first_native_success_control'],110);self.assertTrue(result['native_success_at_end'])
        self.assertFalse(frames[100]['native_success']);self.assertEqual(result['terminal_native_success_streak_controls'],1)


if __name__=='__main__':unittest.main()

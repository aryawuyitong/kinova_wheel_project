"""Synthetic target/execution backup regressions; no real neural model is run."""
import copy
import unittest
import saved_measurement_checks as measured
from verify_action_target_closed_loop import (COMPONENT_SHA,DATASET_SHA,TRAINING_SHA,METHODS,verify_target_records)


def synthetic_targets(method=METHODS[0]):
    records=[];actions=[]
    for control in range(1,101):
        proposal=list(map(measured.f32,[1.,-1.,.2,.7,-.8,0.]))
        raw=list(map(measured.f32,[-1.2,1.3,.123,-.5,.5,0.]))
        target=[max(-1.,min(1.,v)) for v in raw]
        residual=[measured.f32(t-p) for t,p in zip(target,proposal)]
        candidate=[max(-1.,min(1.,p+r)) for p,r in zip(proposal,residual)]
        feature=[0.]*84
        records.append(dict(control=control,primary_method=method,proposer='PPO' if method==METHODS[0] else 'CFM',
            component_checkpoint_sha256=COMPONENT_SHA,training_dataset_sha256=DATASET_SHA,
            source_training_index_sha256=TRAINING_SHA,neural_input_dimension=84,wrapper_input_dimension=90,
            residual_clipped=False,current_proposal_used_by_neural_model=False,ground_truth_used_by_neural_model=False,
            feature84=feature.copy(),current_proposal6=proposal.copy(),pre_clip_target6=raw.copy(),bounded_target6=target.copy(),
            residual6=residual.copy(),reconstructed_candidate6=candidate.copy()))
        actions.append(dict(control=control,runtime_features_90=feature+proposal,ppo_proposal=proposal+[.25],
            learned_residual_arm=residual.copy(),decision='learned_candidate',executed_arm=candidate.copy(),
            executed_action=list(map(measured.f32,candidate))+[.25],candidate_checks=dict(learned_candidate=dict(passed=True))))
    return records,actions


class Tests(unittest.TestCase):
    def test_both_proposers_keep_unclipped_residuals_up_to_two(self):
        for method in METHODS:
            report=verify_target_records(*synthetic_targets(method),method)
            self.assertEqual(report['target_evaluations'],100)
            self.assertEqual(len(report['selected_learned_target_controls']),100)
            self.assertEqual(report['maximum_absolute_residual'],2.)
            self.assertEqual(report['residual_coordinates_exceeding_one_controls'],list(range(1,101)))

    def test_clipping_residual_is_detected_even_when_flag_is_false(self):
        records,actions=synthetic_targets()
        clipped=[max(-1.,min(1.,v)) for v in records[0]['residual6']]
        records[0]['residual6']=clipped;actions[0]['learned_residual_arm']=clipped
        with self.assertRaisesRegex(ValueError,'Residual was clipped'):
            verify_target_records(records,actions,METHODS[0])

    def test_selected_candidate_must_execute_the_checked_absolute_target(self):
        records,actions=synthetic_targets();actions[20]['executed_action'][2]=.9
        with self.assertRaisesRegex(ValueError,'Executed learned candidate'):
            verify_target_records(records,actions,METHODS[0])

    def test_history_proposal_scope_and_model_identity_are_bound(self):
        for change in ('history','proposal','truth','old_model','missing_row'):
            records,actions=synthetic_targets()
            if change=='history':records[0]['feature84'][0]=999.
            elif change=='proposal':records[0]['current_proposal6'][1]=0.
            elif change=='truth':records[0]['ground_truth_used_by_neural_model']=True
            elif change=='old_model':records[0]['component_checkpoint_sha256']='a7ae5f878be1002bcd20093fe3b5980b4ccfd36c97727f8a0a8536595d9d6ab9'
            else:records.pop()
            with self.subTest(change=change),self.assertRaises(ValueError):
                verify_target_records(records,actions,METHODS[0])

    def test_hold_can_execute_its_own_checked_action_despite_logged_target(self):
        records,actions=synthetic_targets()
        actions[-1].update(decision='terminal_active_hold',executed_arm=[0.]*6,executed_action=[0.]*6+[.25])
        report=verify_target_records(records,actions,METHODS[0])
        self.assertEqual(report['selected_learned_target_controls'],list(range(1,100)))

    def test_raw_target_clipped_before_subtraction_and_nonfinite_rejected(self):
        records,actions=synthetic_targets();records[0]['bounded_target6'][0]=-1.2
        with self.assertRaisesRegex(ValueError,'bounded before residual'):
            verify_target_records(records,actions,METHODS[0])
        records,actions=synthetic_targets();records[0]['pre_clip_target6'][0]=float('nan')
        with self.assertRaisesRegex(ValueError,'finite numeric'):
            verify_target_records(records,actions,METHODS[0])


if __name__=='__main__':unittest.main()

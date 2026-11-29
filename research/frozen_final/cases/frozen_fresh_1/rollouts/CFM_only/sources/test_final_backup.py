"""Synthetic final-evidence checks; no NN, tensors, physics or CAD."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import verify_action_target_final as final


def decisions(method):
    policy,variant=final.role(method)
    actions=[];records=[]
    for k in range(1,111):
        proposal=[1.,-1.,0.,0.,0.,0.]
        target=[-1.,1.,0.,0.,0.,0.]
        residual=[-2.,2.,0.,0.,0.,0.] if variant=='learned' else None
        executed=target if variant=='learned' else proposal
        actions.append(dict(control=k,primary_method=method,phase='advance',runtime_features_90=[0.]*84+proposal,
            ppo_proposal=proposal+[.25],learned_residual_arm=residual,executed_arm=executed,
            executed_action=executed+[.25],decision='learned_candidate' if variant=='learned' else 'unfiltered',
            selected_check=None,candidate_checks={'learned_candidate':{'passed':True}} if variant=='learned' else {}))
        if variant=='learned':
            records.append(dict(control=k,primary_method=method,proposer=policy,
                component_checkpoint_sha256=final.COMPONENT_SHA,training_dataset_sha256=final.DATASET_SHA,
                source_training_index_sha256=final.horizon.TRAINING_SHA,neural_input_dimension=84,wrapper_input_dimension=90,
                residual_clipped=False,current_proposal_used_by_neural_model=False,ground_truth_used_by_neural_model=False,
                feature84=[0.]*84,current_proposal6=proposal,pre_clip_target6=[-1.2,1.3,0.,0.,0.,0.],
                bounded_target6=target,residual6=residual,reconstructed_candidate6=target))
    bridge=dict(PPO_actor_forward_calls=110 if policy=='PPO' else 0,CFM_actor_forward_calls=110 if policy=='CFM' else 0,
        legacy_PPO_forward_calls=0,learned_model_evaluations=110 if variant=='learned' else 0)
    return actions,records,bridge


def metric(success=False):
    return dict(native_success_at_end=success,reference_overlap_above_tol_frames=0,unknown_geometry_frames=0,
        late_stall_flag=not success,peak_hub_net_force_N=0.,peak_leg_net_force_N=0.,
        final_is_grasped=True,grasp_loss_controls=[])


class FinalBackupTests(unittest.TestCase):
    def test_predefined_plan_is_distinct_from_all14_historical_conditions(self):
        plan=json.loads(Path(__file__).with_name('final_test_plan.json').read_text())
        conditions=final.validate_plan(plan)
        self.assertEqual(len(conditions),4)
        self.assertEqual(len(plan['historical_reset_conditions']),14)
    def test_renaming_historical_condition_does_not_make_it_new(self):
        plan=json.loads(Path(__file__).with_name('final_test_plan.json').read_text())
        replacement=copy.deepcopy(plan['historical_reset_conditions'][0])
        replacement.update(id='new_label',family='new_label',split='test')
        plan['conditions'][0]=replacement
        with self.assertRaisesRegex(ValueError,'historical'):final.validate_plan(plan)
    def test_all_six_roles_are_explicit(self):
        self.assertEqual([final.role(m) for m in final.METHODS],
            [('PPO','none'),('PPO','classical'),('PPO','learned'),('CFM','none'),('CFM','classical'),('CFM','learned')])
    def test_both_learned_proposers_keep_unclipped_residuals(self):
        for method in ('PPO_learned_filter','CFM_learned_filter'):
            actions,records,bridge=decisions(method)
            result=final.verify_mode(actions,records,method,bridge)
            self.assertEqual(result['target_evaluations'],110)
            self.assertEqual(result['maximum_absolute_residual'],2.)
    def test_wrong_final_target_label_is_not_hidden_by_numeric_alias(self):
        actions,records,bridge=decisions('PPO_learned_filter')
        records[0]['primary_method']='PPO_action_target'
        with self.assertRaisesRegex(ValueError,'labels'):final.verify_mode(actions,records,'PPO_learned_filter',bridge)
    def test_classical_must_never_evaluate_a_learned_model(self):
        actions,records,bridge=decisions('CFM_classical_filter')
        final.verify_mode(actions,records,'CFM_classical_filter',bridge)
        bridge['learned_model_evaluations']=1
        with self.assertRaisesRegex(ValueError,'wrong variant'):final.verify_mode(actions,records,'CFM_classical_filter',bridge)
    def test_unfiltered_action_must_be_the_actual_native_proposal(self):
        actions,records,bridge=decisions('PPO_only')
        final.verify_mode(actions,records,'PPO_only',bridge)
        actions[-1]['executed_action']=[0.]*7
        with self.assertRaisesRegex(ValueError,'altered'):final.verify_mode(actions,records,'PPO_only',bridge)
    def test_aggregates_keep_all_baseline_failures_and_unknowns(self):
        cases={str(k):{'methods':{m:metric('_learned_' in m) for m in final.METHODS}} for k in range(4)}
        cases['0']['methods']['CFM_learned_filter']['unknown_geometry_frames']=1
        result=final.aggregate_metrics(cases)
        self.assertEqual(result['PPO_only']['trials'],4)
        self.assertEqual(result['PPO_only']['native_success_count'],0)
        self.assertEqual(result['PPO_learned_filter']['zero_net_contact_grip_success_count'],4)
        self.assertEqual(result['CFM_learned_filter']['zero_net_contact_grip_success_count'],3)
    def test_concrete_freeze_checkpoint_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);frozen=root/'frozen';(frozen/'sources').mkdir(parents=True)
            for name in ('runtime_filter.py','final_execution.py'):
                (frozen/'sources'/name).write_text('synthetic source')
            template={'control_horizon':110,'fixtures':{},'new_training_runs':0}
            (frozen/'protocol_template.json').write_text(json.dumps(template))
            def fake_digest(path):
                path=Path(path)
                if path.name=='PPO.pt':return final.cfm_backup.PPO_SHA
                if path.name=='CFM.pt':return final.cfm_backup.CFM_SHA
                if path.name=='action_target.pt':return final.COMPONENT_SHA
                return 'synthetic-equivalent-content'
            with patch.object(final,'digest',side_effect=fake_digest):
                final.verify_freeze_contents(root,root/'development',frozen)
            def changed_digest(path):
                return 'changed' if Path(path).name=='CFM.pt' else fake_digest(path)
            with patch.object(final,'digest',side_effect=changed_digest):
                with self.assertRaisesRegex(ValueError,'checkpoint bytes'):
                    final.verify_freeze_contents(root,root/'development',frozen)
    def test_presentation_copy_has_bound_valid_json(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'evidence';root.mkdir()
            for name in ('action_target_final_comparison.json','protocol.json','final_test_plan.json'):
                (root/name).write_text('{}\n')
            (root/'paired_metrics.csv').write_text('case,method\n')
            (root/'cases/case').mkdir(parents=True);(root/'cases/case/curves.csv').write_text('control,depth\n')
            out=Path(folder)/'presentation'
            final.presentation_copy(root,out,{'outcomes':{'case':{}},'snapshot_sha256':'1'*64})
            report=json.loads((out/'presentation_sources.json').read_text())
            self.assertEqual(report['source_snapshot_sha256'],'1'*64)
            self.assertTrue((out/'PRESENTATION_README_EN.txt').read_text().endswith('\n'))

if __name__=='__main__':unittest.main()

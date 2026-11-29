"""Synthetic plan regression checks; no model, CAD or physics runs."""
import copy,json,unittest
from pathlib import Path
from final_plan import validate_plan,CASES,METHODS

def plan():return json.loads(Path(__file__).with_name('final_test_plan.json').read_text(encoding='ascii'))

class Tests(unittest.TestCase):
    def test_exact_two_families_twelve_trials_shared_arbitration(self):
        p=plan();cases=validate_plan(p)
        self.assertEqual(tuple(cases),CASES)
        self.assertEqual({(r['case'],r['method'])for r in p['trial_schedule']},{(c,m)for c in CASES for m in METHODS})
        self.assertEqual(p['historical_condition_counts']['total'],19)
        self.assertTrue(p['shared_filter_arbitration']['same_factory_spec_for_both_filtered_variants'])
    def test_returned_conditions_are_copies(self):
        p=plan();c=validate_plan(p);c[CASES[0]]['mount_pose'][0]=999.
        self.assertNotEqual(p['conditions'][0]['mount_pose'][0],999.)
    def test_changed_source_or_model_rejected(self):
        for key in ('PPO_checkpoint_sha256','CFM_checkpoint_sha256','learned_action_target_checkpoint_sha256','fixed_training_mean_grasp_sha256'):
            p=plan();p['frozen_models'][key]='f'*64
            with self.subTest(key=key),self.assertRaises(ValueError):validate_plan(p)
        p=plan();p['source_R2_snapshot_sha256']='f'*64
        with self.assertRaises(ValueError):validate_plan(p)
    def test_missing_or_modified_history_rejected(self):
        for change in ('missing','geometry','name'):
            p=plan()
            if change=='missing':p['historical_reset_conditions'].pop()
            elif change=='geometry':p['historical_reset_conditions'][0]['wheel_offset_seat_mm'][0]=.99
            else:p['historical_reset_conditions'][0]['id']='renamed'
            with self.subTest(change=change),self.assertRaises(ValueError):validate_plan(p)
    def test_duplicate_historical_and_new_conditions_rejected(self):
        p=plan();p['historical_reset_conditions'][1]=copy.deepcopy(p['historical_reset_conditions'][0])
        with self.assertRaises(ValueError):validate_plan(p)
        p=plan()
        for key in ('mount_pose','wheel_offset_seat_mm','wheel_rotvec_seat_deg'):p['conditions'][0][key]=copy.deepcopy(p['historical_reset_conditions'][0][key])
        with self.assertRaises(ValueError):validate_plan(p)
        p=plan();p['conditions'][1]=copy.deepcopy(p['conditions'][0])
        with self.assertRaises(ValueError):validate_plan(p)
    def test_changed_magnitude_bounds_or_nonfinite_rejected(self):
        for value in (.9,6.1,float('nan')):
            p=plan();p['conditions'][0]['wheel_offset_seat_mm'][0]=value
            with self.subTest(value=value),self.assertRaises(ValueError):validate_plan(p)
    def test_duplicate_missing_unknown_and_reordered_schedule_rejected(self):
        for change in ('duplicate','missing','unknown','reorder','extra'):
            p=plan()
            if change=='duplicate':p['trial_schedule'][1]=copy.deepcopy(p['trial_schedule'][0])
            elif change=='missing':p['trial_schedule'].pop()
            elif change=='unknown':p['trial_schedule'][0]['method']='unknown'
            elif change=='reorder':p['trial_schedule'].reverse()
            else:p['trial_schedule'][0]['after_success_only']=True
            with self.subTest(change=change),self.assertRaises(ValueError):validate_plan(p)
    def test_unknown_fields_and_outcome_dependent_flags_rejected(self):
        p=plan();p['select_successful_cases']=True
        with self.assertRaises(ValueError):validate_plan(p)
        for key in ('automatic_training','automatic_retuning','automatic_retry','condition_replacement','early_stop_on_success'):
            p=plan();p['execution_rules'][key]=True
            with self.subTest(key=key),self.assertRaises(ValueError):validate_plan(p)
        p=plan();p['execution_rules']['automatic_training']=0
        with self.assertRaises(ValueError):validate_plan(p)
        p=plan();p['conditions'][0]['extra_control_hint']=0
        with self.assertRaises(ValueError):validate_plan(p)

if __name__=='__main__':unittest.main()

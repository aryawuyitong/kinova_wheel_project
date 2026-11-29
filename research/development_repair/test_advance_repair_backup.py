"""Portable checks for one-phase arbitration, prefix evidence and common noise."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import verify_advance_repair as check


def clear_check():
    return {'passed':True,'geometry_passed':True,'status':'clear','geometry_status':'clear','unknown_geometry_states':0}


def action(selected=True,phase='advance',original='learned_candidate',clear=True):
    final=clear_check();final['passed']=clear
    old={'passed':True,'identity':'original'}
    before=[.4]*6;command=[.2]*6
    eligible=phase=='advance' and original!='classical_advance'
    audit={'version':check.CONTROLLER_VERSION,'applied':eligible,'additional_candidate_checked':eligible,
           'selected_classical_priority':selected,'original_decision':original,'original_phase':phase,
           'original_selected_check':copy.deepcopy(old),'original_executed_arm':before.copy(),'actual_wheel_pose_used':False,
           'native_success_used':False,'contact_force_used':False}
    if eligible:audit.update(classical_candidate_arm=command,classical_candidate_check=final)
    return {'control':1,'repair_version':check.CONTROLLER_VERSION,'repair_arbitration':audit,'phase':phase,
            'terminal_hold_state':{'active':False},'decision':'classical_advance_priority' if selected else original,
            'selected_check':final if selected else old,'candidate_checks':{'classical_advance_priority':final} if selected else {},
            'executed_arm':command if selected else before,'executed_action':(command if selected else before)+[.3]}


class BackupChecks(unittest.TestCase):
    def test_classical_priority_requires_known_final_check(self):
        result=check.verify_arbitration([action()])
        self.assertEqual(result['classical_priority_controls'],[1])
        self.assertEqual(result['additional_candidate_checked_controls'],[1])

    def test_unknown_or_contradictory_check_never_admitted(self):
        for field,value in (('unknown_geometry_states',1),('unknown_geometry_states',False),('status','unknown'),('geometry_passed',False)):
            candidate=action();candidate['repair_arbitration']['classical_candidate_check'][field]=value
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):check.verify_arbitration([candidate])

    def test_alignment_is_preserved(self):
        result=check.verify_arbitration([action(selected=False,phase='align')])
        self.assertEqual(result['applied_controls'],[])
        self.assertEqual(result['learned_candidate_controls'],[1])

    def test_already_classical_advance_is_preserved(self):
        result=check.verify_arbitration([action(selected=False,original='classical_advance')])
        self.assertEqual(result['classical_priority_controls'],[])
        self.assertEqual(result['additional_candidate_checked_controls'],[])

    def test_rejected_classical_candidate_preserves_original(self):
        result=check.verify_arbitration([action(selected=False,clear=False)])
        self.assertEqual(result['applied_controls'],[1])
        self.assertEqual(result['learned_candidate_controls'],[1])
        bad=action(selected=False,clear=False);bad['executed_arm'][0]=.5
        with self.assertRaisesRegex(ValueError,'Preserved original'):check.verify_arbitration([bad])

    def test_priority_actual_command_and_truth_scope_are_bound(self):
        bad=action();bad['executed_action'][0]=.3
        with self.assertRaisesRegex(ValueError,'Wrapper'):check.verify_arbitration([bad])
        bad=action();bad['repair_arbitration']['actual_wheel_pose_used']=True
        with self.assertRaisesRegex(ValueError,'evaluation-only'):check.verify_arbitration([bad])

    def test_all_110_common_cfm_draws_verified_after_divergence(self):
        with tempfile.TemporaryDirectory() as temp:
            old,new=Path(temp)/'old',Path(temp)/'new';old.mkdir();new.mkdir()
            draws=[{'noise_seed':785000+k,'initial_noise7':[float(k)]*7} for k in range(1,111)]
            for folder in (old,new):(folder/'cfm_actor_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in draws))
            self.assertTrue(check.verify_noise(old,new)['same_initial_noise_all_controls'])
            draws[99]['initial_noise7'][0]+=.01
            (new/'cfm_actor_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in draws))
            with self.assertRaisesRegex(ValueError,'draw changed'):check.verify_noise(old,new)

    def test_prefix_binds_44_states_and_430_physics_samples(self):
        oldrun,newrun=Path('/tmp/reference'),Path('/tmp/repair')
        oldframes=[]
        for k in range(111):
            row={'step':k,'observation':[0.]*7,'joint_positions':[0.]*13,'native_success':False,'is_grasped':True,'done':False,
                 'worst_depth_mm':110.-k,'worst_align_dist_mm':1.}
            for name in ('robot','tcp','wheel','hub','leg'):row[name+'_pose_p_qwxyz']=[0.,0.,0.,1.,0.,0.,0.]
            oldframes.append(row)
        newframes=copy.deepcopy(oldframes)
        oldactions=[{'decision':'learned_candidate','phase':'advance','ppo_proposal':[0.]*7,'executed_action':[.1]*6+[.2],
                     'runtime_features_90':[0.]*90,'learned_residual_arm':[.1]*6} for _ in range(110)]
        newactions=copy.deepcopy(oldactions);newactions[43]['decision']='classical_advance_priority';newactions[43]['executed_action'][0]=.2
        raw=[[0.]*27 for _ in range(1100)]
        def frame_loader(path):return oldframes if path==oldrun else newframes
        def row_loader(path):return oldactions if path.parent==oldrun else newactions
        with patch.object(check,'frames',side_effect=frame_loader),patch.object(check,'rows',side_effect=row_loader),patch.object(check.horizon,'physics_rows',return_value=raw):
            prefix=check.verify_prefix(oldrun,newrun)
            self.assertEqual(prefix['first_decision_or_action_difference'],44)
            self.assertEqual((prefix['checked_control_states'],prefix['checked_physics_samples']),(44,430))
            newframes[43]['wheel_pose_p_qwxyz'][0]=.001
            changed=check.verify_prefix(oldrun,newrun)
            self.assertFalse(changed['matched'])
            self.assertIn('control43.wheel_pose_p_qwxyz',changed['mismatches'])

    def test_task_acceptance_does_not_erase_unknown_or_contact(self):
        base={'native_success_at_end':True,'reference_overlap_above_tol_frames':0,'unknown_geometry_frames':0,
              'late_stall_flag':False,'peak_hub_net_force_N':0.,'peak_leg_net_force_N':0.,'final_is_grasped':True,'grasp_loss_controls':[]}
        self.assertEqual(check.final.metric_acceptance(base),(True,True,True,True))
        self.assertEqual(check.final.metric_acceptance(dict(base,unknown_geometry_frames=1)),(False,True,False,None))
        self.assertEqual(check.final.metric_acceptance(dict(base,peak_hub_net_force_N=1.)),(True,False,False,True))


if __name__=='__main__':unittest.main()

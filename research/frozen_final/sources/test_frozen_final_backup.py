"""Portable regressions for independent-final scope, fair ablation and raw exports."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

import verify_frozen_final as check


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='ascii')


def reset(x):
    return {'actor_states':{name+'_pose_p_qwxyz':[x,0.,0.,1.,0.,0.,0.] for name in ('wheel','hub','leg')}}


def npy_payload():
    header=repr({'descr':'<f4','fortran_order':False,'shape':(1100,1,27)}).encode('ascii')
    header+=b' '*((64-(10+len(header)+1)%64)%64)+b'\n'
    return b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+struct.pack('<'+str(1100*27)+'f',*([0.]*(1100*27)))


def plot_fixture(root):
    from final_common import CHANNELS
    cases={}
    for case in check.CASES:
        metrics={}
        for method in check.METHODS:
            run=root/'cases'/case/'rollouts'/method;run.mkdir(parents=True)
            saved=[{'event':'frame','step':k,'native_success':False,'is_grasped':True,'worst_depth_mm':100.,'worst_align_dist_mm':2.} for k in range(111)]
            actions=[{'control':k,'decision':'unfiltered' if method.endswith('_only') else 'classical_advance','phase':'advance'} for k in range(1,111)]
            (run/'rollout.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in saved))
            (run/'filter_actions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in actions))
            geometry=[{'physics_sample':k,'geometry_valid':True,'reference_total_wheel_hub_overlap_mm3':0.} for k in range(1101)]
            unknown=case==check.CASES[0] and method=='CFM_learned_filter'
            if unknown:geometry[1005].update(geometry_valid=False,reference_total_wheel_hub_overlap_mm3=None)
            (run/'reference_geometry.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in geometry))
            folder=run/'measurements/evaluation';folder.mkdir(parents=True);chunk=folder/'chunk_000000.npy';chunk.write_bytes(npy_payload())
            write(folder/'manifest.json',{'closed':True,'errors':[],'num_envs':1,'sim_freq':200,'control_freq':20,'physics_batches':1100,
                'control_calls':110,'physics_dt_s':.005,'channels':CHANNELS,'chunks':[{'file':chunk.name,'sha256':check.digest(chunk),
                'start_physics_batch':1,'end_physics_batch':1100,'batches':1100}]})
            metrics[method]={'native_success_at_end':False,'reference_overlap_above_tol_frames':0,'unknown_geometry_frames':1 if unknown else 0,
                'late_stall_flag':True,'peak_hub_net_force_N':0.,'peak_leg_net_force_N':0.,'final_is_grasped':True,'grasp_loss_controls':[],
                'peak_reference_overlap_mm3':0.}
        cases[case]={'methods':metrics}
    summary={'evaluation_role':'independent_final_test','held_out_test':True,'cases':cases,'aggregates_by_method':check.original.aggregate_metrics(cases)}
    write(root/'frozen_final_comparison.json',summary)
    return summary


class FinalBackupChecks(unittest.TestCase):
    def test_two_new_plan_families_and_nineteen_exclusions(self):
        plan=check.read(Path(__file__).with_name('final_test_plan.json'))
        self.assertEqual(set(check.validate_plan(plan)),set(check.CASES))
        self.assertEqual(len(plan['historical_reset_conditions']),19)
        bad=copy.deepcopy(plan);bad['conditions'][0]['wheel_offset_seat_mm'][1]*=-1
        with self.assertRaises(ValueError):check.validate_plan(bad)

    def test_classical_model_calls_zero_and_no_learned_candidate(self):
        actions=[{'control':k,'learned_residual_arm':None,'candidate_checks':{}} for k in range(1,111)]
        bridge={'PPO_actor_forward_calls':110,'CFM_actor_forward_calls':0,'legacy_PPO_forward_calls':0,'learned_model_evaluations':0}
        self.assertEqual(check.original.verify_mode(actions,[],'PPO_classical_filter',bridge)['target_evaluations'],0)
        bad=dict(bridge,learned_model_evaluations=110)
        with self.assertRaisesRegex(ValueError,'wrong variant'):check.original.verify_mode(actions,[],'PPO_classical_filter',bad)
        actions[0]['candidate_checks']['learned_candidate']={'passed':True}
        with self.assertRaises(ValueError):check.original.verify_mode(actions,[],'PPO_classical_filter',bridge)

    def test_unfiltered_execution_is_not_corrected(self):
        actions=[{'control':k,'learned_residual_arm':None,'candidate_checks':{},'selected_check':None,
                  'ppo_proposal':[.1]*6+[.3],'executed_action':[.1]*6+[.3]} for k in range(1,111)]
        bridge={'PPO_actor_forward_calls':0,'CFM_actor_forward_calls':110,'legacy_PPO_forward_calls':0,'learned_model_evaluations':0}
        check.original.verify_mode(actions,[],'CFM_only',bridge)
        actions[0]['executed_action'][0]=0.
        with self.assertRaises(ValueError):check.original.verify_mode(actions,[],'CFM_only',bridge)

    def test_actual_new_initial_states_must_differ_from_each_other_and_R2(self):
        with tempfile.TemporaryDirectory() as temp:
            root,old=Path(temp)/'new',Path(temp)/'old'
            for i,case in enumerate(check.CASES):write(root/'cases'/case/'rollouts/PPO_only/reset_snapshot.json',reset(.005+i*.001))
            for i in range(4):write(old/'cases'/('fresh_combined_'+str(i+1))/'rollouts/PPO_only/reset_snapshot.json',reset(i*.01))
            self.assertEqual(check.verify_initial_novelty(root,old)['original_R2_actual_initial_states_compared'],4)
            write(root/'cases'/check.CASES[1]/'rollouts/PPO_only/reset_snapshot.json',reset(0.))
            with self.assertRaisesRegex(ValueError,'duplicates an exposed'):check.verify_initial_novelty(root,old)

    def test_unknown_or_contact_is_not_strict_success(self):
        metric={'native_success_at_end':True,'reference_overlap_above_tol_frames':0,'unknown_geometry_frames':0,'late_stall_flag':False,
                'peak_hub_net_force_N':0.,'peak_leg_net_force_N':0.,'final_is_grasped':True,'grasp_loss_controls':[]}
        self.assertTrue(check.original.metric_acceptance(metric)[2])
        self.assertFalse(check.original.metric_acceptance(dict(metric,unknown_geometry_frames=1))[2])
        self.assertFalse(check.original.metric_acceptance(dict(metric,peak_hub_net_force_N=1.))[2])

    def test_source_selection_is_bound_to_accepted_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);write(root/'copy.json',{'value':1});sha=check.digest(root/'copy.json')
            write(root/'selection.json',{'files_sha256':{'original.json':sha},'copied_relative_paths':{'original.json':'copy.json'}})
            check.bind_selection(root,'selection.json',{'original.json':sha})
            write(root/'copy.json',{'value':2})
            with self.assertRaisesRegex(ValueError,'Copied frozen source'):check.bind_selection(root,'selection.json',{'original.json':sha})

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'),'Optional plot library is unavailable')
    def test_twelve_run_exports_preserve_unknown_and_missing_initial_force(self):
        from export_frozen_final_plots import export_plots
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);summary=plot_fixture(root);result=export_plots(root,root/'report_assets')
            self.assertEqual((result['control_rows'],result['physics_rows_including_initial_states']),(1332,13212))
            self.assertEqual(len(result['products']),10)
            check.verify_plot_exports(root,summary)
            path=root/'report_assets/physics_metrics.csv';original=path.read_text();lines=original.splitlines()
            header=lines[0].split(',');index=header.index('reference_overlap_mm3')
            for n,line in enumerate(lines[1:],1):
                fields=line.split(',')
                if fields[0]==check.CASES[0] and fields[1]=='CFM_learned_filter' and fields[2]=='1005':
                    fields[index]='0';lines[n]=','.join(fields);break
            path.write_text('\n'.join(lines)+'\n')
            manifest=check.read(root/'report_assets/plot_manifest.json')
            for product in manifest['products']:
                if product['path']==path.name:product['sha256']=check.digest(path)
            write(root/'report_assets/plot_manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'Unknown geometry'):check.verify_plot_exports(root,summary)


if __name__=='__main__':unittest.main()

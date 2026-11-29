"""Standard-library-only synthetic tests for freeze and backup boundaries."""
import io
import csv
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile
from freeze_method import accepted_learned_outcomes,digest,freeze_index,save,verify_index
from verify_cfm_start import numeric_rows_from_npz,prediction_metrics,verify_training

class Tests(unittest.TestCase):
    def test_snapshot_rejects_mutation_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'a').write_text('first')
            sha=freeze_index(root,'files.sha256');verify_index(root,'files.sha256',sha)
            (root/'b').write_text('extra')
            with self.assertRaises(ValueError):verify_index(root,'files.sha256',sha)
            (root/'b').unlink();(root/'a').write_text('changed')
            with self.assertRaises(ValueError):verify_index(root,'files.sha256',sha)
    def test_npz_decoder_is_numeric_and_shape_checked(self):
        header=repr(dict(descr='<f4',fortran_order=False,shape=(2,7))).encode('latin1')+b'\n'
        payload=b'\x93NUMPY'+b'\x01\x00'+struct.pack('<H',len(header))+header+struct.pack('<14f',*range(14))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'data.npz'
            with zipfile.ZipFile(path,'w') as archive:archive.writestr('obs.npy',payload)
            result=numeric_rows_from_npz(path,'obs',2)
            self.assertEqual(result[1],list(map(float,range(7,14))))
            with self.assertRaises(ValueError):numeric_rows_from_npz(path,'obs',3)
    def test_clipping_does_not_hide_preclip_errors(self):
        metric=prediction_metrics([[2.]*7],[[1.]*7],[[0.]*7])
        self.assertEqual(metric['pre_clip_arm6_mse'],4.)
        self.assertEqual(metric['post_clip_arm6_mse'],1.)
        self.assertEqual(metric['rows_with_any_clip'],1)
    def test_frozen_acceptance_does_not_invent_actual_lateral_gate(self):
        metric=dict(native_success_at_end=True,final_is_grasped=True,grasp_loss_controls=[],
            reference_overlap_above_tol_frames=0,unknown_geometry_frames=0,valid_geometry_frames=1001,
            peak_hub_net_force_N=0.,peak_leg_net_force_N=0.,late_stall_flag=False,
            insertion_with_retained_grip_and_zero_measured_contact=True,worst_lateral_at_end_mm=2.467)
        summary=dict(status='complete',recording_valid=True,completed_rollouts=4,
            all_runtime_input_checks_passed=True,all_prefix_comparisons_passed=True,source_unchanged=True,
            cases={case:dict(methods={'Learned_terminal_hold':dict(metric)})
                for case in ('val_combined_neg','val_combined_pos')})
        self.assertEqual(len(accepted_learned_outcomes(summary)),2)
        summary['cases']['val_combined_neg']['methods']['Learned_terminal_hold']['peak_hub_net_force_N']=1.
        with self.assertRaises(ValueError):accepted_learned_outcomes(summary)
    def test_saved_training_metrics_and_selection_are_independently_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'dataset';training=root/'training';data.mkdir();training.mkdir()
            (data/'cfm_dataset_files.sha256').write_text('synthetic index')
            save(data/'normalization.json',{'synthetic':True});save(training/'normalization.json',{'synthetic':True})
            (training/'best_model.pt').write_bytes(b'synthetic checkpoint bytes; not a tensor')
            spec=dict(observation_dimension=7,action_dimension=7,time_dimension=1,
                hidden_dimensions=[64,64],trainable_parameters=5639)
            summary=dict(status='complete',source_unchanged=True,learner_trained=True,new_PPO_training=False,
                new_closed_loop_rollouts=0,reserved_rollouts_executed=0,test_rows_used=0,
                runtime_filter_ready=False,safety_guarantee=False,
                source_dataset_snapshot_sha256=digest(data/'cfm_dataset_files.sha256'),
                train_rows=300,validation_rows=200,training_families=3,validation_families=2,
                checkpoint_sha256=digest(training/'best_model.pt'),normalization_sha256=digest(training/'normalization.json'),
                model_spec=spec,sampling_spec={'steps':32},epochs_run=1000,optimizer_steps=5000,selected_epoch=10,
                selected_model_metrics={},per_family_metrics={},baselines={})
            save(training/'training_config.json',{'config':{'epochs':1000,'batch_size':64,'seed':785}})
            with (training/'learning_curve.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['epoch','validation_post_clip_arm6_mse','validation_fixed_velocity_mse'])
                writer.writeheader();writer.writerows(dict(epoch=e,validation_post_clip_arm6_mse=0.,validation_fixed_velocity_mse=0.) for e in range(10,1001,10))
            arrays={};identities=[]
            for split,count in [('train',300),('validation',200)]:
                obs=[[0.,0.,0.,1.,0.,0.,0.] for _ in range(count)];actions=[[0.]*7 for _ in range(count)]
                arrays[split]=(obs,actions);metric=prediction_metrics(actions,actions,actions)
                summary['selected_model_metrics'][split]=metric
                summary['baselines'][split]={name:metric for name in ('train_action_mean','train_ridge_linear')}
                summary['per_family_metrics'][split]={}
                with (training/(split+'_predictions.jsonl')).open('w') as stream:
                    for i,(o,a) in enumerate(zip(obs,actions)):
                        family=split+str(i//100);control=i%100+1
                        row=dict(split=split,row=i,observation=o,teacher_action=a,initial_noise=[0.]*7,
                            cfm_pre_clip_action=a,cfm_action=a,baselines={name:a for name in ('train_action_mean','train_ridge_linear')},
                            case=family,family=family,control=control,pre_action_frame=control-1)
                        stream.write(json.dumps(row)+'\n')
                        identities.append(dict(split=split,case_id=family,family=family,control=control,pre_action_frame=control-1))
                        summary['per_family_metrics'][split][family]=prediction_metrics([[0.]*7]*100,[[0.]*7]*100,[[0.]*7]*100)
            with (data/'row_index.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(identities[0]));writer.writeheader();writer.writerows(identities)
            save(training/'summary.json',summary);freeze_index(training,'training_files.sha256')
            verified,_=verify_training(training,arrays,data)
            self.assertEqual(verified['selected_epoch'],10)
            summary['selected_epoch']=20;save(training/'summary.json',summary);freeze_index(training,'training_files.sha256')
            with self.assertRaises(ValueError):verify_training(training,arrays,data)

if __name__=='__main__':unittest.main()

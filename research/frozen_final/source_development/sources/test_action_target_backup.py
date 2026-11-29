"""Standard-library backup regressions; no real trained model is loaded."""
import copy
import hashlib
import io
import csv
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile
import verify_action_target_training as verify


def write_npz(path,columns,value=0.,shape=None,dtype='<f4'):
    shape=shape or (2,columns)
    header=repr(dict(descr=dtype,fortran_order=False,shape=shape)).encode('ascii')
    header+=b' '*((16-(10+len(header)+1)%16)%16)+b'\n'
    raw=b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header
    raw+=struct.pack('<'+str(math.prod(shape))+'f',*([value]*math.prod(shape)))
    with zipfile.ZipFile(path,'w') as archive:archive.writestr('X.npy',raw)


def synthetic_norm():
    identities=[dict(family=family) for family in sorted(verify.FAMILIES['train']) for _ in range(100)]
    x=[[0.]*84 for _ in range(300)]
    norm=dict(fitted_split='train',source_rows=300,validation_rows_used=0,held_out_rows_used=0,
        minimum_scale=.001,active_feature_threshold=1e-8,source_families=sorted(verify.FAMILIES['train']),
        input_mean=[0.]*84,input_scale=[verify.f32(.001)]*84,active_features=[False]*84)
    return norm,x,identities


class Tests(unittest.TestCase):
    def test_npz_84D_numeric_shape_and_nonfinite_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'array.npz'
            write_npz(path,84,value=.25)
            self.assertEqual(verify.numeric_rows_from_npz(path,'X',2,84),[[.25]*84]*2)
            with self.assertRaisesRegex(ValueError,'shape'):
                verify.numeric_rows_from_npz(path,'X',2,90)
            write_npz(path,84,value=float('nan'))
            with self.assertRaisesRegex(ValueError,'Nonfinite'):
                verify.numeric_rows_from_npz(path,'X',2,84)

    def test_train_normalization_and_active_mask_recomputed(self):
        norm,x,identities=synthetic_norm()
        verify.verify_normalization(norm,x,identities)
        contaminated=copy.deepcopy(norm);contaminated['input_mean'][0]=.1
        with self.assertRaisesRegex(ValueError,'TRAIN input mean'):
            verify.verify_normalization(contaminated,x,identities)
        contaminated=copy.deepcopy(norm);contaminated['active_features'][0]=True
        with self.assertRaisesRegex(ValueError,'mask'):
            verify.verify_normalization(contaminated,x,identities)
        contaminated=copy.deepcopy(norm);contaminated['validation_rows_used']=200
        with self.assertRaisesRegex(ValueError,'provenance'):
            verify.verify_normalization(contaminated,x,identities)

    def test_ridge_stationarity_and_train_mean_detect_fit_leak(self):
        norm,x,identities=synthetic_norm();target=[[.125]*6 for _ in range(300)]
        parameters=dict(fitted_split='train',source_rows=300,validation_rows_used=0,
            ridge_lambda=1.,ridge_intercept_regularized=False,train_action_mean=[.125]*6,
            standardized_linear_weights85x6=[[0.]*6 for _ in range(84)]+[[.125]*6],
            **{k:copy.deepcopy(norm[k]) for k in ('input_mean','input_scale','active_features')})
        result=verify.verify_baseline_parameters(parameters,norm,(x,target),identities)
        self.assertEqual(result['TRAIN_ridge_normal_equation_max_abs_residual'],0.)
        parameters['standardized_linear_weights85x6'][-1][0]=.135
        with self.assertRaisesRegex(ValueError,'weighted ridge'):
            verify.verify_baseline_parameters(parameters,norm,(x,target),identities)

    def test_metrics_use_absolute_labels_clipping_and_family_macro(self):
        prediction=[[2.]*6,[0.]*6,[0.]*6]
        target=[[0.]*6]*3;identity=[dict(family=f) for f in ('a','b','b')]
        metric=verify.action_metrics(prediction,target,identity)
        self.assertAlmostEqual(metric['pre_clip_arm6_mse'],4/3)
        self.assertAlmostEqual(metric['post_clip_arm6_mse'],1/3)
        self.assertEqual(metric['family_macro_pre_clip_arm6_mse'],2.)
        self.assertEqual(metric['family_macro_post_clip_arm6_mse'],.5)
        self.assertEqual(metric['rows_with_any_clip'],1)
        wrong=copy.deepcopy(metric);wrong['post_clip_arm6_mse']=4/3
        with self.assertRaisesRegex(ValueError,'Recomputed'):
            verify.compare_metrics(wrong,metric,'test')

    def test_fixed_checkpoint_selection_uses_dev_preclip_and_earliest_tie(self):
        curve=[dict(epoch=str(k),validation_pre_clip_arm6_mse='1.0') for k in [1]+list(range(10,1001,10))]
        curve[4]['validation_pre_clip_arm6_mse']='0.2'
        curve[5]['validation_pre_clip_arm6_mse']='0.2'
        self.assertEqual(verify.select_checkpoint(curve)['epoch'],curve[4]['epoch'])
        with self.assertRaisesRegex(ValueError,'coverage'):
            verify.select_checkpoint(curve[:-1])
        curve[4]['validation_pre_clip_arm6_mse']='nan'
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            verify.select_checkpoint(curve)

    def test_saved_training_schema_without_loading_any_model(self):
        # This temporary fixture simulates saved files; it is never scientific evidence.
        norm,train_x,train_ids=synthetic_norm()
        def identify(groups):
            return [dict(case_id=f,family=f,control=str(k),pre_action_frame=str(k-1))
                for f in sorted(groups) for k in range(1,101)]
        identity={s:identify(verify.FAMILIES[s]) for s in ('train','validation')}
        data={s:([[0.]*84 for _ in r],[[.125]*6 for _ in r]) for s,r in identity.items()}
        selected={s:verify.action_metrics(y,y,identity[s]) for s,(x,y) in data.items()}
        initial={s:verify.action_metrics([[0.]*6 for _ in y],y,identity[s]) for s,(x,y) in data.items()}
        base={s:{n:copy.deepcopy(selected[s]) for n in ('train_action_mean','train_ridge_linear')} for s in data}
        parameters=dict(fitted_split='train',source_rows=300,validation_rows_used=0,ridge_lambda=1.,
            ridge_intercept_regularized=False,train_action_mean=[.125]*6,
            standardized_linear_weights85x6=[[0.]*6 for _ in range(84)]+[[.125]*6],
            **{k:copy.deepcopy(norm[k]) for k in ('input_mean','input_scale','active_features')})
        config=dict(seed=785,maximum_epochs=1000,batch_size=64,learning_rate=.001,weight_decay=.0001,
            optimizer='AdamW',evaluation_interval=10,input_dimension=84,output_dimension=6,
            hidden_dimensions=[32,32],parameter_count=3974)
        with tempfile.TemporaryDirectory(prefix='synthetic-backup-schema-') as folder:
            root=Path(folder);dataset=root/'dataset';training=root/'training';dataset.mkdir();training.mkdir()
            (dataset/'fixture.txt').write_text('Synthetic fixture; no real teacher data or trained model.')
            (dataset/'action_target_dataset_files.sha256').write_text(verify.digest(dataset/'fixture.txt')+'  fixture.txt\n')
            dataset_sha=verify.digest(dataset/'action_target_dataset_files.sha256')
            def save(name,value):(training/name).write_text(json.dumps(value)+'\n')
            save('normalization.json',norm);save('initial_metrics.json',initial)
            save('baseline_parameters.json',parameters);save('baseline_results.json',base)
            save('training_config.json',dict(config=config,device='cpu',dataset_snapshot_sha256=dataset_sha,
                dataset_files_sha256=verify.declarations(dataset/'action_target_dataset_files.sha256')))
            (training/'best_model.pt').write_bytes(b'SYNTHETIC FILE. No model state is present or loaded.')
            for split,(x,y) in data.items():
                prediction=[]
                for i,(feature,target,row) in enumerate(zip(x,y,identity[split])):
                    prediction.append(dict(split=split,row=i,case=row['case_id'],family=row['family'],
                        control=int(row['control']),pre_action_frame=int(row['pre_action_frame']),feature84=feature,
                        teacher_action6=target,action_pre_clip=target,action_clipped=target,
                        baselines={n:target for n in ('train_action_mean','train_ridge_linear')}))
                (training/f'predictions_{split}.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in prediction))
            with (training/'learning_curve.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['epoch','train_pre_clip_arm6_mse','validation_pre_clip_arm6_mse'])
                writer.writeheader();writer.writerows(dict(epoch=k,train_pre_clip_arm6_mse=0.,validation_pre_clip_arm6_mse=0.) for k in [1]+list(range(10,1001,10)))
            summary=dict(status='complete',learner_trained=True,runtime_filter_ready=False,
                method_version='proposal_independent_action_target_v1',train_rows=300,validation_rows=200,
                training_families=sorted(verify.FAMILIES['train']),validation_families=sorted(verify.FAMILIES['validation']),
                neural_input_dimension=84,output_dimension=6,parameter_count=3974,current_proposal_in_neural_input=False,
                validation_used_for_optimizer_updates=False,normalization_fitted_split='train',new_physics_rollouts=0,
                held_out_rows_read=0,video_generated=False,checkpoint_reload_predictions_identical=True,
                dataset_snapshot_sha256=dataset_sha,checkpoint_sha256=verify.digest(training/'best_model.pt'),
                epochs_run=1000,optimizer_updates=5000,selected_epoch=1,selected_model_metrics=selected,baselines=base)
            save('summary.json',summary)
            files=sorted(p for p in training.rglob('*') if p.is_file())
            (training/'training_files.sha256').write_text(''.join(verify.digest(p)+'  '+p.relative_to(training).as_posix()+'\n' for p in files))
            result,metrics,baseline=verify.verify_training(training,data,identity,norm,dataset)
            self.assertEqual(result['selected_epoch'],1)
            self.assertEqual(metrics['validation']['action_target']['pre_clip_arm6_mse'],0.)
            self.assertEqual(baseline['TRAIN_ridge_normal_equation_max_abs_residual'],0.)

    def test_evidence_index_exact_coverage_and_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=root/'proof.txt';data.write_text('original')
            index=root/'snapshot.sha256';index.write_text(verify.digest(data)+'  proof.txt\n')
            anchor=verify.digest(index)
            self.assertEqual(verify.verify_index(root,index.name,anchor),1)
            data.write_text('changed')
            with self.assertRaisesRegex(ValueError,'Changed evidence'):
                verify.verify_index(root,index.name,anchor)
            index.write_text('0'*64+'  ../escape\n')
            with self.assertRaisesRegex(ValueError,'Unsafe'):
                verify.declarations(index)


if __name__=='__main__':unittest.main()

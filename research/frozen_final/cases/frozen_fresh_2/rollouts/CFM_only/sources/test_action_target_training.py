#!/usr/bin/env python3
"""Synthetic-only tests. No real policy weights, physics, or training data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import export_action_targets as export_module
import target_model as tm
import train_action_target as training


def synthetic_dataset(root):
    rng = np.random.default_rng(785)
    data = {}
    families = {'train':['train_a','train_b','train_c'], 'validation':['dev_a','dev_b']}
    for split, names in families.items():
        n=100*len(names);x=rng.normal(size=(n,84)).astype(np.float32);x[:,83]=1.
        y=np.tanh(x[:,:6]*0.2).astype(np.float32)
        ids=np.repeat(np.asarray(names),100);control=np.tile(np.arange(1,101,dtype=np.int32),len(names))
        np.savez_compressed(root/(split+'.npz'),X=x,teacher_arm=y,case_ids=ids,family_ids=ids,control=control,pre_action_frame=control-1)
        data[split]=dict(X=x,teacher_arm=y,family_indices={f:np.flatnonzero(ids==f) for f in names})
    mean,scale,active=tm.fit_normalizer(data['train']['X'],data['train']['family_indices'])
    norm=dict(input_mean=mean.tolist(),input_scale=scale.tolist(),active_features=active.tolist(),fitted_split='train',validation_rows_used=0,held_out_rows_used=0)
    export_module.save(root/'normalization.json',norm)
    export_module.save(root/'dataset_manifest.json',dict(input_dimension=84,target_dimension=6,train_rows=300,validation_rows=200,current_proposal_used_as_model_input=False,held_out_rows=0,split_families=families))
    export_module.snapshot(root,'action_target_dataset_files.sha256')
    return data


class TargetTests(unittest.TestCase):
    def test_shape_architecture_and_mask(self):
        model=tm.ActionTargetMLP()
        self.assertEqual(sum(p.numel() for p in model.parameters()),3974)
        self.assertEqual(tuple(model(torch.zeros(2,84)).shape),(2,6))
        with self.assertRaises(ValueError):model(torch.zeros(2,90))
        with self.assertRaises(ValueError):model(torch.full((1,84),float('nan')))

    def test_residual_not_clipped(self):
        model=tm.ActionTargetMLP()
        with torch.no_grad():model.network[-1].bias.fill_(4.)
        x=torch.zeros(1,84);p=torch.full((1,6),-1.)
        delta=model.residual(x,p)
        self.assertTrue(torch.equal(delta,torch.full((1,6),2.)))
        self.assertTrue(torch.equal(p+delta,model.action(x)))

    def test_family_weighted_train_normalizer(self):
        x=np.zeros((3,84));x[2,:]=6.
        mean,scale,active=tm.fit_normalizer(x,{'a':[0,1],'b':[2]})
        np.testing.assert_array_equal(mean,np.full(84,3.,np.float32))
        np.testing.assert_array_equal(scale,np.full(84,3.,np.float32))
        self.assertTrue(active.all())
        with self.assertRaises(ValueError):tm.family_weights(3,{'a':[0,1],'b':[1,2]})

    def test_saved_dataset_and_norm_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);synthetic_dataset(root)
            views,norm,sha,bindings=training.load_data(root)
            self.assertEqual(views['validation']['X'].shape,(200,84))
            norm['input_mean'][0]+=1
            export_module.save(root/'normalization.json',norm)
            with self.assertRaises(ValueError):training.load_data(root)
            export_module.snapshot(root,'action_target_dataset_files.sha256')
            with self.assertRaises(ValueError):training.load_data(root)

    def test_mean_ridge_uses_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=synthetic_dataset(Path(tmp));mean,scale,active=tm.fit_normalizer(data['train']['X'],data['train']['family_indices'])
            pred,params=training.baselines(data,mean,scale,active)
            old=np.asarray(params['standardized_linear_weights85x6'])
            data['validation']['teacher_arm'][:]=.99
            _,new=training.baselines(data,mean,scale,active)
            np.testing.assert_array_equal(old,np.asarray(new['standardized_linear_weights85x6']))
            self.assertEqual(old.shape,(85,6))

    def test_synthetic_training_pipeline_and_safe_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/'dataset';dataset.mkdir();synthetic_dataset(dataset)
            config=dict(training.CONFIG,maximum_epochs=2,evaluation_interval=1,progress_interval=1)
            with patch.object(training,'CONFIG',config):training.train(dataset,root/'training')
            summary=json.loads((root/'training/summary.json').read_text())
            self.assertEqual(summary['optimizer_updates'],10)
            self.assertTrue(summary['checkpoint_reload_predictions_identical'])
            self.assertFalse(summary['runtime_filter_ready'])
            model,payload=tm.load_target(root/'training/best_model.pt')
            self.assertEqual(payload['input_dimension'],84)
            with self.assertRaises(ValueError):tm.load_target(root/'training/best_model.pt','0'*64)
            self.assertEqual(len((root/'training/predictions_validation.jsonl').read_text().splitlines()),200)


if __name__=='__main__':unittest.main()

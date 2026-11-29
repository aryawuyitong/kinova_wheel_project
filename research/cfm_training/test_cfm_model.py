"""Synthetic CFM path, sampler and input-contract tests; no real data training."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from cfm_model import (ConditionalVectorField,MODEL_SPEC,conditional_path,
    flow_matching_loss,euler_proposal,fixed_initial_noise,initial_noise_for_control)
from cfm_model import load_policy
from train_cfm import prediction_metrics,checkpoint


class ConstantField(nn.Module):
    def forward(self,observation,time,action_state):return torch.ones_like(action_state)*.5


class CFMTests(unittest.TestCase):
    def normalizer(self):
        return dict(obs_mean=[0.]*7,obs_scale=[1.]*7,action_mean=[0.]*7,action_scale=[1.]*7)

    def test_path_endpoints_and_exact_velocity(self):
        noise=torch.arange(14,dtype=torch.float32).reshape(2,7)
        target=torch.flip(noise,dims=(1,))
        for t,expected in ((0.,noise),(1.,target),(.5,(noise+target)/2)):
            state,velocity=conditional_path(noise,target,torch.full((2,1),t))
            torch.testing.assert_close(state,expected)
            torch.testing.assert_close(velocity,target-noise)

    def test_zero_loss_for_exact_straight_path_velocity(self):
        obs=torch.zeros((2,7));noise=torch.ones((2,7));target=noise+.5
        loss=flow_matching_loss(ConstantField(),obs,target,noise=noise,time=torch.full((2,1),.3))
        self.assertEqual(float(loss),0.)

    def test_model_is_small_and_requires_only_declared_condition(self):
        model=ConditionalVectorField()
        self.assertEqual(sum(p.numel() for p in model.parameters()),MODEL_SPEC['trainable_parameters'])
        out=model(torch.zeros((3,7)),torch.zeros((3,1)),torch.zeros((3,7)))
        self.assertEqual(tuple(out.shape),(3,7))
        for bad in (torch.zeros((3,90)),torch.zeros((3,14))):
            with self.assertRaises(ValueError):model(bad,torch.zeros((3,1)),torch.zeros((3,7)))

    def test_euler_integrates_known_velocity_and_keeps_preclip_output(self):
        obs=torch.zeros((2,7));noise=torch.ones((2,7))
        result=euler_proposal(ConstantField(),obs,self.normalizer(),noise,steps=32)
        torch.testing.assert_close(result['pre_clip_action'],torch.full((2,7),1.5))
        torch.testing.assert_close(result['action'],torch.ones((2,7)))

    def test_noise_is_reproducible_and_distinct_across_rows(self):
        one=fixed_initial_noise(5,785);two=fixed_initial_noise(5,785)
        torch.testing.assert_close(one,two,rtol=0,atol=0)
        self.assertFalse(torch.equal(one[0],one[1]))
        self.assertFalse(torch.equal(one,fixed_initial_noise(5,786)))

    def test_runtime_noise_does_not_depend_on_other_branch_rng_calls(self):
        before=initial_noise_for_control(50)
        torch.randn(300)
        after=initial_noise_for_control(50)
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        self.assertFalse(torch.equal(before,initial_noise_for_control(51)))

    def test_clipping_cannot_hide_preclip_error(self):
        pre=np.full((2,7),2.);post=np.ones((2,7));target=np.ones((2,7))
        metrics=prediction_metrics(pre,post,target)
        self.assertEqual(metrics['pre_clip_arm6_mse'],1.)
        self.assertEqual(metrics['post_clip_arm6_mse'],0.)
        self.assertEqual(metrics['coordinate_clip_fraction'],1.)
        self.assertEqual(metrics['rows_with_any_clip'],2)

    def test_checkpoint_is_weights_only_loadable_with_plain_normalization(self):
        model=ConditionalVectorField()
        data=checkpoint(model,self.normalizer(),10,{'post_clip_arm6_mse':.1},'0'*64)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt';torch.save(data,path)
            restored,norm,metadata=load_policy(path)
            self.assertEqual(norm,self.normalizer())
            self.assertEqual(metadata['epoch'],10)
            self.assertEqual(metadata['closed_loop_rollouts'],0)
            self.assertEqual(set(restored.state_dict()),set(model.state_dict()))

    def test_synthetic_flow_loss_has_finite_trainable_gradient(self):
        model=ConditionalVectorField()
        loss=flow_matching_loss(model,torch.zeros((2,7)),torch.ones((2,7)),
            noise=torch.zeros((2,7)),time=torch.full((2,1),.5))
        loss.backward()
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                            for p in model.parameters()))


if __name__=='__main__':unittest.main()

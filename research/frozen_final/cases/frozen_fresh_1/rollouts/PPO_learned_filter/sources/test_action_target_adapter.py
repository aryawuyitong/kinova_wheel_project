"""Synthetic proposer-invariance tests; no real checkpoint or rollout is used."""
from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
import torch
from torch import nn
from action_target_adapter import ActionTargetResidualAdapter,residual_from_target,load_action_target_component


class ToyNormalizingTarget(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.full((84,),.25))
        self.register_buffer('scale',torch.full((84,),2.))
        active=torch.ones(84,dtype=torch.bool);active[0]=False
        self.register_buffer('active',active)
        self.last_input=None;self.calls=0

    def forward(self,history):
        self.last_input=history.detach().clone();self.calls+=1
        z=torch.where(self.active,(history-self.mean)/self.scale,torch.zeros_like(history))
        return z[:,:6]


class ConstantTarget(nn.Module):
    def __init__(self,values):
        super().__init__();self.register_buffer('values',torch.as_tensor(values,dtype=torch.float32))
    def forward(self,history):return self.values.expand(history.shape[0],-1)


class AdapterTests(unittest.TestCase):
    def features(self,count=2):
        x=torch.zeros((count,90),dtype=torch.float32)
        x[:,:84]=.75
        return x

    def test_neural_input_excludes_current_proposal_and_normalizes_once(self):
        model=ToyNormalizingTarget().train();adapter=ActionTargetResidualAdapter(model)
        x=self.features();x[:,84:]=.5;original=x.clone()
        residual=adapter(x)
        expected=torch.full((2,6),.25);expected[:,0]=0.
        torch.testing.assert_close(model.last_input,x[:,:84],atol=0,rtol=0)
        torch.testing.assert_close((x[:,84:]+residual).clamp(-1,1),expected,atol=1e-7,rtol=0)
        torch.testing.assert_close(x,original,atol=0,rtol=0)
        self.assertFalse(model.training)

    def test_current_proposal_mutation_leaves_the_learned_candidate_unchanged(self):
        adapter=ActionTargetResidualAdapter(ToyNormalizingTarget())
        left=self.features();right=left.clone()
        left[:,84:]=-1.;right[:,84:]=1.
        a=adapter.arm_action(left);b=adapter.arm_action(right)
        torch.testing.assert_close(a,b,atol=1e-7,rtol=0)
        self.assertEqual(adapter.last_record['neural_input_dimension'],84)

    def test_residual_is_not_clipped_before_reconstruction(self):
        target=torch.tensor([[1.,-1.,.5,-.5,0.,.25]])
        proposal=torch.tensor([[-1.,1.,-.5,.5,1.,-.75]])
        residual=residual_from_target(target,proposal)
        self.assertEqual(float(residual[0,0]),2.)
        self.assertEqual(float(residual[0,1]),-2.)
        torch.testing.assert_close((proposal+residual).clamp(-1,1),target,atol=1e-7,rtol=0)
        self.assertFalse(torch.allclose((proposal+residual.clamp(-1,1)).clamp(-1,1),target))

    def test_absolute_target_is_clipped_before_subtracting_the_proposal(self):
        adapter=ActionTargetResidualAdapter(ConstantTarget([2.,-2.,.4,-.4,0.,.9]))
        x=self.features(1);x[:,84:]=torch.tensor([[-1.,1.,-.9,.9,-.5,-.8]])
        result=adapter.arm_action(x)
        torch.testing.assert_close(result,torch.tensor([[1.,-1.,.4,-.4,0.,.9]]),atol=1e-7,rtol=0)
        self.assertFalse(adapter.last_record['residual_clipped'])

    def test_inactive_history_feature_remains_masked_inside_target_model(self):
        adapter=ActionTargetResidualAdapter(ToyNormalizingTarget())
        x=self.features();first=adapter.arm_action(x)
        x[:,0]=12345.
        second=adapter.arm_action(x)
        torch.testing.assert_close(first,second,atol=0,rtol=0)

    def test_reconstruction_holds_for_many_bounded_synthetic_proposals(self):
        generator=torch.Generator().manual_seed(785)
        proposal=2*torch.rand((1000,6),generator=generator)-1
        target=2*torch.rand((1000,6),generator=generator)-1
        residual=residual_from_target(target,proposal)
        torch.testing.assert_close((proposal+residual).clamp(-1,1),target,atol=1e-7,rtol=0)

    def test_rejects_wrong_shape_nonfinite_and_unbounded_proposals(self):
        adapter=ActionTargetResidualAdapter(ToyNormalizingTarget())
        for x in (torch.zeros((1,84)),torch.zeros((1,96)),torch.full((1,90),float('nan'))):
            with self.subTest(shape=tuple(x.shape)):
                with self.assertRaises(ValueError):adapter(x)
        bad=self.features();bad[:,84:]=1.01
        with self.assertRaises(ValueError):adapter(bad)
        with self.assertRaises(ValueError):residual_from_target(torch.full((1,6),float('inf')),torch.zeros((1,6)))

    def test_metadata_is_copied_and_does_not_claim_safety(self):
        spec=ActionTargetResidualAdapter.adapter_spec();spec['neural_input_dimension']=999
        self.assertEqual(ActionTargetResidualAdapter.adapter_spec()['neural_input_dimension'],84)
        self.assertIn('Safety guarantee',ActionTargetResidualAdapter.adapter_spec()['not_established'])

    def test_real_architecture_loader_accepts_only_the_bound_synthetic_checkpoint(self):
        from target_model import ActionTargetMLP,MODEL_KIND,MODEL_VERSION,PARAMETER_COUNT
        model=ActionTargetMLP()
        self.assertEqual(sum(p.numel() for p in model.parameters()),3974)
        payload=dict(schema_version=1,kind=MODEL_KIND,method_version=MODEL_VERSION,
            input_dimension=84,output_dimension=6,parameter_count=PARAMETER_COUNT,selected_epoch=1,
            dataset_snapshot_sha256='0'*64,model_state_dict=model.state_dict())
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'synthetic.pt';torch.save(payload,path)
            adapter,metadata=load_action_target_component(path,expected_dataset_snapshot='0'*64)
            x=self.features();x[:,84:]=.5
            torch.testing.assert_close(adapter.arm_action(x),torch.zeros((2,6)),atol=1e-7,rtol=0)
            self.assertEqual(metadata['dataset_snapshot_sha256'],'0'*64)
            with self.assertRaises(ValueError):load_action_target_component(path,expected_dataset_snapshot='1'*64)


if __name__=='__main__':unittest.main()

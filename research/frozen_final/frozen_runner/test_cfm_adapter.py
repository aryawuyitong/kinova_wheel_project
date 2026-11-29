"""Synthetic adapter checks only; no trained CFM weights or physics are used."""
from __future__ import annotations

import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import torch
from torch import nn

from cfm_actor_adapter import CFMProposalActor
from cfm_model import initial_noise_for_control


class ConstantField(nn.Module):
    def __init__(self):
        super().__init__()
        self.placeholder=nn.Parameter(torch.zeros(()))

    def forward(self,observation,time,action_state):
        return torch.ones_like(action_state)*.5


class ObservationField(ConstantField):
    def forward(self,observation,time,action_state):
        return observation


class AdapterTests(unittest.TestCase):
    def norm(self):
        return dict(obs_mean=[0.]*7,obs_scale=[1.]*7,action_mean=[0.]*7,action_scale=[1.]*7)

    def test_preclip_actor_return_preserves_worker_clipping_semantics(self):
        actor=CFMProposalActor(ConstantField(),self.norm(),lambda:1)
        obs=torch.zeros((1,7),dtype=torch.float32)
        raw=actor(obs)
        expected=initial_noise_for_control(1)+.5
        torch.testing.assert_close(raw,expected,atol=1e-6,rtol=0)
        self.assertEqual(tuple(raw.shape),(1,7))
        self.assertTrue(bool((torch.abs(raw)>1.).any()))
        torch.testing.assert_close(torch.tensor(actor.last_record['pre_clip_action7']),expected[0],atol=1e-6,rtol=0)
        torch.testing.assert_close(torch.tensor(actor.last_record['clipped_proposal7']),expected[0].clamp(-1.,1.),atol=1e-6,rtol=0)

    def test_condition_normalization_is_applied_once_to_native_seven_values(self):
        norm=dict(obs_mean=[.25]*7,obs_scale=[2.]*7,action_mean=[.1]*7,action_scale=[.25]*7)
        obs=torch.tensor([[.5,.6,.7,.8,.9,1.,1.1]],dtype=torch.float32)
        original=obs.clone()
        actor=CFMProposalActor(ObservationField(),norm,lambda:1)
        raw=actor(obs)
        expected=(initial_noise_for_control(1)+(obs-.25)/2.)*.25+.1
        torch.testing.assert_close(raw,expected,atol=2e-6,rtol=0)
        torch.testing.assert_close(obs,original,atol=0,rtol=0)
        self.assertEqual(actor.last_record['native_observation7'],obs[0].tolist())

    def test_model_clipping_is_distinct_from_native_gripper_bounds(self):
        low=torch.tensor([[-1.,-1.,-1.,-1.,-1.,-1.,0.]])
        high=torch.tensor([[1.,1.,1.,1.,1.,1.,.8]])
        for mean,model_gripper,native_gripper in ((2.,1.,.8),(-2.,-1.,0.)):
            norm=self.norm();norm['action_mean'][6]=mean;norm['action_scale'][6]=.000001
            actor=CFMProposalActor(ConstantField(),norm,lambda:1)
            raw=actor(torch.zeros((1,7)))
            model_clip=raw.clamp(-1.,1.)
            native_clip=torch.maximum(torch.minimum(raw,high),low)
            native_after_model=torch.maximum(torch.minimum(model_clip,high),low)
            self.assertAlmostEqual(float(model_clip[0,6]),model_gripper,places=6)
            self.assertAlmostEqual(float(native_clip[0,6]),native_gripper,places=6)
            torch.testing.assert_close(native_clip,native_after_model,atol=0,rtol=0)

    def test_two_variants_share_per_control_noise_without_global_rng_dependence(self):
        current=[1]
        left=CFMProposalActor(ConstantField(),self.norm(),lambda:current[0])
        right=CFMProposalActor(ConstantField(),self.norm(),lambda:current[0])
        for control in (1,2,3):
            current[0]=control
            a=left(torch.zeros((1,7)))
            torch.randn(101)
            b=right(torch.zeros((1,7)))
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            self.assertEqual(left.last_record['initial_noise7'],right.last_record['initial_noise7'])
            self.assertEqual(left.last_record['noise_seed'],785000+control)
        self.assertEqual(left.calls,3)
        self.assertEqual(right.calls,3)

    def test_callback_records_once_and_model_is_evaluation_only(self):
        recorded=[]
        model=ConstantField().train()
        actor=CFMProposalActor(model,self.norm(),lambda:1,on_proposal=recorded.append)
        actor(torch.zeros((1,7)))
        self.assertFalse(model.training)
        self.assertEqual(actor.calls,1)
        self.assertEqual(len(recorded),1)
        self.assertEqual(recorded[0]['control'],1)
        self.assertEqual(recorded[0]['initial_noise7'],initial_noise_for_control(1)[0].tolist())

    def test_rejects_hidden_feature_dimensions_and_nonfinite_condition(self):
        for obs in (torch.zeros((1,90)),torch.zeros((1,14)),torch.zeros((2,7)),
                    torch.full((1,7),float('nan'))):
            actor=CFMProposalActor(ConstantField(),self.norm(),lambda:1)
            with self.subTest(shape=tuple(obs.shape)):
                with self.assertRaises(ValueError):actor(obs)

    def test_rejects_control_zero_and_out_of_order_model_evaluation(self):
        for control in (0,2):
            actor=CFMProposalActor(ConstantField(),self.norm(),lambda:control)
            with self.subTest(control=control):
                with self.assertRaises(ValueError):actor(torch.zeros((1,7)))

    def test_rejects_duplicate_forward_with_same_control(self):
        actor=CFMProposalActor(ConstantField(),self.norm(),lambda:1)
        actor(torch.zeros((1,7)))
        with self.assertRaises(ValueError):actor(torch.zeros((1,7)))

    def test_hundred_control_unfiltered_bridge_uses_native_clipping_and_pre_states(self):
        from run_cfm_case import execute_controls
        from runtime_filter import RuntimeObservation
        class FakeSession:
            def __init__(self,out):
                self.out=Path(out);self.control=0;self.validation_case_id='synthetic'
                self.legacy_PPO_forward_calls=0;self.torch=torch
                self.low=torch.tensor([[-1.]*6+[0.]]);self.high=torch.tensor([[1.]*6+[.8]])
                self.observation=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]])
                self.h=SimpleNamespace(flat=lambda x:x.detach().cpu().reshape(-1).tolist())
                self.executed=[]
                self.env=SimpleNamespace(step=lambda action:self.executed.append(self.h.flat(action)))
            def frame(self):
                return dict(observation=self.h.flat(self.observation),tcp_pose_p_qwxyz=self.h.flat(self.observation),
                    joint_positions=[0.]*13,native_success=True,wheel_pose_p_qwxyz=['forbidden'])
            def reset(self):return self.frame()
            def step(self,control):
                raw=self.network(self.observation)
                self.env.step(torch.maximum(torch.minimum(raw,self.high),self.low))
                self.control=control
                return self.frame()
        with tempfile.TemporaryDirectory() as folder:
            session=FakeSession(folder)
            actor=CFMProposalActor(ConstantField(),self.norm(),lambda:session.control+1)
            session.network=actor
            with contextlib.redirect_stdout(io.StringIO()):
                result=execute_controls(session,'CFM_only',[0.,0.,0.,1.,0.,0.,0.],None,
                    RuntimeObservation,None,actor)
            self.assertEqual(result['CFM_actor_forward_calls'],100)
            self.assertEqual(result['legacy_PPO_forward_calls'],0)
            self.assertEqual(len(session.executed),100)
            actions=[json.loads(x) for x in (Path(folder)/'filter_actions.jsonl').read_text().splitlines()]
            self.assertEqual([a['control'] for a in actions],list(range(1,101)))
            for k,action in enumerate(actions):
                self.assertEqual(action['executed_action'],action['proposal_action'])
                self.assertGreaterEqual(action['executed_action'][6],0.)
                self.assertLessEqual(action['executed_action'][6],float(session.high[0,6]))
                self.assertEqual(action['runtime_observation']['previous_arm'],
                    [0.]*6 if k==0 else session.executed[k-1][:6])


if __name__=='__main__':unittest.main()

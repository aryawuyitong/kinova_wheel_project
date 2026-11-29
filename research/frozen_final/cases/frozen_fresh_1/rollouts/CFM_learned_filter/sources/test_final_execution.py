"""Synthetic six-method execution checks; no saved model, CAD or physics."""
from __future__ import annotations
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from torch import nn
from final_execution import METHODS,VERSION,execute_controls,method_roles,unfiltered_decision
from runtime_filter import RuntimeObservation
from fixed_mean_calibration import TRAINING_MEAN7
from estimated_pose_controller import EstimatedPoseController

class ToyPPO(nn.Module):
    def __init__(self):super().__init__();self.calls=0
    def forward(self,obs):
        self.calls+=1
        return torch.tensor([[.2,-.1,.15,0.,0.,0.,.8]],dtype=torch.float32)

class ToyCFM(ToyPPO):
    def __init__(self,provider):super().__init__();self.provider=provider;self.on_proposal=None
    def forward(self,obs):
        self.calls+=1;k=self.provider();action=torch.tensor([[.3,-.1,.1,0.,0.,0.,.8]],dtype=torch.float32)
        if self.on_proposal:
            self.on_proposal(dict(control=k,native_observation7=obs.reshape(-1).tolist(),
                pre_clip_action7=action.reshape(-1).tolist(),clipped_proposal7=action.reshape(-1).tolist(),
                noise_seed=785000+k,initial_noise7=[0.]*7,model_inference_ms=.1))
        return action

class ToyComponent(nn.Module):
    def __init__(self):super().__init__();self.calls=0
    def forward(self,x):
        self.calls+=1
        return torch.tensor([[.05,0.,0.,0.,0.,0.]])

class ToyController:
    def __init__(self):self.calls=0;self.inputs=[]
    def decide_from_features(self,obs,features,*,residual_arm=None):
        self.calls+=1;self.inputs.append((obs,features.copy(),residual_arm))
        arm=[.05]*6 if residual_arm is None else np.clip(np.asarray(obs.ppo_arm)+residual_arm,-1.,1.).tolist()
        return dict(executed_arm=arm,decision='classical_advance' if residual_arm is None else 'learned_candidate',
            phase='advance',selected_check=dict(passed=True),candidate_checks={} if residual_arm is None else {'learned_candidate':dict(passed=True)},
            estimated_state={'state_source':'synthetic'},terminal_hold_state=dict(active=False,entry_control=None,target_tcp_world_p_qwxyz=None),
            runtime_grasp_estimate=dict(grasp_p_qwxyz=TRAINING_MEAN7,pose_model_sha256=None,pose_model_used_for_control=False),
            fallback_not_guaranteed_safe=False)


class FrozenMetadataController(EstimatedPoseController,ToyController):
    """Exercise the actual frozen diagnostic formatter around a toy decision.

    Only the decision and fixed estimate are synthetic. The metadata emitted by
    EstimatedPoseController.decide_from_features is the real inherited path used
    by FarProgressController; no CAD, physics or learned model is constructed.
    """
    def __init__(self):
        ToyController.__init__(self)
        self.geometry_screen=SimpleNamespace(_cache={},_grasp=np.asarray(TRAINING_MEAN7))
        self.pose_estimator=SimpleNamespace(estimate=lambda features:dict(
            grasp_p_qwxyz=list(TRAINING_MEAN7),pose_model_sha256=None,
            pose_model_used_for_control=False,estimator_kind='training_mean',
            ground_truth_used_for_estimation=False,pose_features84=features[:84].tolist()))

    def decide_from_features(self,obs,features,*,residual_arm=None):
        self.current_features=features
        return super().decide_from_features(obs,features,residual_arm=residual_arm)

    def decide(self,obs,*,residual_arm=None):
        return ToyController.decide_from_features(self,obs,self.current_features,residual_arm=residual_arm)

class Helpers:
    @staticmethod
    def flat(tensor):return tensor.detach().cpu().reshape(-1).tolist()

class ToySession:
    def __init__(self,out,policy):
        self.out=out;self.control=0;self.did_reset=True;self.torch=torch;self.h=Helpers()
        self.metadata=dict(proposal_checkpoint_sha256='synthetic',training_mean_calibration_sha256='synthetic')
        self.low=torch.tensor([-1.]*6+[0.]);self.high=torch.tensor([1.]*6+[.8])
        self.validation_case_id='synthetic';self.observation=torch.tensor([[0.,0.,.1,1.,0.,0.,0.]])
        self.observed=[];self.env=SimpleNamespace(step=lambda action:self.observed.append(action.detach().clone()))
        self.network=ToyPPO() if policy=='PPO' else ToyCFM(lambda:self.control+1)
    def frame(self):
        # Evaluation-only object/success/force fields are deliberately absent.
        return dict(step=self.control,observation=self.h.flat(self.observation),
            tcp_pose_p_qwxyz=self.h.flat(self.observation),joint_positions=[0.]*13)
    def step(self,k):
        if k!=self.control+1:raise ValueError('nonsequential synthetic step')
        raw=self.network(self.observation);proposal=torch.clamp(raw,self.low,self.high)
        self.env.step(proposal);self.control=k
        self.observation=torch.tensor([[k*.001,0.,.1,1.,0.,0.,0.]])
        return self.frame()

class FinalExecutionTests(unittest.TestCase):
    def test_real_frozen_controller_metadata_merges_for_all_filtered_methods(self):
        for method in METHODS:
            policy,mode=method_roles(method)
            if mode=='none':continue
            with self.subTest(method=method),tempfile.TemporaryDirectory() as tmp:
                session=ToySession(Path(tmp),policy)
                controller=FrozenMetadataController()
                component=ToyComponent() if mode=='learned' else None
                cfm=session.network if policy=='CFM' else None
                with redirect_stdout(io.StringIO()):
                    execute_controls(session,method,[0.,0.,0.,1.,0.,0.,0.],controller,
                        RuntimeObservation,component,cfm,reset_frame=session.frame())
                actions=[json.loads(line) for line in (session.out/'filter_actions.jsonl').read_text().splitlines()]
                self.assertEqual(len(actions),110)
                self.assertEqual(len(session.observed),110)
                for row in actions:
                    self.assertEqual(row['controller_runtime_method_version'],'estimated_pose_nominal_diagnostic')
                    self.assertEqual(row['runtime_method_version'],VERSION)
                    self.assertEqual(row['final_method_version'],VERSION)
                    self.assertFalse(row['bounded_range_guarantee'])
                    self.assertFalse(row['true_state_used_for_decision'])

    def test_six_methods_run110_with_correct_component_roles_and_native_gripper(self):
        for method in METHODS:
            with self.subTest(method=method),tempfile.TemporaryDirectory() as tmp:
                policy,mode=method_roles(method);s=ToySession(Path(tmp),policy)
                controller=None if mode=='none' else ToyController()
                component=ToyComponent() if mode=='learned' else None;cfm=s.network if policy=='CFM' else None
                with redirect_stdout(io.StringIO()):
                    report=execute_controls(s,method,[0.,0.,0.,1.,0.,0.,0.],controller,RuntimeObservation,
                        component,cfm,reset_frame=s.frame())
                actions=[json.loads(line) for line in (s.out/'filter_actions.jsonl').read_text().splitlines()]
                draws=(s.out/'cfm_actor_inputs.jsonl').read_text().splitlines()
                self.assertEqual(s.control,110);self.assertEqual(s.network.calls,110)
                self.assertEqual(len(actions),110);self.assertEqual(len(draws),110 if policy=='CFM' else 0)
                self.assertEqual(report['learned_model_evaluations'],110 if mode=='learned' else 0)
                for i,row in enumerate(actions):
                    self.assertEqual(row['primary_method'],method)
                    self.assertEqual(row['executed_action'][6],row['ppo_proposal'][6])
                    self.assertEqual(row['runtime_observation']['previous_arm'],[0.]*6 if i==0 else actions[i-1]['executed_action'][:6])
                    self.assertEqual(len(row['runtime_features_90']),90)
                    if mode=='none':self.assertEqual(row['executed_action'],row['ppo_proposal'])
                    else:self.assertEqual(type(controller.inputs[i][0]),RuntimeObservation)
                if component is not None:self.assertEqual(component.calls,110)
    def test_own_causal_history_contains_executed_classical_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=ToySession(Path(tmp),'PPO');controller=ToyController()
            with redirect_stdout(io.StringIO()):execute_controls(s,'PPO_classical_filter',[0,0,0,1,0,0,0],controller,
                RuntimeObservation,reset_frame=s.frame())
            _,features,_=controller.inputs[1]
            self.assertTrue(np.allclose(features[20:26],[.05]*6,atol=1e-7))
            self.assertFalse(np.allclose(features[20:26],[.2,-.1,.15,0,0,0]))
    def test_rejects_role_mismatch_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=ToySession(Path(tmp),'PPO')
            with self.assertRaisesRegex(ValueError,'Controller/component'):
                execute_controls(s,'PPO_only',[0,0,0,1,0,0,0],ToyController(),RuntimeObservation,reset_frame=s.frame())
            self.assertEqual(s.network.calls,0)
    def test_unfiltered_decision_never_fabricates_a_passing_check(self):
        d=unfiltered_decision([.1]*6+[.8])
        self.assertIsNone(d['selected_check']);self.assertIsNone(d['estimated_state'])
        self.assertEqual(d['candidate_checks'],{});self.assertIsNone(d['runtime_grasp_estimate'])
    def test_session_factory_adds_callback_without_changing_horizon_source(self):
        tree=ast.parse(Path(__file__).with_name('run_final_case.py').read_text())
        factory=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='final_session_factory')
        calls=[n for n in ast.walk(factory) if isinstance(n,ast.Call)]
        self.assertTrue(any(isinstance(n.func,ast.Name) and n.func.id=='session_factory' and len(n.args)==4 for n in calls))
        self.assertTrue(any(isinstance(n.func,ast.Name) and n.func.id=='retime_time_limits' for n in calls))

if __name__=='__main__':unittest.main()

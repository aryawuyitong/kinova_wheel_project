"""Synthetic tests only; no saved checkpoint or physics is accessed."""
import ast
import io
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from horizon_session import HORIZON,HORIZON_VERSION,HorizonSessionMixin,retime_time_limits
from horizon_cfm_actor import HorizonCFMProposalActor
from cfm_actor_adapter import CFMProposalActor

class ToyWrapper:
    def __init__(self,env,limit=None):
        self.env=env
        if limit is not None:self._max_episode_steps=limit

class ZeroVectorField(nn.Module):
    def forward(self,condition,time,state):return torch.zeros_like(state)

class FrameBase:
    def _frame(self,*_args,**_kwargs):return dict(step=self.control,done=self.control==100)

class FakeSession(HorizonSessionMixin,FrameBase):
    def __init__(self):
        self.closed=False;self.did_reset=True;self.control=0;self.observation=torch.zeros(1,7)
        self.np=np;self.torch=torch;self.low=torch.tensor([-1.]*6+[0.]);self.high=torch.tensor([1.]*6+[.8])
        self.network=lambda observation:torch.zeros_like(observation)
        self.recorder=SimpleNamespace(batches=0,buffer=torch.zeros((128,1,27)))
        self.base=SimpleNamespace(device='cpu');self.summary=dict(errors=[],completed_episodes=0)
        self.episode=dict(native_success_once=False,native_terminated_once=False)
        self.trace=io.StringIO();self.rollout=io.StringIO();self.out=Path('/unused')
        self.h=SimpleNamespace(flat=lambda x:x.detach().reshape(-1).tolist(),
            scalar=lambda x:x.item() if isinstance(x,torch.Tensor) else x,
            robot_state=lambda base:dict(qpos=[0.]*13),save=lambda *_args:None)
        self.observer=SimpleNamespace(plain=lambda x:x,INFO_KEYS=('success',))
        self.env=SimpleNamespace(step=self._fake_step)
    def _fake_step(self,action):
        self.recorder.batches+=10
        return torch.zeros(1,7),0.,False,self.control+1==HORIZON,dict(success=False)

class Tests(unittest.TestCase):
    def test_time_limit_retiming_is_instance_only_and_declared(self):
        limit=ToyWrapper(SimpleNamespace(),100);outer=ToyWrapper(limit)
        report=retime_time_limits(outer,ToyWrapper)
        self.assertEqual(limit._max_episode_steps,110);self.assertNotIn('_max_episode_steps',vars(outer))
        self.assertEqual(report['original_control_horizon'],100)
        self.assertFalse(report['global_environment_registration_changed'])
        self.assertFalse(report['physics_settings_changed'])
        self.assertEqual(HORIZON_VERSION,'action_target_110_control_horizon_v1')
    def test_missing_or_unexpected_limit_is_rejected(self):
        for env in (SimpleNamespace(),ToyWrapper(SimpleNamespace(),99),ToyWrapper(SimpleNamespace(),110)):
            with self.assertRaises(ValueError):retime_time_limits(env,ToyWrapper)
        with self.assertRaises(ValueError):retime_time_limits(ToyWrapper(SimpleNamespace(),100),ToyWrapper,120)
    def test_step_preserves_first100_and_finishes_only_at110(self):
        session=FakeSession()
        for control in range(1,111):
            frame=session.step(control)
            self.assertEqual(frame['done'],control==110)
            self.assertEqual(session.summary['completed_episodes'],int(control==110))
        trace=[json.loads(line) for line in session.trace.getvalue().splitlines()]
        self.assertEqual(len(trace),110);self.assertFalse(trace[99]['native_truncated'])
        self.assertTrue(trace[109]['native_truncated']);self.assertEqual(session.recorder.batches,1100)
        self.assertEqual(session.episode['stop_reason'],'explicit_110_control_time_limit')
        with self.assertRaises(RuntimeError):session.step(111)
    def test_skipped_duplicate_and_noninteger_step_are_rejected(self):
        session=FakeSession()
        for value in (0,2,True,1.0):
            with self.assertRaises(RuntimeError):session.step(value)
        session.step(1)
        with self.assertRaises(RuntimeError):session.step(1)
    def test_cfm_first100_matches_original_and_future_noise_is_sequential(self):
        norm={k:[0. if k.endswith('mean') else 1.]*7 for k in ('obs_mean','obs_scale','action_mean','action_scale')}
        old=CFMProposalActor(ZeroVectorField(),norm,lambda:old.calls+1)
        new=HorizonCFMProposalActor(ZeroVectorField(),norm,lambda:new.calls+1)
        obs=torch.tensor([[.1,.2,.3,1.,0.,0.,0.]])
        for control in range(1,101):
            self.assertTrue(torch.equal(old(obs),new(obs)))
            for key in ('control','native_observation7','noise_seed','initial_noise7','pre_clip_action7','clipped_proposal7'):
                self.assertEqual(old.last_record[key],new.last_record[key])
        with self.assertRaises(ValueError):old(obs)
        for control in range(101,111):
            new(obs);self.assertEqual(new.last_record['noise_seed'],785000+control)
        with self.assertRaises(ValueError):new(obs)
    def test_close_validates110_controls_and1100_physics_samples(self):
        session=FakeSession();session.control=110;session.recorder.batches=1100
        session.summary['completed_episodes']=1;session.env.close=lambda:None
        calls=[]
        def verify(role,count):
            calls.append((role,count));return dict(errors=[],physics_samples=count*10)
        session.manager=SimpleNamespace(finish=lambda *args:None,_verify_role=verify)
        result=session.close('complete')
        self.assertEqual(result['status'],'complete')
        self.assertEqual(calls,[('evaluation',110)])
        self.assertEqual(result['verification']['expected_eval_controls'],110)
        self.assertEqual(result['verification']['expected_total_env_physics_samples'],1100)
        self.assertTrue(result['verification']['passed'])
    def test_close_does_not_relabel100_control_failure_as110_completion(self):
        session=FakeSession();session.control=100;session.recorder.batches=1000
        session.summary['completed_episodes']=0;session.env.close=lambda:None
        session.manager=SimpleNamespace(finish=lambda *args:None,
            _verify_role=lambda *args:(_ for _ in ()).throw(AssertionError('Unexpected verification')))
        result=session.close('complete')
        self.assertFalse(result['verification']['passed'])
        self.assertNotEqual(result['status'],'complete')
    def test_execution_bridge_changes_are_only_loop_counts_and_method_aliases(self):
        folder=Path(__file__).parent;new_tree=ast.parse((folder/'horizon_execution.py').read_text())
        for filename,function,alias in (
            ('run_terminal_hold_case.py','execute_ppo_controls','PPO_METHODS'),
            ('run_cfm_case.py','execute_cfm_controls','CFM_METHODS')):
            original=(folder/filename).read_text()
            node=next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='execute_controls')
            expected=ast.get_source_segment(original,node).replace('def execute_controls(',f'def {function}(')
            expected=expected.replace('range(1,101)','range(1,HORIZON+1)').replace('==100','==HORIZON').replace('== 100','== HORIZON')
            expected=expected.replace('grasp_estimator_evaluations=100','grasp_estimator_evaluations=HORIZON').replace('Run 100 controls','Run the prespecified110 controls')
            expected=expected.replace('method in METHODS',f'method in {alias}').replace('METHODS[method]',f'{alias}[method]')
            actual=next(n for n in new_tree.body if isinstance(n,ast.FunctionDef) and n.name==function)
            self.assertEqual(ast.dump(actual),ast.dump(ast.parse(expected).body[0]))

if __name__=='__main__':unittest.main()

"""Synthetic bridge checks without loading project assets, models or simulation."""
import contextlib
from collections import OrderedDict
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from run_training_mean_case import execute_controls
from fixed_mean_calibration import TRAINING_MEAN7,TRAINING_MEAN_POSE_SHA256,build_training_mean_estimator,family_weighted_mean
from run_training_mean_job import grip_and_success_diagnostics
from estimated_pose_controller import EstimatedPoseController,nominal_calibration
from runtime_filter import RuntimeObservation


class SyntheticScreen:
    def __init__(self):
        self._grasp=np.array([0.,0.,0.,1.,0.,0.,0.])
        self._scenario_grasps=np.repeat(self._grasp[None],63,axis=0)
        self._bounds_mm=np.zeros((3,2));self._radius_deg=0.
        self._cache=OrderedDict(stale='reset-calibration entry')
        self.parameters=dict(sweep_fractions=[0.,.25,.5,.75,1.],overlap_tolerance_mm3=.001)
        self.checked=[]
    def screen(self,obs,action):
        self.checked.append(self._grasp.copy())
        return dict(passed=True,status='clear',unknown_geometry_states=0)
    def estimated_state(self,obs):
        return dict(wheel_world_p_qwxyz=list(obs.tcp_world_p_qwxyz),
            wheel_seat_p_qwxyz=list(obs.tcp_world_p_qwxyz),estimated_worst_lateral_mm=0.,
            estimated_orientation_error_deg=0.,estimated_wheel_z_mm=100.)
    def predict_wheel(self,obs,action,fractions):
        result=np.repeat(np.asarray(obs.tcp_world_p_qwxyz)[None],len(fractions),axis=0)
        result[:,:3]+=np.asarray(fractions)[:,None]*.025*np.asarray(action[:3])
        return result


class Tensor:
    def __init__(self,values):self.values=np.asarray(values,dtype=np.float32);self.dtype=self.values.dtype;self.device='cpu'
    def clone(self):return Tensor(self.values.copy())
    def __setitem__(self,key,value):self.values[key]=value
    def unsqueeze(self,axis):return Tensor(np.expand_dims(self.values,axis))
    def reshape(self,*shape):return Tensor(self.values.reshape(*shape))
    def tolist(self):return self.values.tolist()


class Torch:
    @staticmethod
    def as_tensor(value,**_kwargs):return np.asarray(value,dtype=np.float32)
    @staticmethod
    def from_numpy(value):return Tensor(value)
    @staticmethod
    def inference_mode():return contextlib.nullcontext()


class Network:
    def register_forward_pre_hook(self,hook):
        self.hook=hook
        class Handle:
            def remove(inner):self.hook=None
        return Handle()


class Session:
    def __init__(self,out):
        self.out=Path(out);self.control=0;self.validation_case_id='synthetic';self.torch=Torch()
        self.network=Network()
        self.h=type('Flat',(),{'flat':staticmethod(lambda t:(t.values if isinstance(t,Tensor) else np.asarray(t)).reshape(-1).astype(float).tolist())})()
        self.applied=[];self.metadata={'training_mean_calibration_sha256':'synthetic_calibration_sha'}
        self.env=type('Environment',(),{})()
        self.env.step=lambda action:self.applied.append(action.values.copy())
    def frame(self):
        pose=np.asarray([0.,0.,.1,1.,0.,0.,0.],dtype=np.float32).astype(float).tolist()
        return dict(tcp_pose_p_qwxyz=pose,observation=pose,joint_positions=[0.]*13,
            native_success=True,wheel_pose_p_qwxyz=object(),hub_force=object())
    def reset(self):return self.frame()
    def step(self,k):
        self.network.hook(None,(Tensor([self.frame()['observation']]),))
        self.env.step(Tensor([[.1,.2,.3,.4,.5,.6,-1.]]))
        self.control=k
        return self.frame()


class Controller:
    def __init__(self,arm=.01):
        self.seen=[];self.arm=arm
        self.pose_estimator=build_training_mean_estimator(dict(mean_grasp_tcp_p_qwxyz=TRAINING_MEAN7))
    def decide_from_features(self,obs,features,residual_arm=None):
        self.seen.append((obs,features.copy()))
        return dict(executed_arm=[self.arm]*6,decision='synthetic_checked',phase='align',
            selected_check=dict(passed=True,status='clear'),candidate_checks={},estimated_state=None,
            runtime_grasp_estimate=self.pose_estimator.estimate(features))


class RunnerTests(unittest.TestCase):
    def test_actual_controller_updates_mean_target_and_nominal_screen_before_check(self):
        original=dict(calibration=dict(position_TCP_W_m=[0.,0.,0.],quaternion_TCP_W_wxyz=[1.,0.,0.,0.],
            validation_used_for_fitting=False),empirical_envelope=dict(
            translation_error_tcp_axis_bounds_mm={axis:dict(min=-2.,max=2.) for axis in 'xyz'},
            orientation_geodesic_radius_deg=10.,validation_used_for_fitting=False))
        screen=SyntheticScreen()
        controller=EstimatedPoseController([0.,0.,0.,1.,0.,0.,0.],nominal_calibration(original),screen,
            pose_estimator=build_training_mean_estimator(dict(mean_grasp_tcp_p_qwxyz=TRAINING_MEAN7)))
        obs=RuntimeObservation((0.,0.,.1,1.,0.,0.,0.),tuple([0.]*13),tuple([0.]*6),tuple([0.]*6))
        result=controller.decide_from_features(obs,np.zeros(90))
        self.assertTrue(screen.checked)
        for pose in screen.checked:
            np.testing.assert_allclose(pose,TRAINING_MEAN7,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(controller.grasp,screen._grasp)
        np.testing.assert_array_equal(screen._scenario_grasps,screen._grasp[None])
        self.assertEqual(screen.parameters['scenario_count'],1)
        self.assertEqual(screen.parameters['sampled_states_planned'],5)
        self.assertEqual(screen.parameters['nominal_pose_source'],'training_mean')
        self.assertEqual(result['runtime_grasp_estimate']['grasp_p_qwxyz'],TRAINING_MEAN7)
        self.assertNotIn('stale',screen._cache)

    def test_exact_training_mean_does_not_reuse_reset_or_depend_on_features(self):
        estimator=build_training_mean_estimator(dict(mean_grasp_tcp_p_qwxyz=TRAINING_MEAN7))
        zero=estimator.estimate(np.zeros(90));changed=estimator.estimate(np.arange(90)*1e4)
        self.assertEqual(zero['grasp_p_qwxyz'],TRAINING_MEAN7)
        self.assertEqual(changed['grasp_p_qwxyz'],TRAINING_MEAN7)
        self.assertEqual(zero['estimator_kind'],'training_mean')
        self.assertNotEqual(TRAINING_MEAN7,[0.,0.,0.,1.,0.,0.,0.])
        self.assertFalse(zero['learned_pose_used'])
        self.assertIsNone(zero['pose_model_sha256'])

    def test_native_input_and_actual_executed_history(self):
        with tempfile.TemporaryDirectory() as folder:
            session=Session(folder);controller=Controller()
            with contextlib.redirect_stdout(None):
                result=execute_controls(session,'Classical_training_mean_nominal',[0.,0.,0.,1.,0.,0.,0.],
                    controller,__import__('runtime_filter').RuntimeObservation)
            self.assertEqual(result['grasp_estimator_evaluations'],100)
            rows=[json.loads(line) for line in (Path(folder)/'filter_actions.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),100)
            np.testing.assert_array_equal(np.asarray(rows[1]['runtime_features_90'][20:26],np.float32),
                np.asarray(rows[0]['executed_action'][:6],np.float32))
            self.assertNotEqual(rows[1]['runtime_features_90'][20:26],rows[0]['ppo_proposal'][:6])
            self.assertEqual(rows[0]['native_actor_input'],session.frame()['observation'])
            self.assertEqual(rows[-1]['control'],100)
            self.assertTrue(all(row['runtime_grasp_estimate']['grasp_p_qwxyz']==TRAINING_MEAN7
                and row['runtime_grasp_estimate']['training_mean_pose_sha256']==TRAINING_MEAN_POSE_SHA256
                and row['runtime_grasp_estimate']['training_mean_calibration_sha256']=='synthetic_calibration_sha'
                and row['executed_action'][6]==row['ppo_proposal'][6] for row in rows))

    def test_each_bridge_retains_its_own_actually_executed_history(self):
        histories=[]
        for arm,method in ((.01,'Classical_training_mean_nominal'),(.02,'Learned_training_mean_nominal')):
            with tempfile.TemporaryDirectory() as folder:
                session=Session(folder)
                with contextlib.redirect_stdout(None):
                    result=execute_controls(session,method,[0.,0.,0.,1.,0.,0.,0.],
                        Controller(arm),__import__('runtime_filter').RuntimeObservation,
                        component=(lambda _:Tensor([[.02]*6])) if method.startswith('Learned') else None)
                rows=[json.loads(line) for line in (Path(folder)/'filter_actions.jsonl').read_text().splitlines()]
                self.assertEqual(len(session.applied),100)
                self.assertEqual(result['learned_model_evaluations'],100 if method.startswith('Learned') else 0)
                for before,after in zip(rows,rows[1:]):
                    np.testing.assert_array_equal(np.asarray(after['runtime_features_90'][20:26],np.float32),
                        np.asarray(before['executed_action'][:6],np.float32))
                histories.append(rows[1]['runtime_features_90'][20:26])
        self.assertNotEqual(histories[0],histories[1])

    def test_success_truth_never_stops_or_enters_controller(self):
        with tempfile.TemporaryDirectory() as folder:
            session=Session(folder);controller=Controller()
            with contextlib.redirect_stdout(None):
                execute_controls(session,'Classical_training_mean_nominal',[0.,0.,0.,1.,0.,0.,0.],
                    controller,__import__('runtime_filter').RuntimeObservation)
            self.assertEqual(len(session.applied),100)
            self.assertEqual(len(controller.seen),100)
            self.assertTrue(all(not hasattr(obs,'native_success') and not hasattr(obs,'wheel_pose_p_qwxyz')
                for obs,_ in controller.seen))

    def test_family_mean_assigns_equal_weight_despite_unequal_row_counts(self):
        truth=np.array([[0.,0.,0.,1.,0.,0.,0.],[0.,0.,0.,-1.,0.,0.,0.],[2.,0.,0.,1.,0.,0.,0.]])
        result=family_weighted_mean(truth,['train_a','train_a','train_b'])
        np.testing.assert_array_equal(result,[1.,0.,0.,1.,0.,0.,0.])

    def test_grip_diagnostics_ignore_reset_false_and_report_terminal_streak(self):
        frames=[dict(step=k,is_grasped=k>0,native_success=k>=97) for k in range(101)]
        frames[50]['is_grasped']=False
        actual=grip_and_success_diagnostics(frames)
        self.assertTrue(actual['final_is_grasped'])
        self.assertEqual(actual['grasp_loss_controls'],[50])
        self.assertEqual(actual['terminal_native_success_streak_controls'],4)


if __name__=='__main__':unittest.main()




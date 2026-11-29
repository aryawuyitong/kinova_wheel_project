"""Runtime-only classical correction and the shared candidate-action gate.

This module has no simulator interface and cannot read evaluation truth. A
sampled estimated-state screen is an empirical check, not a safety certificate.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def vector(value, size, label):
    array=np.asarray(value,dtype=float)
    if array.shape!=(size,) or not np.isfinite(array).all():
        raise ValueError(f'{label} must contain {size} finite values')
    return array


def rotation(pose):
    q=vector(pose,7,'pose')[3:]
    if abs(np.linalg.norm(q)-1)>1e-3:
        raise ValueError('Pose quaternion must be unit length in wxyz order')
    return Rotation.from_quat(q,scalar_first=True)


def compose(a,b):
    a,b=vector(a,7,'left pose'),vector(b,7,'right pose')
    ra,rb=rotation(a),rotation(b)
    return np.r_[a[:3]+ra.apply(b[:3]),(ra*rb).as_quat(scalar_first=True)]


def inverse(pose):
    pose=vector(pose,7,'pose');r=rotation(pose).inv()
    return np.r_[r.apply(-pose[:3]),r.as_quat(scalar_first=True)]


def bounded(v,cap):
    v=np.asarray(v,float)
    return v*min(1.,cap/max(float(np.linalg.norm(v)),1e-12))


def estimate_from_pose(wheel,fixture):
    rel=compose(inverse(fixture),wheel)
    r=rotation(rel)
    phi=np.radians(90+72*np.arange(5))
    holes=np.c_[.03*np.cos(phi),.03*np.sin(phi),np.full(5,.015)]
    actual=r.apply(holes)+rel[:3]
    distances=np.linalg.norm(actual[:,None,:]-holes[None,:,:],axis=-1)
    matched=holes[distances.argmin(axis=1)]
    displacement=actual-matched
    return dict(wheel_world_p_qwxyz=np.asarray(wheel,float).tolist(),wheel_seat_p_qwxyz=rel.tolist(),
        estimated_worst_lateral_mm=float(1000*np.linalg.norm(displacement[:,:2],axis=1).max()),
        estimated_orientation_error_deg=float(np.degrees(r.magnitude())),
        estimated_wheel_z_mm=float(rel[2]*1000))


@dataclass(frozen=True,slots=True)
class RuntimeObservation:
    tcp_world_p_qwxyz: tuple
    joint_positions: tuple
    previous_arm: tuple
    ppo_arm: tuple

    def __post_init__(self):
        for name,size in [('tcp_world_p_qwxyz',7),('joint_positions',13),('previous_arm',6),('ppo_arm',6)]:
            values=vector(getattr(self,name),size,name)
            if name in ('previous_arm','ppo_arm') and np.max(np.abs(values))>1.000002:
                raise ValueError('Normalized arm commands exceed the declared action space')
            object.__setattr__(self,name,tuple(float(x) for x in values))
        rotation(self.tcp_world_p_qwxyz)


DEFAULT_CONFIG=dict(approach_z_mm=80.,realignment_standoff_mm=65.,alignment_gate_mm=2.,
    orientation_gate_deg=2.,alignment_streak_required=3,release_lateral_gate_mm=2.15,
    near_translation_norm_cap=.16,far_alignment_norm_cap=.4,lateral_priority_cap=.08,
    rotation_norm_cap=.5,translation_gain_m=.025,rotation_gain_rad=-.05,
    translation_feedback_gain=.7,orientation_feedback_gain=.5,
    estimated_goal_z_mm=0.,estimated_goal_tolerance_mm=.5,
    minimum_release_inward_mm=.1)


class Controller:
    def __init__(self,fixture_world_p_qwxyz,calibration_json,geometry_screen,*,config=None):
        self.fixture=vector(fixture_world_p_qwxyz,7,'fixture')
        self.grasp=np.r_[calibration_json['calibration']['position_TCP_W_m'],
                         calibration_json['calibration']['quaternion_TCP_W_wxyz']]
        rotation(self.fixture);rotation(self.grasp)
        self.geometry_screen=geometry_screen
        self.config=dict(DEFAULT_CONFIG)
        if config:
            unknown=set(config)-set(self.config)
            if unknown:raise ValueError('Unknown runtime parameters: '+repr(sorted(unknown)))
            self.config.update(config)
        if any(not math.isfinite(float(v)) for v in self.config.values()):raise ValueError('Invalid filter parameters')
        self.phase='ppo';self.aligned_streak=0

    def _aligned(self,state,*,release=False):
        gate=self.config['release_lateral_gate_mm' if release else 'alignment_gate_mm']
        return bool(state['estimated_worst_lateral_mm']<=gate and state['estimated_orientation_error_deg']<=self.config['orientation_gate_deg'])

    def _classical_action(self,obs,state,phase):
        cfg=self.config;tcp=np.asarray(obs.tcp_world_p_qwxyz)
        rel=state['wheel_seat_p_qwxyz'];z=rel[2]
        if phase=='retreat':
            command=np.zeros(6)
            command[2]=np.clip(cfg['translation_feedback_gain']*(cfg['realignment_standoff_mm']/1000-z)/cfg['translation_gain_m'],0,cfg['near_translation_norm_cap'])
            return command
        target_z=z if phase=='align' else cfg['estimated_goal_z_mm']/1000
        target_wheel=compose(self.fixture,[0,0,target_z,1,0,0,0])
        target_tcp=compose(target_wheel,inverse(self.grasp))
        translation=cfg['translation_feedback_gain']*rotation(self.fixture).inv().apply(target_tcp[:3]-tcp[:3])/cfg['translation_gain_m']
        total_cap=cfg['far_alignment_norm_cap'] if phase=='align' and z*1000>cfg['approach_z_mm'] else cfg['near_translation_norm_cap']
        if phase=='advance':
            lateral=bounded(translation[:2],cfg['lateral_priority_cap'])
            axial_cap=math.sqrt(max(0.,total_cap**2-float(lateral@lateral)))
            translation=np.r_[lateral,np.clip(translation[2],-axial_cap,axial_cap)]
        else:translation=bounded(translation,total_cap)
        root_pose=getattr(self.geometry_screen,'robot_root_world_p_qwxyz',(0,0,0,1,0,0,0))
        root=rotation(root_pose)
        delta_root=root.inv()*rotation(target_tcp)*rotation(tcp).inv()*root
        euler=delta_root.as_euler('XYZ')
        rot_cmd=rotation(self.fixture).inv().apply(root.apply(cfg['orientation_feedback_gain']*euler))/cfg['rotation_gain_rad']
        rot_cmd=bounded(rot_cmd,cfg['rotation_norm_cap'])
        return np.clip(np.r_[translation,rot_cmd],-1.,1.)

    def _check(self,obs,action,*,alignment_release=False):
        try:
            check=dict(self.geometry_screen.screen(obs,np.asarray(action,float)))
            if type(check.get('passed')) is not bool:raise ValueError('Geometry screen omitted a Boolean passed flag')
            check['alignment_release_required']=bool(alignment_release)
            if alignment_release:
                endpoint=self.geometry_screen.predict_wheel(obs,np.asarray(action,float),np.asarray([1.]))[0]
                predicted=estimate_from_pose(endpoint,self.fixture)
                current=self.geometry_screen.estimated_state(obs)
                inward=current['estimated_wheel_z_mm']-predicted['estimated_wheel_z_mm']
                check.update(predicted_endpoint_state=predicted,predicted_inward_mm=float(inward))
                if not self._aligned(predicted,release=True) or inward<self.config['minimum_release_inward_mm']:
                    check.update(passed=False,reason='predicted_alignment_or_progress_rejection')
            return check
        except Exception as error:
            return dict(passed=False,status='unknown',reason=f'candidate_check_error:{type(error).__name__}:{error}')

    def decide(self,obs,*,residual_arm=None):
        if type(obs) is not RuntimeObservation:
            return dict(executed_arm=[0.]*6,decision='fallback_invalid_input',phase='invalid',
                selected_check=dict(passed=False,status='unknown',reason='invalid_runtime_observation'),
                candidate_checks={},estimated_state=None,fallback_not_guaranteed_safe=True)
        try:
            state=self.geometry_screen.estimated_state(obs)
            z=float(state['estimated_wheel_z_mm'])
            if not all(math.isfinite(float(state[k])) for k in ('estimated_wheel_z_mm','estimated_worst_lateral_mm','estimated_orientation_error_deg')):
                raise ValueError('Nonfinite estimated state')
        except Exception as error:
            return dict(executed_arm=[0.]*6,decision='fallback_invalid_estimate',phase='invalid',
                selected_check=dict(passed=False,status='unknown',reason=f'estimate_error:{type(error).__name__}:{error}'),
                candidate_checks={},estimated_state=None,fallback_not_guaranteed_safe=True)
        aligned=self._aligned(state)
        self.aligned_streak=self.aligned_streak+1 if aligned else 0
        ppo=np.asarray(obs.ppo_arm,float)
        crossing=bool(z+self.config['translation_gain_m']*1000*ppo[2]<=self.config['approach_z_mm'])
        near=bool(z<=self.config['approach_z_mm'] or crossing)
        if self.phase=='ppo' and near and not aligned:self.phase='align'
        if self.phase!='ppo':
            if not aligned:self.phase='retreat' if z<self.config['realignment_standoff_mm'] else 'align'
            elif self.aligned_streak>=self.config['alignment_streak_required']:self.phase='advance'
            else:self.phase='align'
        if aligned and abs(z-self.config['estimated_goal_z_mm'])<=self.config['estimated_goal_tolerance_mm']:
            self.phase='hold_estimated_target'
        candidates=[]
        if self.phase=='hold_estimated_target':
            candidates.append(('hold_estimated_target',np.zeros(6),False))
        else:
            if residual_arm is not None:
                residual=vector(residual_arm,6,'learned residual')
                candidates.append(('learned_candidate',np.clip(ppo+residual,-1,1),near))
            if self.phase=='ppo' or (aligned and self.aligned_streak>=self.config['alignment_streak_required']):
                candidates.extend([('ppo_full',ppo,near),('ppo_half',.5*ppo,near)])
            phase=self.phase if self.phase in ('align','advance','retreat') else ('advance' if aligned else 'align')
            candidates.append(('classical_'+phase,self._classical_action(obs,state,phase),False))
        checks={}
        for name,action,needs_alignment in candidates:
            action=vector(action,6,'candidate action')
            check=self._check(obs,action,alignment_release=needs_alignment);checks[name]=check
            if check['passed']:
                return dict(executed_arm=action.tolist(),decision=name,phase=self.phase,selected_check=check,
                    candidate_checks=checks,estimated_state=state,fallback_not_guaranteed_safe=False,
                    guarantee='None; finite empirical estimated-state checks only')
        hold=self._check(obs,np.zeros(6));checks['fallback_hold']=hold
        return dict(executed_arm=[0.]*6,decision='fallback_hold_checked' if hold['passed'] else 'fallback_hold_unresolved',
            phase=self.phase,selected_check=hold,candidate_checks=checks,estimated_state=state,
            fallback_not_guaranteed_safe=True,guarantee='None; fallback hold may still fail or be unsafe')


def build_controller(project,fixture_pose,calibration_json):
    from geometry_screen import build_screen
    return Controller(fixture_pose,calibration_json,build_screen(Path(project),fixture_pose,calibration_json))

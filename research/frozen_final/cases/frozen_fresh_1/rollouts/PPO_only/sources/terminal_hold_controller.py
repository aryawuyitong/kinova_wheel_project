"""One prespecified runtime-only terminal active-hold addition.

The fixed TRAIN mean, learned candidate ordering, classical gains and common
nominal geometry remain unchanged. This is not a force or robustness guarantee.
"""
from __future__ import annotations
import copy
import numpy as np
from estimated_pose_controller import EstimatedPoseController
from runtime_filter import RuntimeObservation,bounded,rotation

TERMINAL_SPEC={
    'version':'estimated_depth_6mm_tcp_active_hold_v1',
    'entry_estimated_worst_depth_mm':6.,
    'entry_lateral_gate_mm':2.,
    'entry_orientation_gate_deg':2.,
    'threshold_provenance':'Prespecified development reserve: existing 8 mm native depth limit minus 2 mm. Selected from development evidence, not a fitted bound or held-out outcome.',
    'target':'Latch the current observable TCP world pose at entry; retain it until control budget ends',
    'feedback':'Existing translation/orientation feedback gains, command gains, root/fixture conventions and near caps',
    'entry_reads':['runtime TCP','fixed TRAIN mean estimated state'],
    'forbidden_control_inputs':['actual wheel pose','native success','is_grasped','contact force'],
    'candidate_check':'Unchanged nominal geometry with alignment_release=False; unknown is not admissible',
    'fallback':'Check zero arm command; unresolved hold remains explicitly unverified',
    'control_budget':100,
    'safety_guarantee':False,
}

class TerminalHoldController(EstimatedPoseController):
    @staticmethod
    def terminal_spec():return copy.deepcopy(TERMINAL_SPEC)

    @staticmethod
    def policy_spec():
        result=EstimatedPoseController.policy_spec()
        result['terminal_active_hold']=copy.deepcopy(TERMINAL_SPEC)
        result['terminal_change_scope']='One terminal latch and active TCP hold; all nonterminal decisions unchanged'
        return result

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.terminal_target_tcp=None
        self.terminal_entry_control=None
        self._runtime_control=0

    def _active_tcp_hold(self,obs):
        current=np.asarray(obs.tcp_world_p_qwxyz,dtype=float)
        target=self.terminal_target_tcp
        if np.array_equal(current,target):return np.zeros(6)
        cfg=self.config
        translation=cfg['translation_feedback_gain']*rotation(self.fixture).inv().apply(target[:3]-current[:3])/cfg['translation_gain_m']
        translation=bounded(translation,cfg['near_translation_norm_cap'])
        root=rotation(getattr(self.geometry_screen,'robot_root_world_p_qwxyz',(0,0,0,1,0,0,0)))
        delta_root=root.inv()*rotation(target)*rotation(current).inv()*root
        euler=delta_root.as_euler('XYZ')
        rotation_command=rotation(self.fixture).inv().apply(root.apply(cfg['orientation_feedback_gain']*euler))/cfg['rotation_gain_rad']
        rotation_command=bounded(rotation_command,cfg['rotation_norm_cap'])
        return np.clip(np.r_[translation,rotation_command],-1.,1.)

    def decide(self,obs,*,residual_arm=None):
        self._runtime_control+=1
        if type(obs) is not RuntimeObservation:
            return super().decide(obs,residual_arm=residual_arm)
        try:
            state=self.geometry_screen.estimated_state(obs)
            finite=all(np.isfinite(float(state[k])) for k in
                ('estimated_worst_depth_mm','estimated_worst_lateral_mm','estimated_orientation_error_deg'))
        except Exception:
            return super().decide(obs,residual_arm=residual_arm)
        if not finite:
            return dict(executed_arm=[0.]*6,decision='terminal_fallback_unknown_state',phase='invalid',
                selected_check=dict(passed=False,status='unknown',reason='nonfinite_terminal_entry_state'),
                candidate_checks={},estimated_state=None,fallback_not_guaranteed_safe=True,
                guarantee='None; invalid estimate has no accepted terminal action')
        if (self.terminal_target_tcp is None and self._aligned(state) and
                float(state['estimated_worst_depth_mm'])<=TERMINAL_SPEC['entry_estimated_worst_depth_mm']):
            self.terminal_target_tcp=np.asarray(obs.tcp_world_p_qwxyz,dtype=float).copy()
            self.terminal_entry_control=self._runtime_control
        if self.terminal_target_tcp is None:
            result=super().decide(obs,residual_arm=residual_arm)
            result['terminal_hold_state']=dict(active=False,entry_control=None,target_tcp_world_p_qwxyz=None)
            return result
        self._learned_check_pending=False
        command=self._active_tcp_hold(obs)
        check=self._check(obs,command,alignment_release=False)
        checks={'terminal_active_hold':check}
        if check['passed']:
            decision='terminal_active_hold';selected=check;executed=command
            unresolved=False
        else:
            hold=self._check(obs,np.zeros(6),alignment_release=False)
            checks['terminal_fallback_zero']=hold
            decision='terminal_fallback_zero_checked' if hold['passed'] else 'terminal_fallback_zero_unresolved'
            selected=hold;executed=np.zeros(6);unresolved=True
        return dict(executed_arm=executed.tolist(),decision=decision,phase='terminal_hold',
            selected_check=selected,candidate_checks=checks,estimated_state=state,
            fallback_not_guaranteed_safe=unresolved,
            guarantee='None; finite nominal geometry checks and runtime TCP hold only',
            candidate_admission_policy='phase_aware_learned_alignment_v2_with_terminal_active_hold',
            terminal_hold_state=dict(active=True,entry_control=self.terminal_entry_control,
                target_tcp_world_p_qwxyz=self.terminal_target_tcp.tolist(),
                active_hold_candidate_admitted=bool(check['passed']),
                native_success_used=False,actual_wheel_pose_used=False,contact_force_used=False))

"""One runtime-only change: classical-first arbitration during advance.

The factory subclasses the supplied frozen controller without importing its
simulation or learned-model dependencies. Approach/alignment, learned weights,
fixed calibration, physical setup, thresholds and terminal hold stay unchanged.
This is an empirical hybrid controller, not a formal or minimum-change filter.
"""
from __future__ import annotations

import copy
import math
import numbers

REPAIR_VERSION='classical_first_advance_arbitration_v1'
REPAIR_SPEC=dict(
    version=REPAIR_VERSION,
    change_scope='Only arbitration after the frozen controller returns phase advance',
    original_controller_calls_per_decision=1,
    candidate='The existing _classical_action(observation, current_estimated_state, advance)',
    final_check='The existing _check with alignment_release=False; passed and geometry_passed must be True, status and geometry_status clear, and unknown_geometry_states zero',
    selection='Prioritize the checked existing classical advance candidate; preserve an already selected classical advance action',
    rejected_or_unresolved='Retain the original complete decision if the additional candidate is invalid, rejected, unknown or raises an exception',
    unchanged=['PPO and CFM weights','learned action target','TRAIN grasp mean','physics',
        'controller gains and thresholds','110-control budget','approach and alignment',
        'retreat','terminal hold','native success definition','evaluation-only force and object truth'],
    control_inputs='Existing runtime observation, fixed calibration and current estimated state only',
    forbidden_control_inputs=['actual wheel pose','native success','is_grasped','contact force','future states'],
    learning_role='The existing learned component remains available before advance and whenever the frozen phase machine returns to alignment',
    safety_guarantee=False,
)


def finite_bounded_arm(value):
    """Validate an existing six-coordinate normalized action without modifying it."""
    try:
        result=list(value)
    except TypeError as error:
        raise ValueError('Classical advance action must be an iterable arm6') from error
    if len(result)!=6 or any(isinstance(v,bool) or not isinstance(v,numbers.Real)
        or not math.isfinite(float(v)) or abs(float(v))>1. for v in result):
        raise ValueError('Classical advance action must be finite bounded arm6')
    return [float(v) for v in result]


def known_clear(check):
    """Do not promote missing, contradictory or unresolved geometry metadata."""
    if not isinstance(check,dict):
        return False
    count=check.get('unknown_geometry_states')
    return (check.get('passed') is True and check.get('geometry_passed') is True
        and check.get('status')=='clear' and check.get('geometry_status')=='clear'
        and not isinstance(count,bool) and isinstance(count,numbers.Integral) and count==0)


def build_controller_class(Base):
    """Build one explicit arbitration subclass of the supplied frozen class."""
    if not isinstance(Base,type):
        raise TypeError('Expected the frozen controller class')

    class ClassicalFirstAdvanceController(Base):
        @staticmethod
        def repair_spec():
            return copy.deepcopy(REPAIR_SPEC)

        @staticmethod
        def policy_spec():
            spec=copy.deepcopy(Base.policy_spec())
            spec['classical_first_advance_repair']=copy.deepcopy(REPAIR_SPEC)
            return spec

        def decide(self,obs,*,residual_arm=None):
            # The frozen state machine is advanced exactly once.
            original=super().decide(obs,residual_arm=residual_arm)
            if not isinstance(original,dict):
                return original
            result=dict(original)
            diagnostic=dict(version=REPAIR_VERSION,applied=False,additional_candidate_checked=False,
                selected_classical_priority=False,
                original_decision=original.get('decision'),original_phase=original.get('phase'),
                original_selected_check=copy.deepcopy(original.get('selected_check')),
                original_executed_arm=copy.deepcopy(original.get('executed_arm')),
                control_inputs='Existing runtime observation and estimated state only',
                actual_wheel_pose_used=False,native_success_used=False,contact_force_used=False)
            result['repair_version']=REPAIR_VERSION
            result['repair_arbitration']=diagnostic
            terminal=original.get('terminal_hold_state')
            if original.get('phase')!='advance' or (isinstance(terminal,dict) and terminal.get('active') is True):
                diagnostic['reason']='frozen_nonadvance_or_terminal_decision_preserved'
                return result
            if original.get('decision') in ('classical_advance','classical_advance_priority'):
                diagnostic['reason']='frozen_classical_advance_already_selected'
                return result
            diagnostic['applied']=True
            state=original.get('estimated_state')
            if not isinstance(state,dict):
                diagnostic['reason']='missing_estimated_state_original_preserved'
                return result
            try:
                command=finite_bounded_arm(self._classical_action(obs,state,'advance'))
                diagnostic['classical_candidate_arm']=command.copy()
                diagnostic['additional_candidate_checked']=True
                check=self._check(obs,command,alignment_release=False)
                diagnostic['classical_candidate_check']=copy.deepcopy(check)
                if not known_clear(check):
                    diagnostic['reason']='classical_candidate_not_known_clear_original_preserved'
                    return result
            except Exception as error:
                diagnostic['reason']='classical_candidate_error_original_preserved'
                diagnostic['error']=f'{type(error).__name__}: {error}'
                return result
            checks=copy.deepcopy(original.get('candidate_checks') or {})
            if not isinstance(checks,dict):
                diagnostic['reason']='invalid_original_candidate_checks_original_preserved'
                return result
            checks['classical_advance_priority']=copy.deepcopy(check)
            result.update(executed_arm=command,decision='classical_advance_priority',
                selected_check=copy.deepcopy(check),candidate_checks=checks,
                fallback_not_guaranteed_safe=False)
            diagnostic.update(selected_classical_priority=True,
                reason='existing_classical_advance_known_clear_and_prioritized')
            return result

        def decide_from_features(self,obs,features90,*,residual_arm=None):
            # The frozen estimator wrapper calls self.decide once and then adds
            # its original descriptive version. Restore this repair identity last.
            result=super().decide_from_features(obs,features90,residual_arm=residual_arm)
            if isinstance(result,dict):
                result=dict(result)
                result.update(runtime_method_version=REPAIR_VERSION,repair_version=REPAIR_VERSION,
                    repair_spec=copy.deepcopy(REPAIR_SPEC))
            return result

    ClassicalFirstAdvanceController.__name__='ClassicalFirstAdvanceController'
    ClassicalFirstAdvanceController.__qualname__='ClassicalFirstAdvanceController'
    return ClassicalFirstAdvanceController

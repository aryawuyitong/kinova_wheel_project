"""One approach-stage learned-candidate admission repair.

The frozen policy networks, candidate order, geometry, alignment/recovery and
terminal hold are inherited unchanged. This empirical guard is not a safety
certificate and does not establish successful insertion at unvisited states.
"""
from __future__ import annotations

import copy
import math
import numpy as np

from terminal_hold_controller import TerminalHoldController
from runtime_filter import estimate_from_pose

GUARD_VERSION='approach_stage_learned_progress_guard_v1'
GUARD_SPEC=dict(version=GUARD_VERSION,
    change_scope='Only an initial approach-stage learned candidate after known-clear geometry',
    applies_when=['self.phase == ppo','learned candidate pending before parent check',
                  'alignment_release is false','parent geometry/admission check passed with clear geometry'],
    required_progress='Current estimated wheel z minus predicted endpoint wheel z must be at least config.minimum_release_inward_mm',
    threshold_source='Existing frozen config.minimum_release_inward_mm, not a new fitted margin',
    frozen_threshold_reference_mm=.1,
    predictor='Unchanged full-command rigid-grasp nominal endpoint from the existing geometry check',
    cached_endpoint_used_when_available=True,
    unchanged=['policy weights','residual weights','TRAIN grasp mean','candidate priority',
               'native full/half candidates','alignment phase even outside the near region',
               'retreat and classical fallback','all near-region checks','terminal hold','100-control budget'],
    control_inputs='Existing runtime TCP, fixed grasp/fixture calibration and candidate command only',
    forbidden_control_inputs=['actual wheel pose','native success','is_grasped','contact force','future state'],
    unresolved_prediction='Reject the learned candidate and retain the existing candidate/fallback sequence',
    safety_guarantee=False)


class FarProgressController(TerminalHoldController):
    @staticmethod
    def guard_spec():
        return copy.deepcopy(GUARD_SPEC)

    @staticmethod
    def policy_spec():
        spec=TerminalHoldController.policy_spec()
        spec['parent_policy_version']=spec['version']
        spec['version']=GUARD_VERSION
        spec['approach_progress_guard']=copy.deepcopy(GUARD_SPEC)
        spec['change_scope']='One approach-stage learned-candidate minimum inward check; all other decisions inherited'
        return spec

    def _check(self,obs,action,*,alignment_release=False):
        # The parent consumes and resets this flag at the start of its check.
        learned_pending=bool(getattr(self,'_learned_check_pending',False))
        approach_context=(learned_pending and self.phase=='ppo' and not alignment_release)
        check=super()._check(obs,action,alignment_release=alignment_release)
        if not approach_context or check.get('passed') is not True:
            return check
        # Never promote an unresolved or inconsistent geometry result.
        if (check.get('geometry_passed') is not True
                or check.get('geometry_status')!='clear'
                or check.get('unknown_geometry_states',0)!=0):
            result=dict(check)
            result.update(passed=False,status='unknown',reason='unresolved_approach_candidate_geometry')
            return result
        result=dict(check)
        result.update(approach_progress_guard_applied=True,
            approach_progress_guard_version=GUARD_VERSION,
            original_admission_rule=check.get('admission_rule'),
            admission_rule='approach_learned_minimum_inward')
        try:
            current=self.geometry_screen.estimated_state(obs)
            endpoint=check.get('endpoint_wheel_pose_p_qwxyz')
            source='cached_geometry_endpoint'
            if endpoint is None:
                endpoint=self.geometry_screen.predict_wheel(obs,np.asarray(action,dtype=float),np.asarray([1.]))[0]
                source='unchanged_nominal_predictor_endpoint'
            endpoint=np.asarray(endpoint,dtype=float)
            if (endpoint.shape!=(7,) or not np.isfinite(endpoint).all()
                    or abs(float(np.linalg.norm(endpoint[3:]))-1.)>1e-3):
                raise ValueError('Invalid nominal endpoint pose')
            predicted=estimate_from_pose(endpoint,self.fixture)
            current_z=float(current['estimated_wheel_z_mm'])
            predicted_z=float(predicted['estimated_wheel_z_mm'])
            minimum=float(self.config['minimum_release_inward_mm'])
            if not all(math.isfinite(v) for v in (current_z,predicted_z,minimum)) or minimum<0.:
                raise ValueError('Invalid approach progress comparison')
            inward=current_z-predicted_z
            passed=bool(inward>=minimum)
            result.update(predicted_inward_mm=inward,minimum_predicted_inward_mm=minimum,
                approach_progress_guard_passed=passed,approach_progress_endpoint_source=source,
                predicted_endpoint_state=predicted,passed=passed)
            if not passed:
                result.update(status='blocked_task_progress',reason='approach_learned_inward_below_existing_minimum')
            return result
        except Exception as error:
            result.update(passed=False,status='unknown',approach_progress_guard_passed=False,
                reason=f'approach_progress_prediction_error:{type(error).__name__}:{error}')
            return result

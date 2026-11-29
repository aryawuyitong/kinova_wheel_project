"""Validate the predeclared post-repair twelve-trial plan using stdlib only.

This file checks immutable metadata and reset parameters, not reachability,
physical safety, neural predictions or success. No experiment is started here.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import numbers

EXPECTED_CONSTANTS={'schema_version': 1, 'plan_version': 'classical_first_final_new_starts_110_v1', 'purpose': 'One fixed post-repair evaluation on two new same-asset near-nominal starts with matched classical and learned arbitration.', 'source_R2_snapshot_sha256': '50fb880f7f1879215d42d033827c85f22eb734c0419b5cba89c5bc21d42460db', 'source_R2_index': 'action_target_final_files.sha256', 'source_R2_indexed_files': 5860, 'source_R2_plan_sha256': '63e60434d9bba1430d814980f646df5f16c2a57507ff606d24eab23069c88208', 'source_repair_snapshot_sha256': 'c70ced7dc1489dc426a4c70294de34a3f51eb3b873accab5fecaf88aa55b3b48', 'source_repair_index': 'classical_first_advance_files.sha256', 'source_repair_indexed_files': 3184, 'nominal_mount_pose': [0.04999999701976776, 0.0, 0.1249999925494194, 0.0, 0.0, 0.0], 'seed': 0, 'control_horizon': 110, 'control_frequency_hz': 20, 'simulation_frequency_hz': 200, 'planned_initial_condition_families': 2, 'planned_rollouts': 12, 'methods': ['PPO_only', 'PPO_classical_filter', 'PPO_learned_filter', 'CFM_only', 'CFM_classical_filter', 'CFM_learned_filter'], 'historical_condition_counts': {'teacher_train': 8, 'teacher_development': 2, 'previously_exposed_reserved': 4, 'R2_exposed_final': 4, 'explicit_historical_nominal': 1, 'total': 19}, 'historical_nominal_provenance': 'R2 nominal_mount_pose with explicit zero local wheel offset/rotation and seed0; excludes the earlier nominal setup from novelty claims.', 'novelty_signature_fields': ['mount_pose', 'wheel_offset_seat_mm', 'wheel_rotvec_seat_deg'], 'novelty_omits': ['id', 'split', 'family'], 'frozen_models': {'PPO_checkpoint_sha256': 'cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf', 'CFM_checkpoint_sha256': '9a7bcf797e4f866b10b79b126c08ce08db515725ff028e37344cf5bf3e97beea', 'learned_action_target_checkpoint_sha256': '799d0c4e394e6bbb3b5f53d41d9f30232ba8119592bdac22c57d8f62adf380b4', 'learned_selected_epoch': 520, 'learned_neural_history_dimension': 84, 'learned_wrapper_dimension': 90, 'learned_arm_output_dimension': 6, 'fixed_training_mean_grasp_sha256': '1c6952acff464360d2b93ccbf849a7a72d92a901a791360e52ab0bacdc711327'}, 'shared_filter_arbitration': {'version': 'classical_first_advance_arbitration_v1', 'factory': 'classical_first_advance.build_controller_class', 'applies_to': ['classical_filter', 'learned_filter'], 'same_factory_spec_for_both_filtered_variants': True, 'unfiltered_arbitration': False, 'selection': 'Existing checked classical advance is prioritized only during phase advance; other phases and terminal hold unchanged'}, 'execution_rules': {'frozen_before_first_rollout': True, 'outcome_independent': True, 'automatic_training': False, 'automatic_retuning': False, 'automatic_retry': False, 'condition_replacement': False, 'early_stop_on_success': False, 'preserve_all_outcomes': True, 'equal_control_budget_for_all_methods': True, 'paired_measured_resets_required': True, 'realized_initial_states_must_differ': True, 'common_CFM_per_control_noise_required': True, 'nominal_geometry_only': True, 'formal_safety_guarantee': False, 'hardware_force_damage_limit_N': None}, 'validated_reset_bounds': {'wheel_xy_norm_mm': 6.0, 'wheel_abs_z_mm': 4.0, 'wheel_rotvec_norm_deg': 3.0}, 'matched_R2_perturbation_magnitudes': {'wheel_xy_offset_norm_mm': 1.118033988749895, 'wheel_abs_axial_offset_mm': 0.5, 'wheel_rotation_vector_norm_deg': 0.5590169943749475, 'fixture_abs_world_y_shift_mm': 1.5, 'fixture_abs_world_yaw_shift_deg': 0.25}, 'scope': 'Two deterministic sign-reversed new initial-condition families; twelve rollouts are not twelve independent starts or a population robustness guarantee. Original R2 and exposed repair evidence remain separately versioned.'}
EXPECTED_HISTORY_SHA256='c9c9640a9de31cb5da113031ce23dd44b93f2b5b3f853d81b72df4f8a0cb0ff8'
EXPECTED_CONDITIONS_SHA256='c820842b7111fdda67663aba13fa062c17b53aa65b711b6ffe62121c15f6bb59'
METHODS=tuple(EXPECTED_CONSTANTS["methods"])
CASES=("frozen_fresh_1","frozen_fresh_2")


def require(value,message):
    if not value:raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')).hexdigest()


def signature(condition):
    return tuple(tuple(condition[k]) for k in ('mount_pose','wheel_offset_seat_mm','wheel_rotvec_seat_deg'))


def validate_condition(condition):
    require(type(condition) is dict and set(condition)=={'id','split','family','mount_pose','wheel_offset_seat_mm','wheel_rotvec_seat_deg'},
        'Condition fields differ from the predeclared reset contract')
    require(all(type(condition[k]) is str and condition[k] for k in ('id','split','family')),'Invalid condition identity')
    for key,size in (('mount_pose',6),('wheel_offset_seat_mm',3),('wheel_rotvec_seat_deg',3)):
        values=condition[key]
        require(type(values) is list and len(values)==size and all(not isinstance(v,bool) and isinstance(v,numbers.Real)
            and math.isfinite(float(v)) for v in values),'Invalid finite reset vector: '+key)
    offset=condition['wheel_offset_seat_mm'];rotation=condition['wheel_rotvec_seat_deg']
    require(math.hypot(*offset[:2])<=6. and abs(offset[2])<=4.
        and math.sqrt(sum(v*v for v in rotation))<=3.,'Reset exceeds the existing finite task bounds')


def equal_metadata(actual,expected):
    if type(expected)is dict:
        return type(actual)is dict and set(actual)==set(expected) and all(equal_metadata(actual[k],v) for k,v in expected.items())
    if type(expected)is list:
        return type(actual)is list and len(actual)==len(expected) and all(equal_metadata(a,b) for a,b in zip(actual,expected))
    if type(expected)is bool or expected is None:
        return actual is expected
    return type(actual)is type(expected) and actual==expected


def validate_plan(plan):
    require(type(plan) is dict and set(plan)==set(EXPECTED_CONSTANTS)|{'conditions','trial_schedule','historical_reset_conditions'},
        'Plan has missing or unknown fields')
    for key,expected in EXPECTED_CONSTANTS.items():
        require(equal_metadata(plan[key],expected),'Frozen plan metadata or source identity changed: '+key)
    history=plan['historical_reset_conditions']
    require(type(history) is list and len(history)==19,'Historical reset coverage must include18 exposed conditions plus nominal')
    for condition in history:validate_condition(condition)
    require(len({c['id'] for c in history})==19 and len({signature(c) for c in history})==19,
        'Historical conditions or reset signatures are duplicated')
    require(fingerprint(history)==EXPECTED_HISTORY_SHA256,'Historical source conditions changed or are missing')
    conditions=plan['conditions']
    require(type(conditions) is list and len(conditions)==2,'Exactly two predeclared new families are required')
    for condition in conditions:validate_condition(condition)
    require(tuple(c['id'] for c in conditions)==CASES and all(c['split']=='test' and c['family']==c['id'] for c in conditions),
        'New family identities or evaluation roles changed')
    require(len({signature(c) for c in conditions})==2 and not ({signature(c) for c in history}&{signature(c) for c in conditions}),
        'New condition duplicates a historical or another new reset')
    require(fingerprint(conditions)==EXPECTED_CONDITIONS_SHA256,'Predeclared new conditions or perturbation magnitudes changed')
    reference=EXPECTED_CONSTANTS['matched_R2_perturbation_magnitudes'];nominal=EXPECTED_CONSTANTS['nominal_mount_pose']
    for condition in conditions:
        offset=condition['wheel_offset_seat_mm'];rotation=condition['wheel_rotvec_seat_deg'];mount=condition['mount_pose']
        values=(math.hypot(*offset[:2]),abs(offset[2]),math.sqrt(sum(v*v for v in rotation)),
            1000*abs(mount[1]-nominal[1]),math.degrees(abs(mount[5]-nominal[5])))
        keys=('wheel_xy_offset_norm_mm','wheel_abs_axial_offset_mm','wheel_rotation_vector_norm_deg',
            'fixture_abs_world_y_shift_mm','fixture_abs_world_yaw_shift_deg')
        require(all(math.isclose(value,reference[key],rel_tol=0,abs_tol=1e-12) for key,value in zip(keys,values)),
            'New perturbation magnitudes differ from the original R2 magnitude')
    schedule=plan['trial_schedule'];expected_schedule=[dict(case=case,method=method) for case in CASES for method in METHODS]
    require(type(schedule) is list and len(schedule)==12 and all(type(row)is dict and set(row)=={'case','method'} for row in schedule)
        and schedule==expected_schedule,'Trial schedule is missing, duplicated, reordered or has undeclared methods')
    return {condition['id']:copy.deepcopy(condition) for condition in conditions}

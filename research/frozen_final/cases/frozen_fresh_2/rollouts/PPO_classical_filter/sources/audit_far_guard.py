#!/usr/bin/env python3
"""Evaluate one proposed far learned-candidate progress guard on saved states.

Static kinematics only: no neural forward pass, checkpoint deserialization,
physics, CAD intersection, training, or reserved-test access. Counterfactuals
past the first changed action are not new closed-loop trajectories.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import numpy as np

PPO_TERMINAL_SHA = 'c3af51036b45729ed3a2ff9392f638371b206720316489f8707344d47ea9468f'
CFM_DEVELOPMENT_SHA = '9d47b74d693cde3c58e92132ef4f4fa422c29647e9f3def528050965505d5c15'
MINIMUM_INWARD_MM = .1
CASES = ('val_combined_neg', 'val_combined_pos')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='ascii'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='ascii').splitlines() if line.strip()]


def verify_source(root, filename, expected):
    root = Path(root).resolve()
    require(digest(root/filename) == expected, 'Source evidence anchor changed: ' + filename)
    declared = {}
    for line in (root/filename).read_text(encoding='ascii').splitlines():
        require(len(line)>66 and line[64:66]=='  ', 'Malformed source index')
        sha, name = line[:64], line[66:]
        relative = PurePosixPath(name)
        require(name and relative.as_posix()==name and not relative.is_absolute()
            and '..' not in relative.parts and '\\' not in name and name not in declared,
            'Unsafe source index entry')
        require((root/name).is_file() and not (root/name).is_symlink() and digest(root/name)==sha,
            'Changed source file: ' + name)
        declared[name] = sha
    require(not any(p.is_symlink() for p in root.rglob('*'))
        and {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
        == set(declared)|{filename}, 'Source evidence coverage changed')
    return len(declared)


def far_learned_gate_applies(action):
    check = action.get('candidate_checks', {}).get('learned_candidate')
    return bool(action.get('phase') == 'ppo' and check is not None and check.get('passed') is True
        and check.get('geometry_passed') is True
        and check.get('geometry_status', check.get('status')) == 'clear'
        and check.get('unknown_geometry_states', 0) == 0
        and check.get('alignment_release_required') is False)


def run_audit(project_dir, ppo_terminal_run, cfm_development_run, output_dir):
    project, ppo, cfm, output = (Path(p).resolve() for p in
        (project_dir, ppo_terminal_run, cfm_development_run, output_dir))
    require(not output.exists() and all(not output.is_relative_to(p) and not p.is_relative_to(output)
        for p in (ppo, cfm)), 'Choose fresh offline audit output outside source archives')
    counts = dict(PPO=verify_source(ppo, 'terminal_hold_trial_files.sha256', PPO_TERMINAL_SHA),
        CFM=verify_source(cfm, 'cfm_closed_loop_files.sha256', CFM_DEVELOPMENT_SHA))
    require(counts == {'PPO': 355, 'CFM': 470}, 'Saved source file counts changed')
    for name in ('geometry_screen.py', 'estimated_pose_controller.py', 'runtime_filter.py'):
        require(digest(Path(__file__).with_name(name)) == digest(ppo/'sources'/name),
            'Frozen kinematic helper changed: ' + name)
    from geometry_screen import GeometryScreen
    from estimated_pose_controller import nominal_calibration
    from runtime_filter import RuntimeObservation, estimate_from_pose
    protocol = read(ppo/'protocol.json')
    require(protocol['controller_config']['minimum_release_inward_mm'] == MINIMUM_INWARD_MM,
        'The proposed guard must reuse the existing 0.1 mm minimum inward gate')
    nominal = nominal_calibration(read(ppo/'runtime_calibration.json'))
    mean = np.asarray(read(ppo/'training_mean_calibration.json')['mean_grasp_tcp_p_qwxyz'], dtype=float)
    reference = project/'runs/gripper-nominal-final-policy-20261103T042305.321633Z-58c0c1ae/evaluation_summary.json'
    root_pose = read(reference)['episodes'][0]['reset_robot_state']['robot_pose_p_qwxyz']
    records = []
    overview = {}
    for proposer, source, method in [('PPO', ppo, 'Learned_terminal_hold'), ('CFM', cfm, 'CFM_frozen_filter')]:
        overview[proposer] = {}
        for case in CASES:
            run = source/'cases'/case/'rollouts'/method
            config = read(run/'run_config.json')
            require(digest(reference) == config['runtime_screen_source_provenance']['robot_root_calibration_sha256']
                if 'runtime_screen_source_provenance' in config else
                digest(reference) == read(ppo/'cases'/case/'rollouts/Learned_terminal_hold/run_config.json')
                    ['runtime_screen_source_provenance']['robot_root_calibration_sha256'],
                'Fixed robot-root calibration changed')
            screen = GeometryScreen(None, {}, protocol['fixtures'][case], nominal, root_pose)
            grasp = mean.copy();grasp[3:] /= np.linalg.norm(grasp[3:])
            screen._grasp=grasp;screen._scenario_grasps=grasp[None,:]
            actions = rows(run/'filter_actions.jsonl')
            require([a['control'] for a in actions] == list(range(1,101)), 'Incomplete saved decision sequence')
            far, rejected, evaluated = [], [], []
            for action in actions:
                relevant = far_learned_gate_applies(action)
                row = dict(proposer=proposer, case=case, control=action['control'],
                    old_decision=action['decision'], old_phase=action['phase'],
                    guard_applies_to_old_known_clear_far_learned_candidate=relevant,
                    minimum_inward_mm=MINIMUM_INWARD_MM,
                    predicted_inward_mm=None, would_pass_new_far_guard=None,
                    affects_old_selected_action=False)
                if relevant:
                    require(action['decision']=='learned_candidate', 'Passing first learned candidate was not selected')
                    obs = RuntimeObservation(**action['runtime_observation'])
                    state = screen.estimated_state(obs)
                    endpoint = screen.predict_wheel(obs, np.asarray(action['executed_arm']), np.asarray([1.]))[0]
                    predicted = estimate_from_pose(endpoint, screen.fixture_world_p_qwxyz)
                    inward = float(state['estimated_wheel_z_mm']-predicted['estimated_wheel_z_mm'])
                    passed = inward >= MINIMUM_INWARD_MM
                    row.update(predicted_inward_mm=inward, would_pass_new_far_guard=passed,
                        affects_old_selected_action=not passed)
                    far.append(action['control']);evaluated.append(inward)
                    if not passed: rejected.append(action['control'])
                records.append(row)
            overview[proposer][case] = dict(saved_controls=100, far_learned_controls=far,
                far_learned_controls_count=len(far), far_learned_guard_passed_count=len(far)-len(rejected),
                far_learned_guard_rejected_count=len(rejected), rejected_old_selected_controls=rejected,
                first_old_action_would_change_control=rejected[0] if rejected else None,
                unchanged_prefix_controls=(rejected[0]-1) if rejected else 100,
                minimum_predicted_inward_for_tested_far_learned_candidates_mm=min(evaluated) if evaluated else None,
                interpretation='All old decisions preserved by this sole guard on saved states' if not rejected else
                    'Only the prefix before first rejection remains a prospective exact trajectory; later entries are saved-state counterfactuals')
    require(all(overview['PPO'][case]['far_learned_guard_rejected_count']==0 for case in CASES),
        'The proposed guard would alter an already accepted PPO development trajectory')
    require(all(overview['CFM'][case]['far_learned_guard_rejected_count']>0 for case in CASES),
        'The guard does not reject the diagnosed CFM failure behavior')
    output.mkdir(parents=True)
    with (output/'far_guard_saved_state_checks.csv').open('x',newline='',encoding='ascii') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    result = dict(status='offline_far_guard_audit_complete', source_ppo_terminal_sha256=PPO_TERMINAL_SHA,
        source_cfm_development_sha256=CFM_DEVELOPMENT_SHA, source_files_verified=counts,
        tested_saved_states=400, minimum_inward_mm=MINIMUM_INWARD_MM,
        threshold_source='Unchanged controller_config.minimum_release_inward_mm; no new threshold tuning',
        guard_scope='Only old known-clear far learned candidates in phase ppo; ALIGN/retreat/advance, near gates, candidate order, weights, calibration and terminal behavior remain unchanged.',
        cases=overview, old_PPO_recorded_decisions_preserved=True,
        prospective_new_CFM_success_established=False, neural_inference_runs=0, physics_rollouts=0,
        CAD_intersections=0, reserved_initial_states_read=False,
        interpretation='Offline gate compatibility only. A new closed-loop development trial is still required; no inference from saved post-divergence states to the new trajectory.')
    (output/'far_guard_audit_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='ascii')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('project-dir','ppo-terminal-run','cfm-development-run','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=run_audit(args.project_dir,args.ppo_terminal_run,args.cfm_development_run,args.output_dir)
    print('FAR_GUARD_OFFLINE_AUDIT '+json.dumps(result),flush=True)


if __name__=='__main__':main()

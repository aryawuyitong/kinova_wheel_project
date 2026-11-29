"""Portable saved-data verification of one exposed-start ADVANCE arbitration repair.

Only standard-library arithmetic and hash-bound portable verifier helpers run.
This file does not run a policy, train a model, construct physics or execute CAD.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil

from repair_common import verify_snapshot, safe_relative, SOURCE_SHA, SOURCE_INDEX, OUTPUT_INDEX
import saved_measurement_checks as measured
import verify_action_target_horizon as horizon
import verify_action_target_final as final
import verify_cfm_closed_loop as cfm

CLOSEOUT_SHA = '00eb7fb6a5cf898c694ef3aeb3371e014bcc53e5ca42aaa659b5c1193bac27a4'
METHOD_VERSION = 'classical_first_advance_development_v1'
CONTROLLER_VERSION = 'classical_first_advance_arbitration_v1'
CASE = 'fresh_combined_1'
METHODS = ('PPO_learned_filter', 'CFM_learned_filter')
DEFAULT_NUMERICAL = Path('/Users/arshwu/Desktop/11785/kinova-final-evidence-2026-11-27/runtime-action-target-final/evidence-copy.JPKtxI/action-target-final.e4uee511')
require, digest, read, rows = measured.require, measured.digest, measured.read, measured.rows


def frames(run):
    result = [r for r in rows(Path(run)/'rollout.jsonl') if r.get('event') == 'frame']
    require([r['step'] for r in result] == list(range(111)), 'Expected saved states0 through110')
    return result


def same_numbers(a, b, label, atol=1e-8):
    if isinstance(b, list):
        require(isinstance(a, list) and len(a) == len(b), label+': shape differs')
        for i, (x,y) in enumerate(zip(a,b)):
            same_numbers(x,y,label+f'[{i}]',atol)
    elif isinstance(b, bool):
        require(a is b, label+': boolean differs')
    elif b is None:
        require(a is None, label+': missing value differs')
    elif isinstance(b,(int,float)):
        require(type(a) in (int,float) and math.isfinite(a) and math.isclose(a,b,abs_tol=atol,rel_tol=1e-9),label+': value differs')
    else:
        require(a == b,label+': semantic value differs')


def known_clear(check):
    return isinstance(check,dict) and check.get('passed') is True and check.get('geometry_passed') is True \
        and check.get('status') == check.get('geometry_status') == 'clear' \
        and type(check.get('unknown_geometry_states')) is int and check['unknown_geometry_states'] == 0


def verify_arbitration(actions):
    selected, checked, applied = [], [], []
    for a in actions:
        k=a['control'];audit=a['repair_arbitration']
        require(a['repair_version']==audit['version']==CONTROLLER_VERSION,'Repair controller identity differs')
        require(all(audit[key] is False for key in ('actual_wheel_pose_used','native_success_used','contact_force_used')),
                'Repair arbitration used undeclared evaluation-only information')
        original=audit['original_decision'];phase=audit['original_phase']
        require(a['phase']==phase,'ADVANCE arbitration changed the phase machine')
        active=bool((a.get('terminal_hold_state') or {}).get('active',False))
        eligible=phase=='advance' and not active and original not in ('classical_advance','classical_advance_priority')
        require(audit['applied'] is eligible,'Repair applied outside its one declared phase/candidate condition')
        if audit['applied']:applied.append(k)
        if audit['additional_candidate_checked']:checked.append(k)
        if audit['selected_classical_priority']:
            require(eligible and audit['additional_candidate_checked'] is True
                    and known_clear(audit.get('classical_candidate_check')),'Prioritized classical action is not known clear')
            command=audit['classical_candidate_arm']
            require(len(command)==6 and all(type(v) in (int,float) and math.isfinite(v) and abs(v)<=1 for v in command),
                    'Prioritized classical command is not bounded arm6')
            require(a['decision']=='classical_advance_priority' and a['selected_check']==audit['classical_candidate_check']
                    and a['candidate_checks']['classical_advance_priority']==a['selected_check'],
                    'Prioritized candidate was not its saved final checked candidate')
            same_numbers(a['executed_arm'],command,'Classical priority execution',1e-12)
            same_numbers(a['executed_action'][:6],command,'Wrapper classical priority execution',1e-7)
            selected.append(k)
        else:
            require(a['decision']==original and a['selected_check']==audit['original_selected_check'],
                    'Nonselected repair changed the frozen original choice')
            same_numbers(a['executed_arm'],audit['original_executed_arm'],'Preserved original command',1e-12)
            if audit['additional_candidate_checked'] and 'classical_candidate_check' in audit:
                require(not known_clear(audit['classical_candidate_check']),
                        'A known-clear additional candidate was rejected without the declared priority')
    return {'applied_controls':applied,'additional_candidate_checked_controls':checked,
            'classical_priority_controls':selected,'classical_priority_control_count':len(selected),
            'learned_candidate_controls':[a['control'] for a in actions if a['decision']=='learned_candidate']}


def equal_numeric(a,b,atol):
    if isinstance(a,(list,tuple)) or isinstance(b,(list,tuple)):
        return isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)) and len(a)==len(b) and all(equal_numeric(x,y,atol) for x,y in zip(a,b))
    return type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol


def verify_prefix(reference_run, repair_run, prefix_controls=43):
    oldf,newf=frames(reference_run),frames(repair_run)
    olda,newa=rows(reference_run/'filter_actions.jsonl'),rows(repair_run/'filter_actions.jsonl')
    oldraw,newraw=horizon.physics_rows(reference_run),horizon.physics_rows(repair_run)
    errors=[]
    state_keys=('observation','joint_positions','robot_pose_p_qwxyz','tcp_pose_p_qwxyz',
                'wheel_pose_p_qwxyz','hub_pose_p_qwxyz','leg_pose_p_qwxyz','worst_depth_mm','worst_align_dist_mm')
    for k in range(prefix_controls+1):
        for key in state_keys:
            if not equal_numeric(oldf[k][key],newf[k][key],2e-6):errors.append(f'control{k}.{key}')
        for key in ('native_success','is_grasped'):
            if oldf[k][key] is not newf[k][key]:errors.append(f'control{k}.{key}')
    for k in range(prefix_controls):
        for key in ('decision','phase'):
            if olda[k][key]!=newa[k][key]:errors.append(f'action{k+1}.{key}')
        for key in ('ppo_proposal','executed_action','runtime_features_90','learned_residual_arm'):
            if not equal_numeric(olda[k][key],newa[k][key],2e-6):errors.append(f'action{k+1}.{key}')
    if not equal_numeric([list(r[:21]) for r in oldraw[:prefix_controls*10]],
                         [list(r[:21]) for r in newraw[:prefix_controls*10]],2e-6):errors.append('prefix object poses')
    if not equal_numeric([list(r[21:]) for r in oldraw[:prefix_controls*10]],
                         [list(r[21:]) for r in newraw[:prefix_controls*10]],.001):errors.append('prefix force components')
    decisions=[k+1 for k,(a,b) in enumerate(zip(olda,newa)) if a['decision']!=b['decision']]
    commands=[k+1 for k,(a,b) in enumerate(zip(olda,newa)) if not equal_numeric(a['executed_action'],b['executed_action'],2e-6)]
    differences=sorted(set(decisions+commands))
    return {'checked_controls':prefix_controls,'checked_control_states':prefix_controls+1,
            'checked_physics_samples':prefix_controls*10,'matched':not errors,'mismatches':errors,
            'first_decision_or_action_difference':differences[0] if differences else None,
            'first_decision_difference':decisions[0] if decisions else None,
            'first_action_difference':commands[0] if commands else None,
            'component_atol':2e-6,'force_component_atol_N':.001}


def verify_noise(reference_run, repair_run):
    old,new=rows(reference_run/'cfm_actor_inputs.jsonl'),rows(repair_run/'cfm_actor_inputs.jsonl')
    require(len(old)==len(new)==110,'CFM seeded-noise coverage differs')
    for k,(a,b) in enumerate(zip(old,new),1):
        require(a['noise_seed']==b['noise_seed']==785000+k and a['initial_noise7']==b['initial_noise7'],
                'CFM random seed or draw changed after trajectory divergence')
    return {'seeded_draws_verified':110,'same_initial_noise_all_controls':True}


def repair_counts(actions):
    return {'decision_counts':dict(Counter(a['decision'] for a in actions)),
            'phase_counts':dict(Counter(a['phase'] for a in actions)),
            'executed_learned_controls':[a['control'] for a in actions if a['decision']=='learned_candidate'],
            'executed_learned_approach_alignment_controls':[a['control'] for a in actions if a['decision']=='learned_candidate' and a['phase'] in ('ppo','align')],
            'priority_override_controls':[a['control'] for a in actions if a['decision']=='classical_advance_priority'],
            'repair_annotated_controls':sum(isinstance(a.get('repair_arbitration'),dict) for a in actions),
            'scope':'Counts refer to actually executed choices, not neural evaluation counts'}


def compare_resets(expected,observed):
    def difference(a,b,length=None,pose=False):
        require(isinstance(a,list) and isinstance(b,list) and len(a)==len(b)>0
                and (length is None or len(a)==length)
                and all(type(v) in (int,float) and math.isfinite(v) for v in a+b),'Invalid measured reset vector')
        b=list(b)
        if pose:
            require(all(abs(math.sqrt(sum(v*v for v in q))-1.)<=1e-3 for q in (a[3:],b[3:])), 'Invalid reset quaternion')
            if sum(x*y for x,y in zip(a[3:],b[3:]))<0:b[3:]=[-v for v in b[3:]]
        delta=max(abs(x-y) for x,y in zip(a,b))
        return {'max_abs_difference':delta,'passed':delta<=2e-6}
    result={'reset_plan':{'passed':all(expected[k]==observed[k] for k in ('seed','reset_mode','mount_pose'))},
            'zero_steps':{'passed':all(s['control_step']==s['physics_samples']==0 for s in (expected,observed))},
            'observation':difference(expected['observation'],observed['observation'],7,True),
            'seated_pose_p_qwxyz':difference(expected['seated_pose_p_qwxyz'],observed['seated_pose_p_qwxyz'],7,True),
            'seated_axis_world':difference(expected['seated_axis_world'],observed['seated_axis_world'],3)}
    for group,names in (('robot_state',('robot_pose_p_qwxyz','tcp_pose_p_qwxyz')),
                        ('actor_states',('wheel_pose_p_qwxyz','hub_pose_p_qwxyz','leg_pose_p_qwxyz'))):
        for name in names:result[name]=difference(expected[group][name],observed[group][name],7,True)
    for name in ('qpos','qvel'):result[name]=difference(expected['robot_state'][name],observed['robot_state'][name])
    for name in ('wheel_linear_velocity_m_s','wheel_angular_velocity_rad_s'):
        result[name]=difference(expected['actor_states'][name],observed['actor_states'][name],3)
    return {'passed':all(r['passed'] for r in result.values()),'component_atol':2e-6,'comparisons':result,'hidden_solver_state_match_claimed':False}


def verify_metrics(run, metric):
    saved=frames(run);config=read(run/'run_config.json');raw=horizon.physics_rows(run)
    geometry=rows(run/'reference_geometry.jsonl');fixture=config['runtime_fixture_world_p_qwxyz']
    resets=rows(run/'measurements/evaluation/resets.jsonl')
    require(len(resets)==1,'Expected one actual reset record')
    reset=measured.flattened(resets[0]['poses_p_qwxyz'])
    for k,frame in enumerate(saved):
        for j,name in enumerate(('wheel','hub','leg')):
            value=reset[j*7:j*7+7] if k==0 else list(raw[k*10-1][j*7:j*7+7])
            require(measured.numeric_equal(frame[name+'_pose_p_qwxyz'],value,2e-6 if k==0 else 0.),
                    'Measured pose does not bind exact raw physics')
        state=measured.independent_native_state(frame['wheel_pose_p_qwxyz'],fixture)
        require(abs(state['worst_depth_mm']-frame['worst_depth_mm'])<=.0002
                and abs(state['worst_align_dist_mm']-frame['worst_align_dist_mm'])<=.0002
                and state['native_success'] is frame['native_success'],'Insertion criterion differs from saved geometry')
    calculated=horizon.independent_metrics(saved,raw,geometry,fixture)
    for key,value in calculated.items():measured.close(metric[key],value,key)
    accepted,zero,strict,sampled=final.metric_acceptance(calculated)
    require(metric['task_acceptance_passed'] is accepted and metric['zero_measured_contact_force'] is zero
            and metric['insertion_with_retained_grip_and_zero_measured_contact'] is strict
            and metric['native_success_without_sampled_overlap'] is sampled
            and metric['task_failure_at_budget'] is (not calculated['native_success_at_end'])
            and metric['force_damage_limit_N'] is None,'Task/force/unknown-geometry outcome classification differs')
    return saved,raw,calculated


def verify_run(run, reference, method, metric):
    config=read(run/'run_config.json');oldconfig=read(reference/'run_config.json')
    proposer=method.split('_',1)[0]
    require(config['primary_method']==config['controller']==method and config['proposal_policy']==config['proposer']==proposer
            and config['control_horizon']==110,'Repair run method or horizon differs')
    require(config['repair_method_version']==METHOD_VERSION and config['evaluation_role']=='development_repair'
            and config['held_out_test'] is False,'Exposed-start repair was mislabeled as an independent test')
    for key in ('proposal_checkpoint_sha256','learned_component_checkpoint_sha256','learned_component_training_dataset_sha256',
                'training_mean_pose_sha256','fixed_grasp_tcp_p_qwxyz','runtime_fixture_world_p_qwxyz','training_condition',
                'reset_override_options','runtime_filter_config','progress_guard_spec','terminal_hold_spec',
                'effective_env_kwargs','live_semantics','seeds','sim_freq','control_freq','asset_sha256'):
        require(config[key]==oldconfig[key],'The one-change repair altered frozen configuration: '+key)
    require(config['proposal_checkpoint_sha256']==(cfm.PPO_SHA if proposer=='PPO' else cfm.CFM_SHA)
            and config['learned_component_checkpoint_sha256']==final.COMPONENT_SHA
            and config['learned_component_training_dataset_sha256']==final.DATASET_SHA,
            'Frozen learned/proposal checkpoint identity differs')
    require(config['actor_input_mode']=='native_TCP' and config['runtime_filter_active'] is True
            and config['learned_component_used_for_control'] is True
            and config['learned_neural_input_dimension']==84 and config['learned_current_proposal_in_neural_input'] is False,
            'Runtime observation or learned component interface differs')
    for key in ('privileged_wheel_pose_used','extra_actor_observations','runtime_decision_ground_truth_access',
                'native_success_used_for_control_or_stopping','actual_wheel_pose_used_for_control','contact_force_used_for_control'):
        require(config[key] is False,'Undeclared runtime information: '+key)
    measured.compare_reset_snapshots(read(reference/'reset_snapshot.json'),read(run/'reset_snapshot.json'))
    reset_meta=read(run/'repair_reset_metadata.json')
    require(reset_meta['control']==reset_meta['physics_samples']==0
            and reset_meta['evaluation_role']=='development_repair' and reset_meta['held_out_test'] is False
            and reset_meta['original_fixture_callback_invoked'] is True,'Repair metadata was not bound before physical control')
    repair_sources=read(run/'repair_sources/repair_source_manifest.json')
    require(repair_sources['repair_version']==CONTROLLER_VERSION and repair_sources['execution_version']==METHOD_VERSION,
            'Per-run repair source identity differs')
    for item in repair_sources['sources']:
        name=item['path'];safe_relative(name)
        require(digest(run/'repair_sources'/name)==item['sha256']==digest(run.parents[3]/'sources'/name),
                'Per-run executed repair source differs from the frozen package')
    saved,raw,calculated=verify_metrics(run,metric)
    actions,actors,trace,controls=(rows(run/name) for name in ('filter_actions.jsonl','actor_inputs.jsonl','action_state_trace.jsonl','measurements/evaluation/controls.jsonl'))
    if proposer=='PPO':binding=horizon.verify_ppo_execution(saved,actions,actors,trace,controls,config)
    else:binding=horizon.verify_actor_execution(saved,actions,actors,rows(run/'cfm_actor_inputs.jsonl'),trace,controls,method)
    bridge=read(run/'runtime_bridge_summary.json')
    targets=final.verify_mode(actions,rows(run/'learned_action_targets.jsonl'),method,bridge)
    arbitration=verify_arbitration(actions)
    terminal=horizon.verify_terminal_log(actions,config)
    for a in actions:
        estimate=a['runtime_grasp_estimate']
        require(estimate['grasp_p_qwxyz']==cfm.MEAN7 and estimate['estimator_kind']=='training_mean'
                and estimate['pose_model_used_for_control'] is False and estimate['ground_truth_used_for_estimation'] is False
                and estimate['pose_features84']==a['runtime_features_90'][:84],'Fixed mean or causal estimator inputs differ')
        selected=a['selected_check']
        if selected.get('passed') is True:
            require(selected.get('geometry_status',selected.get('status'))=='clear' and selected.get('unknown_geometry_states',0)==0,
                    'Executed candidate lacks a known-clear final check')
        else:
            require(a['fallback_not_guaranteed_safe'] is True and all(abs(v)<=1e-12 for v in a['executed_arm']),
                    'Rejected or unresolved candidate lacks declared stationary fallback')
    summary=read(run/'evaluation_summary.json')
    require(summary['status']=='complete' and summary['verification']['passed'] is True and not summary['errors']
            and summary['controls_completed']==110 and summary['physics_samples']==1100 and summary['completed_episodes']==1,
            'Repair rollout did not finish cleanly')
    measured.close(metric['changed_arm_controls'],binding['changed_arm_controls'],'Changed arm control count')
    measured.close(metric['terminal_entry_control'],terminal['terminal_entry_control'],'Terminal entry')
    measured.close(metric['terminal_hold_controls'],len(terminal['terminal_controls']),'Terminal control count')
    result={'measurements':calculated,'arbitration':arbitration,'target_evaluations':targets['target_evaluations'],
            'actual_runtime_inputs_and_execution_bound':True,'control_horizon':110}
    if proposer=='CFM':result['sampling']=verify_noise(reference,run)
    return result


def verify_plots(root):
    manifest=read(root/'report_assets/plot_manifest.json')
    require(manifest['evaluation_role']=='development_repair' and manifest['held_out_test'] is False,'Plot evidence role differs')
    for name,sha in manifest['source_inputs_sha256'].items():
        safe_relative(name)
        require(digest(root/name)==sha,'Plot input hash differs')
    expected={stem+ext for stem in ('advance_repair_progress_and_force','advance_repair_arbitration_and_learning') for ext in ('.png','.pdf')}
    require({p['path'] for p in manifest['products']}==expected,'Expected two PNG/PDF figure pairs')
    for item in manifest['products']:
        safe_relative(item['path'])
        path=root/'report_assets'/item['path'];require(digest(path)==item['sha256'],'Plot product hash differs')
        head=path.read_bytes()[:24]
        require(head[:8]==b'\x89PNG\r\n\x1a\n' if path.suffix=='.png' else head.startswith(b'%PDF-'),'Invalid exported figure signature')


def verify(root,expected,numerical_job=DEFAULT_NUMERICAL):
    root,numerical_job=Path(root).resolve(),Path(numerical_job).resolve()
    listed=verify_snapshot(root,OUTPUT_INDEX,expected)
    original=verify_snapshot(numerical_job,SOURCE_INDEX,SOURCE_SHA,5860)['files_sha256']
    require(digest(root/'source_final_files.sha256')==SOURCE_SHA,'Copied original final index differs')
    selection=read(root/'source_selection.json')
    require(selection['source_final_snapshot_sha256']==SOURCE_SHA
            and set(selection['files_sha256'])==set(selection['copied_relative_paths']),
            'Copied source selection identity or coverage differs')
    for relative,sha in selection['files_sha256'].items():
        safe_relative(relative);copied=selection['copied_relative_paths'][relative];safe_relative(copied)
        require(original.get(relative)==sha and digest(root/copied)==sha,'Copied frozen source differs: '+relative)
    require(digest(root/'source_closeout_files.sha256')==CLOSEOUT_SHA,'Accepted source closeout index differs')
    closeout_files=cfm.declarations(root/'source_closeout_files.sha256')
    require(digest(root/'source_closeout_summary.json')==closeout_files['closeout_summary.json'],
            'Accepted closeout summary differs from its fixed index')
    closeout=read(root/'source_closeout_summary.json')
    require(closeout['source_final_snapshot_sha256']==SOURCE_SHA and closeout['ppo_geometry']['classification']=='independently_clear',
            'Repair source closeout is not the accepted pointwise diagnosis')
    source=root/'source_reference'
    for method in METHODS:
        reference=source/method
        require(reference.is_dir(),'Missing frozen original reference rollout')
        for path in reference.rglob('*'):
            if path.is_file():
                relative=f'cases/{CASE}/rollouts/{method}/'+path.relative_to(reference).as_posix()
                require(original.get(relative)==digest(path),'Reference file differs from the original R2 snapshot: '+relative)
    summary=read(root/'advance_repair_comparison.json')
    require(summary['status']=='complete' and summary['evaluation_role']=='development_repair' and summary['held_out_test'] is False
            and summary['source_final_snapshot_sha256']==SOURCE_SHA and summary['source_closeout_snapshot_sha256']==CLOSEOUT_SHA
            and summary['method_version']==METHOD_VERSION and summary['control_horizon']==110
            and set(summary['methods'])==set(METHODS),'Repair summary identity or development scope differs')
    require(summary['source_unchanged'] is True and summary['new_training_runs']==0 and summary['models_changed'] is False,
            'One-change repair altered training or frozen sources')
    require(summary['physics_changed'] is False and summary['independent_test_claim'] is False
            and summary['new_held_out_test_rollouts']==0 and summary['video_generated'] is False
            and summary['completed_rollouts']==summary['planned_rollouts']==2,'Development repair scope or coverage differs')
    protocol=read(root/'protocol.json')
    require(protocol['evaluation_role']=='development_repair' and protocol['held_out_test'] is False
            and protocol['source_final_snapshot_sha256']==SOURCE_SHA and protocol['source_closeout_snapshot_sha256']==CLOSEOUT_SHA
            and protocol['final_method_version']==METHOD_VERSION and protocol['control_horizon']==110,
            'Executed protocol identity differs')
    freeze=root/'repair_freeze'
    verify_snapshot(freeze,'repair_freeze_files.sha256',protocol['freeze_snapshot_sha256'])
    for name in ('classical_first_advance.py','run_advance_repair_case.py','repair_spec.json'):
        require(digest(freeze/name)==digest(root/'sources'/name),'Executed repair source differs from its pre-run freeze')
    require(read(freeze/'repair_spec.json')==protocol['repair_spec']==summary['repair_spec'],'Frozen one-change specification differs')
    reports={}
    original_metrics=read(root/'source_final_comparison.json')['cases'][CASE]['methods']
    for method in METHODS:
        entry=summary['methods'][method]
        require(entry['reference']==original_metrics[method],'Original R2 reference metrics were rewritten')
        reference=source/method;run=root/'cases'/CASE/'rollouts'/method
        verify_metrics(reference,entry['reference'])
        reports[method]=verify_run(run,reference,method,entry['repair'])
        prefix=verify_prefix(reference,run)
        require(entry['prefix']==prefix,'Reported unchanged prefix differs from raw source states/actions')
        reports[method]['prefix']=prefix
        require(entry['repair_counts']==repair_counts(rows(run/'filter_actions.jsonl')),'Reported repair choice counts differ')
        require(read(run/'run_config.json')['final_freeze_snapshot_sha256']==protocol['freeze_snapshot_sha256'],
                'Repair run is not bound to the pre-run freeze')
    resets=[read(root/'cases'/CASE/'rollouts'/method/'reset_snapshot.json') for method in reversed(METHODS)]
    paired=compare_resets(*resets)
    require(summary['matched_reset'] is paired['passed'] and summary['reset_comparison']==paired,'Measured paired-reset comparison differs')
    prefixes_ok=all(r['prefix']['matched'] for r in reports.values())
    strict=prefixes_ok and paired['passed'] and all(summary['methods'][m]['repair']['insertion_with_retained_grip_and_zero_measured_contact'] for m in METHODS)
    require(summary['all_prefixes_matched'] is prefixes_ok and summary['strict_development_target_passed'] is strict,
            'Reported development acceptance differs from independent outcomes')
    with (root/'paired_metrics.csv').open(newline='',encoding='ascii') as stream:table=list(csv.DictReader(stream))
    require(len(table)==4 and {(r['method'],r['condition']) for r in table}=={(m,c) for m in METHODS for c in ('reference','repair')},
            'Paired metric CSV coverage differs')
    for row in table:
        for key,value in row.items():
            if key in ('method','condition'):continue
            expected_value=summary['methods'][row['method']][row['condition']][key]
            if expected_value is None:require(value=='','CSV missing metric differs')
            elif isinstance(expected_value,bool):require(value==str(expected_value),'CSV outcome boolean differs')
            elif isinstance(expected_value,(int,float)):measured.close(float(value),expected_value,'CSV '+key)
            else:require(value==str(expected_value),'CSV label differs')
    verify_plots(root)
    require(digest(root/OUTPUT_INDEX)==expected and digest(numerical_job/SOURCE_INDEX)==SOURCE_SHA,'Evidence changed while verifying')
    return {'status':'verified','verified_utc':datetime.now(timezone.utc).isoformat(),'directory':str(root),
            'files_verified':listed['files_verified'],'source_final_files_verified':5860,'source_final_snapshot_sha256':SOURCE_SHA,
            'source_closeout_snapshot_sha256':CLOSEOUT_SHA,'evaluation_role':'development_repair','held_out_test':False,
            'rollouts':2,'control_horizon':110,'source_unchanged':True,'models_changed':False,'new_training_runs':0,
            'methods':reports,'video_recorded':False,
            'scope':'Two exposed-start development rollouts; not an independent final test or hardware safety guarantee'}


def presentation_copy(root,destination):
    destination=Path(destination);require(not destination.exists(),'Presentation destination already exists');destination.mkdir(parents=True)
    for name in ('advance_repair_comparison.json','paired_metrics.csv','report_assets'):
        path=root/name
        if path.is_dir():shutil.copytree(path,destination/name)
        else:shutil.copy2(path,destination/name)
    (destination/'READ_ME_EN.txt').write_text('Classical-first ADVANCE repair: DEVELOPMENT evidence\n'
        'This exposed initial condition was already used by the original R2 final comparison. These two rollouts are not a new held-out test.\n'
        'The one change prioritizes the existing known-clear classical advance candidate during advance. Proposal and action-target models remain frozen.\n'
        'Raw force, reference geometry, native insertion and stalling are independently verified; unknown geometry remains unknown.\n'
        'Video is not generated by the numerical experiment. Any recorded-state replay must be recorded and hash-bound separately.\n',encoding='ascii')
    return str(destination.resolve())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--expected-manifest-sha256',required=True)
    parser.add_argument('--numerical-job',type=Path,default=DEFAULT_NUMERICAL);parser.add_argument('--presentation-dir',type=Path)
    args=parser.parse_args();result=verify(args.root,args.expected_manifest_sha256,args.numerical_job)
    if args.presentation_dir:result['presentation_directory']=presentation_copy(args.root,args.presentation_dir)
    print('MAC_CLASSICAL_FIRST_ADVANCE_BACKUP_OK '+json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=='__main__':main()

"""Verify the frozen post-repair final evaluation using saved-data arithmetic only.

No policy inference, tensor deserialization, training, physics, CAD or networking.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import shutil

from final_common import verify_snapshot,safe_relative,SOURCE_SHA,SOURCE_INDEX,OUTPUT_INDEX
from final_plan import validate_plan,signature,CASES,METHODS
import saved_measurement_checks as measured
import verify_action_target_horizon as horizon
import verify_action_target_final as original
import verify_advance_repair as advance
import verify_cfm_closed_loop as cfm

VERSION='classical_first_advance_final_v1'
REPAIR_SHA='c70ced7dc1489dc426a4c70294de34a3f51eb3b873accab5fecaf88aa55b3b48'
REPAIR_INDEX='classical_first_advance_files.sha256'
PLAN_SHA='121adb15602fc4801749ee020def299cb2f46814fca97b1edcf30ed5bae53d8d'
DEFAULT_NUMERICAL=advance.DEFAULT_NUMERICAL
DEFAULT_REPAIR=Path('/Users/arshwu/Desktop/11785/kinova-final-evidence-2026-11-27/runtime-classical-first-advance/evidence-copy.Ukfmt8/classical-first-advance.q7xg5niq')
require,digest,read,rows=measured.require,measured.digest,measured.read,measured.rows


def bind_selection(root,name,original_files):
    selection=read(root/name)
    require(set(selection['files_sha256'])==set(selection['copied_relative_paths']),'Copied source selection coverage differs')
    for relative,sha in selection['files_sha256'].items():
        safe_relative(relative);copied=selection['copied_relative_paths'][relative];safe_relative(copied)
        require(original_files.get(relative)==sha and digest(root/copied)==sha,'Copied frozen source differs: '+relative)
    return selection


def verify_plan_sources(root,numerical_job):
    plan=read(root/'final_test_plan.json');conditions=validate_plan(plan)
    require(digest(root/'final_test_plan.json')==PLAN_SHA,'The predeclared two-start plan changed')
    old=read(numerical_job/'final_test_plan.json')
    require(digest(numerical_job/'final_test_plan.json')==plan['source_R2_plan_sha256'],'Historical plan anchor differs')
    historic={signature(c) for c in old['historical_reset_conditions']+old['conditions']}
    nominal=(tuple(plan['nominal_mount_pose']),(0.,0.,0.),(0.,0.,0.))
    require({signature(c) for c in plan['historical_reset_conditions']}==historic|{nominal},
            'Frozen novelty exclusions do not bind all historical conditions and nominal')
    return plan,conditions


def verify_run(root,case,method,metric,protocol,old_config):
    run=root/'cases'/case/'rollouts'/method;config=read(run/'run_config.json')
    proposer,variant=original.role(method);filtered=variant!='none';learned=variant=='learned'
    require(config['primary_method']==config['controller']==method and config['proposal_policy']==config['proposer']==proposer
            and config['control_horizon']==110 and config['final_method_version']==VERSION,'Final run method identity differs')
    require(config['evaluation_role']=='independent_final_test' and config['held_out_test'] is True
            and config['independent_final_test'] is True and config['test_case_reused_for_development'] is False,
            'New final trial has inherited a development or exposed-case label')
    condition=protocol['conditions'][case]
    require(config['training_condition']==condition and config['reset_mode']=='explicit_mount_pose'
            and config['reset_override_options']=={'mount_pose':condition['mount_pose']},'Final reset does not bind the predeclared condition')
    require(config['final_freeze_snapshot_sha256']==protocol['freeze_snapshot_sha256']
            and config['accepted_repair_snapshot_sha256']==REPAIR_SHA
            and config['source_R2_final_snapshot_sha256']==SOURCE_SHA,'Run is not bound to frozen accepted sources')
    require(measured.numeric_equal(config['runtime_fixture_world_p_qwxyz'],protocol['fixtures'][case],1e-6),
            'New case runtime fixture differs from its frozen calibration record')
    snapshot=read(run/'reset_snapshot.json')
    require(snapshot['training_condition']==condition
            and measured.numeric_equal(snapshot['seated_pose_p_qwxyz'],config['runtime_fixture_world_p_qwxyz'],1e-6),
            'Measured reset/fixture does not bind the declared new condition')
    require(config['actor_input_mode']=='native_TCP' and config['runtime_filter_active'] is filtered
            and config['learned_component_used_for_control'] is learned
            and config['accepted_advance_arbitration_enabled'] is filtered,'Proposal/filter/learning branch activation differs')
    for key in ('privileged_wheel_pose_used','extra_actor_observations','runtime_decision_ground_truth_access',
                'native_success_used_for_control_or_stopping','actual_wheel_pose_used_for_control','contact_force_used_for_control'):
        require(config[key] is False,'Final method used undeclared execution information: '+key)
    for key in ('effective_env_kwargs','live_semantics','seeds','sim_freq','control_freq','asset_sha256','proposal_checkpoint_sha256'):
        require(config[key]==old_config[key],'Frozen environment or proposal source changed: '+key)
    require(config['proposal_checkpoint_sha256']==(cfm.PPO_SHA if proposer=='PPO' else cfm.CFM_SHA),'Proposal checkpoint identity differs')
    if filtered:
        for key in ('training_mean_pose_sha256','fixed_grasp_tcp_p_qwxyz','runtime_filter_config','progress_guard_spec','terminal_hold_spec'):
            require(config[key]==old_config[key],'Frozen filtered configuration changed: '+key)
        require(config['repair_spec']==protocol['repair_spec'],'Classical/learned arbitration does not use the same accepted specification')
    if learned:
        require(config['learned_component_checkpoint_sha256']==original.COMPONENT_SHA
                and config['learned_component_training_dataset_sha256']==original.DATASET_SHA
                and config['learned_component_selected_epoch']==520 and config['learned_neural_input_dimension']==84
                and config['learned_current_proposal_in_neural_input'] is False,'Frozen action target source/interface differs')
    meta=read(run/'final_reset_metadata.json')
    require(meta['control']==meta['physics_samples']==0 and meta['evaluation_role']=='independent_final_test'
            and meta['held_out_test'] is True and meta['test_case']==case and meta['final_trial_method']==method,
            'Final role/reset metadata was not bound before the first control')
    manifest=read(run/'repair_sources/final_wrapper_source_manifest.json')
    require(manifest['repair_version']==advance.CONTROLLER_VERSION and manifest['execution_version']==VERSION
            and manifest['accepted_repair_snapshot_sha256']==REPAIR_SHA,'Final executed wrapper/factory identity differs')
    for item in manifest['sources']:
        name=item['path'];safe_relative(name)
        require(digest(run/'repair_sources'/name)==item['sha256']==digest(root/'sources'/name),
                'Per-run wrapper source differs from its frozen package')
    saved,raw,calculated=advance.verify_metrics(run,metric)
    actions,actors,trace,controls=(rows(run/name) for name in ('filter_actions.jsonl','actor_inputs.jsonl','action_state_trace.jsonl','measurements/evaluation/controls.jsonl'))
    if proposer=='PPO':binding=horizon.verify_ppo_execution(saved,actions,actors,trace,controls,config)
    else:binding=horizon.verify_actor_execution(saved,actions,actors,rows(run/'cfm_actor_inputs.jsonl'),trace,controls,method)
    bridge=read(run/'runtime_bridge_summary.json')
    targets=rows(run/'learned_action_targets.jsonl') if (run/'learned_action_targets.jsonl').exists() else []
    component=original.verify_mode(actions,targets,method,bridge)
    require(bridge['learned_action_target_evaluations']==(110 if learned else 0),'Learned target evaluation count differs')
    if filtered:
        arbitration=advance.verify_arbitration(actions);terminal=horizon.verify_terminal_log(actions,config)
        for action in actions:
            estimate=action['runtime_grasp_estimate']
            require(estimate['grasp_p_qwxyz']==cfm.MEAN7 and estimate['estimator_kind']=='training_mean'
                    and estimate['pose_model_used_for_control'] is False and estimate['ground_truth_used_for_estimation'] is False
                    and estimate['pose_features84']==action['runtime_features_90'][:84],'Fixed calibration or causal history differs')
            selected=action['selected_check']
            if selected.get('passed') is True:
                require(selected.get('geometry_status',selected.get('status'))=='clear' and selected.get('unknown_geometry_states',0)==0,
                        'Executed filtered choice lacks a known-clear recorded final check')
            else:
                require(action['fallback_not_guaranteed_safe'] is True and all(abs(v)<=1e-12 for v in action['executed_arm']),
                        'Unresolved choice lacks an explicit stationary fallback')
    else:
        require(all(a['decision']=='unfiltered' and not a.get('repair_arbitration') for a in actions),'Unfiltered method used the accepted arbitration')
        arbitration={'classical_priority_controls':[],'learned_candidate_controls':[]}
        terminal={'terminal_entry_control':None,'terminal_controls':[]}
    summary=read(run/'evaluation_summary.json')
    require(summary['status']=='complete' and summary['verification']['passed'] is True and not summary['errors']
            and summary['controls_completed']==110 and summary['physics_samples']==1100 and summary['completed_episodes']==1,
            'Final trial stopped early or did not finish cleanly')
    measured.close(metric['changed_arm_controls'],binding['changed_arm_controls'],'Changed arm count')
    measured.close(metric['terminal_entry_control'],terminal['terminal_entry_control'],'Terminal entry')
    measured.close(metric['terminal_hold_controls'],len(terminal['terminal_controls']),'Terminal count')
    return {'measurements':calculated,'target_evaluations':component['target_evaluations'],
            'arbitration':arbitration,'actual_runtime_inputs_and_execution_bound':True,'control_horizon':110}


def initial_vector(run):
    reset=read(Path(run)/'reset_snapshot.json')
    return [float(v) for key in ('wheel_pose_p_qwxyz','hub_pose_p_qwxyz','leg_pose_p_qwxyz') for v in reset['actor_states'][key]]


def verify_initial_novelty(root,numerical_job):
    starts={case:initial_vector(root/'cases'/case/'rollouts/PPO_only') for case in CASES}
    require(not measured.numeric_equal(starts[CASES[0]],starts[CASES[1]],2e-6),'Two new realized initial states are identical')
    historical={p.parent.parent.parent.name:initial_vector(p.parent) for p in (numerical_job/'cases').glob('*/rollouts/PPO_only/reset_snapshot.json')}
    require(len(historical)==4,'Expected four original R2 realized initial states')
    for case,state in starts.items():
        require(not any(measured.numeric_equal(state,old,2e-6) for old in historical.values()),'New actual initial state duplicates an exposed R2 start: '+case)
    return {'new_actual_initial_states_distinct':True,'original_R2_actual_initial_states_compared':4,
            'new_actual_states_differ_from_exposed_R2':True,'historical_parameter_tuples_excluded':19}


def verify_plot_exports(root,summary):
    folder=root/'report_assets';manifest=read(folder/'plot_manifest.json')
    require(manifest['evaluation_role']=='independent_final_test' and manifest['held_out_test'] is True
            and manifest['control_rows']==1332 and manifest['physics_rows_including_initial_states']==13212,
            'Final plot/table scope or sample coverage differs')
    for name,sha in manifest['source_inputs_sha256'].items():safe_relative(name);require(digest(root/name)==sha,'Plot input differs')
    stems=('frozen_final_outcomes','frozen_final_insertion_progress','frozen_final_contact_force','frozen_final_learning_and_choices')
    expected={s+ext for s in stems for ext in ('.png','.pdf')}|{'control_metrics.csv','physics_metrics.csv'}
    require({p['path'] for p in manifest['products']}==expected,'Expected four figure pairs and two numerical tables')
    for item in manifest['products']:
        safe_relative(item['path']);path=folder/item['path'];require(digest(path)==item['sha256'],'Final plot/table hash differs')
        if path.suffix in ('.png','.pdf'):
            head=path.read_bytes()[:24]
            require(head[:8]==b'\x89PNG\r\n\x1a\n' if path.suffix=='.png' else head.startswith(b'%PDF-'),'Invalid exported final figure')
    with (folder/'control_metrics.csv').open(newline='',encoding='ascii') as stream:table=list(csv.DictReader(stream))
    with (folder/'physics_metrics.csv').open(newline='',encoding='ascii') as stream:physics=list(csv.DictReader(stream))
    require(len(table)==1332 and len(physics)==13212,'Exported final table row counts differ')
    for case in CASES:
        for method in METHODS:
            run=root/'cases'/case/'rollouts'/method;saved=advance.frames(run);raw=horizon.physics_rows(run);geometry=rows(run/'reference_geometry.jsonl')
            control=[r for r in table if r['case']==case and r['method']==method];raw_table=[r for r in physics if r['case']==case and r['method']==method]
            require([int(r['control']) for r in control]==list(range(111)) and [int(r['physics_sample']) for r in raw_table]==list(range(1101)),
                    'Exported numerical identity/order differs')
            for r,f in zip(control,saved):
                measured.close(float(r['worst_depth_mm']),f['worst_depth_mm'],'Exported depth')
                measured.close(float(r['worst_lateral_mm']),f['worst_align_dist_mm'],'Exported lateral')
                require(r['native_success']==str(f['native_success']) and r['is_grasped']==str(f['is_grasped']),'Exported task state differs')
            for k,(r,g) in enumerate(zip(raw_table,geometry)):
                require(r['geometry_valid']==str(g['geometry_valid']),'Exported geometry status differs')
                value=g['reference_total_wheel_hub_overlap_mm3']
                if value is None:require(r['reference_overlap_mm3']=='','Unknown geometry was replaced by a numeric value')
                else:measured.close(float(r['reference_overlap_mm3']),value,'Exported overlap')
                if k==0:require(r['force_recorded']=='False' and r['hub_net_force_N']==r['leg_net_force_N']=='','Initial unsampled force was invented')
                else:
                    require(r['force_recorded']=='True','Recorded force was marked missing')
                    for key,sl in (('hub_net_force_N',slice(21,24)),('leg_net_force_N',slice(24,27))):
                        measured.close(float(r[key]),math.sqrt(sum(v*v for v in raw[k-1][sl])),'Exported force norm')


def verify(root,expected,numerical_job=DEFAULT_NUMERICAL,repair_job=DEFAULT_REPAIR):
    root,numerical_job,repair_job=(Path(p).resolve() for p in (root,numerical_job,repair_job))
    output=verify_snapshot(root,OUTPUT_INDEX,expected)
    original_files=verify_snapshot(numerical_job,SOURCE_INDEX,SOURCE_SHA,5860)['files_sha256']
    repaired=verify_snapshot(repair_job,REPAIR_INDEX,REPAIR_SHA,3184)['files_sha256']
    require(digest(root/'source_final_files.sha256')==SOURCE_SHA and digest(root/'source_accepted_repair_files.sha256')==REPAIR_SHA,
            'Copied accepted source indexes differ')
    selection=bind_selection(root,'source_selection.json',repaired)
    require(selection['source_final_snapshot_sha256']==SOURCE_SHA and selection['source_repair_snapshot_sha256']==REPAIR_SHA,'Selected accepted source identity differs')
    bind_selection(root,'source_R2_selection.json',original_files)
    require(read(repair_job/'advance_repair_comparison.json')['strict_development_target_passed'] is True,'Accepted repair outcome is not the verified development target')
    plan,conditions=verify_plan_sources(root,numerical_job)
    summary=read(root/'frozen_final_comparison.json');protocol=read(root/'protocol.json')
    require(summary['status']=='complete' and summary['method_version']==VERSION
            and summary['evaluation_role']=='independent_final_test' and summary['held_out_test'] is True
            and summary['source_repair_snapshot_sha256']==REPAIR_SHA and summary['source_final_snapshot_sha256']==SOURCE_SHA
            and summary['completed_rollouts']==summary['planned_rollouts']==12 and set(summary['cases'])==set(CASES)
            and summary['control_horizon']==110 and summary['initial_condition_families']==2
            and summary['final_test_plan_sha256']==PLAN_SHA,
            'Final evaluation identity or coverage differs')
    require(summary['models_changed'] is False and summary['new_training_runs']==0
            and summary['source_unchanged'] is True and summary['video_generated'] is False,'Frozen final scope changed')
    require(protocol['conditions']==conditions and protocol['control_horizon']==110
            and protocol['final_method_version']==VERSION and protocol['accepted_repair_snapshot_sha256']==REPAIR_SHA
            and protocol['source_final_snapshot_sha256']==SOURCE_SHA and protocol['final_test_plan_sha256']==PLAN_SHA
            and protocol['shared_filtered_arbitration'] is True,'Executed final protocol differs from the predeclared plan')
    require(summary['freeze_snapshot_sha256']==protocol['freeze_snapshot_sha256'],'Summary freeze anchor differs')
    verify_freeze(root,protocol,plan,repair_job)
    reports={};all_noise=True;all_resets=True
    for case in CASES:
        data=summary['cases'][case]
        require(data['condition']==conditions[case] and set(data['methods'])==set(METHODS),'Final case condition or six-method matrix differs')
        baseline=root/'cases'/case/'rollouts/PPO_only';baseline_reset=read(baseline/'reset_snapshot.json')
        reports[case]={}
        reset_comparisons={}
        for method in METHODS:
            run=root/'cases'/case/'rollouts'/method
            reset_comparisons[method]=advance.compare_resets(baseline_reset,read(run/'reset_snapshot.json'))
            old=read(numerical_job/'cases/fresh_combined_1/rollouts'/method/'run_config.json')
            reports[case][method]=verify_run(root,case,method,data['methods'][method],protocol,old)
        paired=all(r['passed'] for r in reset_comparisons.values());all_resets &= paired
        require(data['matched_reset'] is paired and data['reset_comparisons']==reset_comparisons,'Six-way measured reset pairing differs')
        cfms=[root/'cases'/case/'rollouts'/m for m in METHODS if m.startswith('CFM')]
        for run in cfms:
            advance.verify_noise(cfms[0],run)
            advance.verify_noise(repair_job/'cases/fresh_combined_1/rollouts/CFM_learned_filter',run)
        require(data['CFM_sampling_noise_matched'] is True,'CFM common-noise declaration differs')
    aggregate=original.aggregate_metrics(summary['cases'])
    require(summary['aggregates_by_method']==aggregate,'Final aggregate outcomes differ from independent trial arithmetic')
    learned_ok=all(original.metric_acceptance(summary['cases'][c]['methods'][m])[2] for c in CASES for m in METHODS if '_learned_' in m)
    require(summary['learned_empirical_target_passed'] is learned_ok and summary['shared_filtered_arbitration'] is True
            and summary['physics_changed'] is False and summary['failures_preserved'] is True
            and summary['force_damage_limit_N'] is None,'Final learned acceptance or shared-arbitration claim differs')
    novelty=verify_initial_novelty(root,numerical_job)
    require(summary['all_paired_resets_passed'] is all_resets and summary['all_initial_conditions_distinct'] is True
            and summary['all_runtime_input_checks_passed'] is True and summary['CFM_common_noise_schedule_matched'] is all_noise,
            'Final pairing/input/novelty summary differs')
    verify_plot_exports(root,summary)
    with (root/'paired_metrics.csv').open(newline='',encoding='ascii') as stream:paired_table=list(csv.DictReader(stream))
    require(len(paired_table)==12 and {(r['case'],r['method']) for r in paired_table}=={(c,m) for c in CASES for m in METHODS},
            'Final paired CSV identity/coverage differs')
    for row in paired_table:
        for key,value in row.items():
            if key in ('case','method'):continue
            expected_value=summary['cases'][row['case']]['methods'][row['method']][key]
            if expected_value is None:require(value=='','Final CSV invented a missing value')
            elif isinstance(expected_value,bool):require(value==str(expected_value),'Final CSV outcome differs')
            else:measured.close(float(value),expected_value,'Final CSV '+key)
    require(digest(root/OUTPUT_INDEX)==expected,'Final evidence changed during verification')
    return {'status':'verified','verified_utc':datetime.now(timezone.utc).isoformat(),'directory':str(root),
            'files_verified':output['files_verified'],'source_R2_files_verified':5860,'accepted_repair_files_verified':3184,
            'evaluation_role':'independent_final_test','held_out_test':True,'independent_initial_condition_families':2,
            'rollouts':12,'controls_per_rollout':110,'learned_model_evaluations_per_learned_rollout':110,
            'learned_model_evaluations_per_classical_or_unfiltered_rollout':0,'aggregates_by_method':aggregate,
            'initial_state_novelty':novelty,'runtime_inputs_and_executed_actions_independently_bound':True,
            'new_training_runs':0,'models_changed':False,'video_recorded':False,
            'scope':'Two predeclared new simulation starts;12 paired configurations, not12 independent initial states or a formal/hardware safety guarantee'}


def verify_freeze(root,protocol,plan,repair_job):
    """Bind concrete frozen copies to accepted source bytes before interpreting results."""
    freeze=root/'frozen_method'
    verify_snapshot(freeze,'freeze_files.sha256',protocol['freeze_snapshot_sha256'])
    require(digest(freeze/'final_test_plan.json')==PLAN_SHA,'Frozen final plan differs from the predeclared copy')
    for name,sha in (('PPO.pt',cfm.PPO_SHA),('CFM.pt',cfm.CFM_SHA),('action_target.pt',original.COMPONENT_SHA)):
        require(digest(freeze/'models'/name)==sha,'Pre-run frozen checkpoint bytes differ: '+name)
    require(digest(root/'sources/classical_first_advance.py')==digest(repair_job/'sources/classical_first_advance.py'),
            'Classical-first arbitration factory changed after acceptance')
    for name in ('classical_first_advance.py','run_frozen_final_case.py'):
        require(digest(freeze/'sources'/name)==digest(root/'sources'/name),'Final executed wrapper differs from its pre-run freeze')
    template=read(freeze/'protocol_template.json')
    require(template['control_horizon']==110 and template['fixtures']=={} and template['new_training_runs']==0,
            'Pre-run freeze template contains outcomes, changed budget or training')
    record=read(freeze/'method_freeze.json')
    require(record['method_version']==VERSION and record['source_final_snapshot_sha256']==SOURCE_SHA
            and record['accepted_repair_snapshot_sha256']==REPAIR_SHA and record['plan_sha256']==PLAN_SHA
            and record['planned_rollouts']==12 and record['planned_initial_condition_families']==2
            and record['frozen_before_final_rollouts'] is True and record['new_outcomes_observed'] is False
            and record['models_changed'] is False and record['new_training_runs']==0
            and record['shared_filtered_arbitration'] is True,'Pre-run final freeze declaration differs')
    for sub in ('calibration','normalization'):
        for source in (root/'source_frozen_method'/sub).rglob('*'):
            if source.is_file():require(digest(freeze/sub/source.relative_to(root/'source_frozen_method'/sub))==digest(source),
                                       'Frozen normalization/calibration changed after repair acceptance')


def presentation_copy(root,destination):
    destination=Path(destination);require(not destination.exists(),'Presentation destination already exists');destination.mkdir(parents=True)
    for name in ('frozen_final_comparison.json','final_test_plan.json','paired_metrics.csv','report_assets'):
        path=root/name
        if path.is_dir():shutil.copytree(path,destination/name)
        else:shutil.copy2(path,destination/name)
    (destination/'READ_ME_EN.txt').write_text('Frozen post-repair final evaluation\n'
        'Two new initial-condition families, six paired configurations each,110 controls per rollout. Classical and learned filters share accepted ADVANCE arbitration.\n'
        'Native insertion, complete known sampled geometry, retained grip, force and stalling remain separate measured quantities. Unknown geometry is not zero.\n'
        'The learned target is removed from the classical baseline; proposal policies, geometry checks, calibration and control budget are frozen.\n'
        'No robot-motion video is generated by numerical or plotting scripts. Record hash-bound saved-state replay separately.\n'
        'These finite simulation results are not a formal or hardware damage-safety guarantee.\n',encoding='ascii')
    return str(destination.resolve())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--expected-manifest-sha256',required=True)
    parser.add_argument('--numerical-job',type=Path,default=DEFAULT_NUMERICAL);parser.add_argument('--repair-job',type=Path,default=DEFAULT_REPAIR);parser.add_argument('--presentation-dir',type=Path)
    args=parser.parse_args();result=verify(args.root,args.expected_manifest_sha256,args.numerical_job,args.repair_job)
    if args.presentation_dir:result['presentation_directory']=presentation_copy(args.root,args.presentation_dir)
    print('MAC_CLASSICAL_FIRST_FINAL_BACKUP_OK '+json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=='__main__':main()

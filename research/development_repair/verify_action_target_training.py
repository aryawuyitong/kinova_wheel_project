#!/usr/bin/env python3
"""Verify offline action-target evidence with the Python standard library only.

No tensor, neural inference, training, simulator or CAD engine is started.
Saved fit metrics do not demonstrate closed-loop insertion or a safety guarantee.
"""
from __future__ import annotations
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import struct
import zipfile

TEACHER_SHA='236b13da6072a77b163e6081dac67b28b732d8094c84c0c79f68c1e7d6f85524'
FAR_SHA='a48133b7afee7a3358b14c6f298a4483689ff15179a383aa3ca5b2f2b57e0551'
FAMILIES={'train':{'train_diagonal_neg','train_diagonal_pos','train_y_neg'},
          'validation':{'val_combined_neg','val_combined_pos'}}
INDEX='action_target_training_job_files.sha256'


def require(condition,message):
    if not condition:raise ValueError(message)


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):value.update(block)
    return value.hexdigest()


def read(path):
    def invalid(value):raise ValueError('Nonfinite JSON constant: '+value)
    return json.loads(Path(path).read_text(encoding='ascii'),parse_constant=invalid)


def rows(path):
    def invalid(value):raise ValueError('Nonfinite JSON constant: '+value)
    return [json.loads(line,parse_constant=invalid) for line in Path(path).read_text(encoding='ascii').splitlines() if line.strip()]


def declarations(path):
    result={}
    for line in Path(path).read_text(encoding='ascii').splitlines():
        sha,name=line.split('  ',1);relative=PurePosixPath(name)
        require(len(sha)==64 and all(c in '0123456789abcdef' for c in sha)
            and name and name not in result and not relative.is_absolute() and '..' not in relative.parts
            and relative.as_posix()==name and '\\' not in name,'Unsafe or duplicate snapshot entry')
        result[name]=sha
    require(result,'Empty evidence snapshot');return result


def verify_index(root,name,expected):
    root=Path(root).absolute();require(root.is_dir() and not root.is_symlink(),'Invalid evidence directory')
    root=root.resolve();require(digest(root/name)==expected,'Evidence index anchor differs: '+name)
    listed=declarations(root/name);actual=set()
    for path in root.rglob('*'):
        require(not path.is_symlink(),'Symlink in evidence')
        if path.is_file():actual.add(path.relative_to(root).as_posix())
    require(actual==set(listed)|{name},'Evidence index coverage differs: '+name)
    for relative,sha in listed.items():require(digest(root/relative)==sha,'Changed evidence file: '+relative)
    return len(listed)


def close(actual,expected,label,atol=1e-9,rtol=1e-7):
    require(type(actual) in (int,float) and math.isfinite(float(actual))
        and math.isclose(float(actual),float(expected),abs_tol=atol,rel_tol=rtol),'Recomputed value differs: '+label)


def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]


def numeric_rows_from_npz(path,key,count,columns):
    with zipfile.ZipFile(path) as archive:raw=archive.read(key+'.npy')
    stream=io.BytesIO(raw);require(stream.read(6)==b'\x93NUMPY','Invalid NPZ numeric array')
    version=stream.read(2);require(version in (b'\x01\x00',b'\x02\x00',b'\x03\x00'),'Unsupported NPY version')
    width=2 if version[0]==1 else 4
    header_size=struct.unpack('<H' if width==2 else '<I',stream.read(width))[0]
    require(0<header_size<=100000,'Invalid numeric NPY header size')
    header=ast.literal_eval(stream.read(header_size).decode('utf8' if version[0]==3 else 'latin1'))
    require(header['shape']==(count,columns) and header['fortran_order'] is False
        and header['descr'] in ('<f4','<f8'),'Numeric dataset shape/order/dtype differs')
    data=stream.read();size,code=(4,'f') if header['descr']=='<f4' else (8,'d')
    require(len(data)==count*columns*size,'Truncated numeric dataset array')
    values=struct.unpack('<'+str(count*columns)+code,data)
    require(all(math.isfinite(x) for x in values),'Nonfinite numeric dataset value')
    return [list(values[i:i+columns]) for i in range(0,len(values),columns)]


def verify_bound_subset(folder,index_name,expected_sha,files):
    folder=Path(folder);require(digest(folder/index_name)==expected_sha,'Copied source snapshot differs')
    declared=declarations(folder/index_name)
    for name,sha in files.items():
        if name==index_name:
            require(sha==expected_sha,'Source index identity differs');continue
        require(name in declared and digest(folder/name)==sha==declared[name],'Copied source is not bound to its original snapshot: '+name)
    return len(declared)


def verify_normalization(norm,features,identities):
    require(norm['fitted_split']=='train' and norm['source_rows']==300
        and norm['validation_rows_used']==norm['held_out_rows_used']==0
        and norm['minimum_scale']==.001 and norm['active_feature_threshold']==1e-8
        and set(norm['source_families'])==FAMILIES['train'],'Normalization fit provenance differs')
    require(all(len(norm[k])==84 for k in ('input_mean','input_scale','active_features')),'Normalization dimension differs')
    family_rows={family:[i for i,r in enumerate(identities) if r['family']==family] for family in FAMILIES['train']}
    weights=[1./(3*len(family_rows[r['family']])) for r in identities]
    for column in range(84):
        values=[r[column] for r in features]
        mean=math.fsum(w*x for w,x in zip(weights,values))
        variance=math.fsum(w*(x-mean)**2 for w,x in zip(weights,values))
        close(norm['input_mean'][column],f32(mean),'TRAIN input mean',atol=1e-7)
        close(norm['input_scale'][column],f32(max(math.sqrt(max(variance,0.)),.001)),'TRAIN input scale',atol=1e-7)
        require(type(norm['active_features'][column]) is bool
            and norm['active_features'][column] is (max(values)-min(values)>1e-8),'TRAIN active-feature mask differs')


def verify_dataset(folder):
    folder=Path(folder);index=folder/'action_target_dataset_files.sha256'
    verify_index(folder,index.name,digest(index));manifest=read(folder/'dataset_manifest.json')
    require(manifest['status']=='exported' and manifest['teacher_collection_index_sha256']==TEACHER_SHA
        and manifest['verified_teacher_source_files']==742 and manifest['input_dimension']==84
        and manifest['target_dimension']==6 and manifest['history_states']==3
        and manifest['train_rows']==300 and manifest['validation_rows']==200
        and manifest['current_proposal_used_as_model_input'] is False
        and manifest['future_or_current_executed_action_used_as_feature'] is False
        and manifest['row_random_split_allowed'] is False and manifest['held_out_rows']==0
        and manifest['failed_training_targets_included'] is False
        and manifest['failed_training_trajectories_retained_as_diagnostics']==5,
        'Action-target source, dimensions, causality or split isolation differs')
    require({k:set(v) for k,v in manifest['split_families'].items()}==FAMILIES,'Whole-family split differs')
    source=folder/'source_teacher'
    require(verify_bound_subset(source,'collection_files.sha256',TEACHER_SHA,manifest['source_files_sha256'])==742,
        'Teacher snapshot file count differs')
    with (folder/'row_index.csv').open(newline='') as stream:identities=list(csv.DictReader(stream))
    with (source/'dataset/row_index.csv').open(newline='') as stream:original_ids=list(csv.DictReader(stream))
    require(len(identities)==500,'Expected500 supervised rows, without duplicated proposer-conditioned states')
    arrays={};split_ids={}
    for split,count in (('train',300),('validation',200)):
        selected=[r for r in identities if r['split']==split]
        original=[r for r in original_ids if r['split']==split and r['teacher_eligible']=='True']
        require([int(r['row']) for r in selected]==list(range(count))
            and len(original)==count and {r['family'] for r in selected}==FAMILIES[split]
            and len({(r['case_id'],int(r['control'])) for r in selected})==count,'Dataset row coverage or family identity differs')
        x=numeric_rows_from_npz(folder/(split+'.npz'),'X',count,84)
        target=numeric_rows_from_npz(folder/(split+'.npz'),'teacher_arm',count,6)
        source_x=numeric_rows_from_npz(source/'dataset'/(split+'.npz'),'X',count,90)
        source_target=numeric_rows_from_npz(source/'dataset'/(split+'.npz'),'teacher_arm',count,6)
        require(x==[r[:84] for r in source_x] and target==source_target,'84D inputs or absolute targets differ from original742-file teacher evidence')
        require(all(json.loads(r['feature84'])==a and json.loads(r['teacher_action6'])==b
            for r,a,b in zip(selected,x,target)),'CSV/NPZ raw vectors differ')
        source_actions={case:rows(source/f'collection/cases/{case}/rollout/filter_actions.jsonl')
            for case in {r['case_id'] for r in selected}}
        for i,(row,old,label) in enumerate(zip(selected,original,target)):
            require(row['case_id']==old['case_id'] and row['family']==old['family']
                and row['control']==old['control'] and row['pre_action_frame']==old['pre_action_frame']
                and int(row['source_teacher_row'])==int(old['teacher_row'])==i
                and int(row['pre_action_frame'])==int(row['control'])-1,'Pre-action teacher row binding differs')
            raw=source_actions[row['case_id']][int(row['control'])-1]
            require(raw['control']==int(row['control']) and label==list(map(f32,raw['executed_action'][:6])),
                'Absolute label differs from the original teacher executed arm')
        require(all(abs(v)<=1.000001 for row in target for v in row),'Absolute teacher target outside normalized bounds')
        arrays[split]=(x,target);split_ids[split]=selected
    require(not FAMILIES['train']&FAMILIES['validation'],'Training and validation families overlap')
    norm=read(folder/'normalization.json');verify_normalization(norm,arrays['train'][0],split_ids['train'])
    return arrays,split_ids,manifest,norm


def prediction_metrics(prediction,target):
    require(len(prediction)==len(target)>0 and all(len(p)==len(t)==6
        and all(type(v) in (int,float) and math.isfinite(v) for v in p+t) for p,t in zip(prediction,target)),
        'Invalid six-arm saved predictions')
    errors=[p-t for a,b in zip(prediction,target) for p,t in zip(a,b)]
    return dict(mse=math.fsum(v*v for v in errors)/len(errors),mae=math.fsum(abs(v) for v in errors)/len(errors))


def action_metrics(prediction,target,identities):
    raw=prediction_metrics(prediction,target)
    clipped=[[max(-1.,min(1.,v)) for v in row] for row in prediction]
    bounded=prediction_metrics(clipped,target)
    result=dict(rows=len(target),pre_clip_arm6_mse=raw['mse'],pre_clip_arm6_mae=raw['mae'],
        post_clip_arm6_mse=bounded['mse'],post_clip_arm6_mae=bounded['mae'],
        coordinate_clip_fraction=sum(abs(v)>1. for row in prediction for v in row)/(len(target)*6),
        rows_with_any_clip=sum(any(abs(v)>1. for v in row) for row in prediction))
    by_family={}
    for family in sorted({r['family'] for r in identities}):
        indices=[i for i,r in enumerate(identities) if r['family']==family]
        a=prediction_metrics([prediction[i] for i in indices],[target[i] for i in indices])
        b=prediction_metrics([clipped[i] for i in indices],[target[i] for i in indices])
        by_family[family]=dict(rows=len(indices),pre_clip_arm6_mse=a['mse'],post_clip_arm6_mse=b['mse'])
    result.update(by_family=by_family,
        family_macro_pre_clip_arm6_mse=math.fsum(v['pre_clip_arm6_mse'] for v in by_family.values())/len(by_family),
        family_macro_post_clip_arm6_mse=math.fsum(v['post_clip_arm6_mse'] for v in by_family.values())/len(by_family))
    return result


def compare_metrics(declared,computed,label):
    require(set(declared)==set(computed),'Metric schema differs: '+label)
    for name,value in computed.items():
        if isinstance(value,dict):compare_metrics(declared[name],value,label+'/'+name)
        else:close(declared[name],value,label+'/'+name)


def verify_baseline_parameters(parameters,norm,train,identities):
    require(parameters['fitted_split']=='train' and parameters['source_rows']==300
        and parameters['validation_rows_used']==0 and parameters['ridge_lambda']==1.
        and parameters['ridge_intercept_regularized'] is False,'Baseline fit provenance differs')
    require(all(parameters[name]==norm[name] for name in ('input_mean','input_scale','active_features')),
        'Baseline normalization differs from independently verified TRAIN normalization')
    x,target=train
    family_counts=CounterLike(identities)
    weights=[1./(len(family_counts)*family_counts[r['family']]) for r in identities]
    for column in range(6):
        close(parameters['train_action_mean'][column],math.fsum(w*r[column] for w,r in zip(weights,target)),
            'TRAIN action mean')
    coefficients=parameters['standardized_linear_weights85x6']
    require(len(coefficients)==85 and all(len(row)==6 and all(type(v) in (int,float) and math.isfinite(v) for v in row)
        for row in coefficients),'Ridge coefficient shape or values differ')
    z=[standardized_features(row,norm) for row in x]
    pred=[linear_predict(row,coefficients) for row in z]
    max_gradient=0.
    for j in range(85):
        for k in range(6):
            residual=math.fsum(w*a[j]*(b[k]-t[k]) for w,a,b,t in zip(weights,z,pred,target))
            residual+=coefficients[j][k] if j<84 else 0.
            max_gradient=max(max_gradient,abs(residual))
    require(max_gradient<=1e-7,'Saved ridge coefficients do not solve the TRAIN-only weighted ridge objective')
    return dict(TRAIN_ridge_normal_equation_max_abs_residual=max_gradient)


def CounterLike(identities):
    return {family:sum(r['family']==family for r in identities) for family in {r['family'] for r in identities}}


def standardized_features(row,norm):
    return [(v-m)/s if active else 0. for v,m,s,active in
        zip(row,norm['input_mean'],norm['input_scale'],norm['active_features'])]+[1.]


def linear_predict(row,coefficients):
    return [math.fsum(v*coefficient[k] for v,coefficient in zip(row,coefficients)) for k in range(6)]


def select_checkpoint(curve):
    require([int(r['epoch']) for r in curve]==[1]+list(range(10,1001,10)),'Training evaluation coverage differs')
    require(all(math.isfinite(float(v)) for row in curve for v in row.values()),'Nonfinite learning curve')
    return min(curve,key=lambda row:(float(row['validation_pre_clip_arm6_mse']),int(row['epoch'])))


def verify_training(folder,arrays,identities,norm,dataset_folder):
    folder=Path(folder);index=folder/'training_files.sha256'
    verify_index(folder,index.name,digest(index));summary=read(folder/'summary.json')
    require(summary['status']=='complete' and summary['learner_trained'] is True
        and summary['runtime_filter_ready'] is False and summary['method_version']=='proposal_independent_action_target_v1'
        and summary['train_rows']==300 and summary['validation_rows']==200
        and set(summary['training_families'])==FAMILIES['train'] and set(summary['validation_families'])==FAMILIES['validation']
        and summary['neural_input_dimension']==84 and summary['output_dimension']==6 and summary['parameter_count']==3974
        and summary['current_proposal_in_neural_input'] is False
        and summary['validation_used_for_optimizer_updates'] is False
        and summary['normalization_fitted_split']=='train' and summary['new_physics_rollouts']==0
        and summary['held_out_rows_read']==0 and summary['video_generated'] is False
        and summary['checkpoint_reload_predictions_identical'] is True,
        'Offline target-training input, split or outcome scope differs')
    require(summary['dataset_snapshot_sha256']==digest(Path(dataset_folder)/'action_target_dataset_files.sha256')
        and summary['checkpoint_sha256']==digest(folder/'best_model.pt')
        and read(folder/'normalization.json')==norm,'Model bytes, dataset or copied normalization differs')
    recipe=read(folder/'training_config.json');config=recipe['config']
    require(config['seed']==785 and config['maximum_epochs']==summary['epochs_run']==1000
        and config['batch_size']==64 and config['learning_rate']==.001 and config['weight_decay']==.0001
        and config['optimizer']=='AdamW' and config['evaluation_interval']==10
        and config['input_dimension']==84 and config['output_dimension']==6 and config['hidden_dimensions']==[32,32]
        and config['parameter_count']==3974 and summary['optimizer_updates']==5000
        and recipe['device']=='cpu' and recipe['dataset_snapshot_sha256']==summary['dataset_snapshot_sha256']
        and recipe['dataset_files_sha256']==declarations(Path(dataset_folder)/'action_target_dataset_files.sha256'),
        'Fixed bounded training recipe differs')
    with (folder/'learning_curve.csv').open(newline='') as stream:curve=list(csv.DictReader(stream))
    chosen=select_checkpoint(curve)
    require(int(chosen['epoch'])==summary['selected_epoch'],'Selected checkpoint violates the fixed DEV selection rule')
    parameters=read(folder/'baseline_parameters.json')
    baseline_check=verify_baseline_parameters(parameters,norm,arrays['train'],identities['train'])
    report={}
    initial=read(folder/'initial_metrics.json')
    for split,(features,target) in arrays.items():
        zero_metrics=action_metrics([[0.]*6 for _ in target],target,identities[split])
        compare_metrics(initial[split],zero_metrics,split+'/zero_initialized_model')
        predictions=rows(folder/f'predictions_{split}.jsonl')
        require([p['row'] for p in predictions]==list(range(len(features)))
            and all(p['split']==split for p in predictions),'Offline prediction coverage differs')
        for p,row,x,y in zip(predictions,identities[split],features,target):
            require(p['feature84']==x and p['teacher_action6']==y
                and p['case']==row['case_id'] and p['family']==row['family']
                and p['control']==int(row['control']) and p['pre_action_frame']==int(row['pre_action_frame']),
                'Saved predictions are not bound to their source feature/label rows')
            require(p['action_clipped']==[max(-1.,min(1.,v)) for v in p['action_pre_clip']],
                'Absolute target clipping differs')
            for name in ('train_action_mean','train_ridge_linear'):
                expected=parameters['train_action_mean'] if name=='train_action_mean' else linear_predict(standardized_features(x,norm),parameters['standardized_linear_weights85x6'])
                require(len(p['baselines'][name])==6,'Baseline prediction dimension differs')
                for a,b in zip(p['baselines'][name],expected):close(a,b,'TRAIN-only baseline prediction',atol=1e-9,rtol=1e-8)
        computed=action_metrics([p['action_pre_clip'] for p in predictions],target,identities[split])
        compare_metrics(summary['selected_model_metrics'][split],computed,split+'/selected_model')
        baseline_results={}
        for name in ('train_action_mean','train_ridge_linear'):
            result=action_metrics([p['baselines'][name] for p in predictions],target,identities[split])
            compare_metrics(summary['baselines'][split][name],result,split+'/'+name);baseline_results[name]=result
        report[split]=dict(action_target=computed,baselines=baseline_results,zero_initialized_model=zero_metrics)
    close(float(chosen['validation_pre_clip_arm6_mse']),report['validation']['action_target']['family_macro_pre_clip_arm6_mse'],
        'Selected DEV prediction score')
    close(float(chosen['train_pre_clip_arm6_mse']),report['train']['action_target']['family_macro_pre_clip_arm6_mse'],
        'Selected TRAIN prediction score')
    require(read(folder/'baseline_results.json')==summary['baselines'],'Saved baseline result table differs')
    return summary,report,baseline_check


def verify(root,expected_manifest_sha256):
    root=Path(root).absolute();count=verify_index(root,INDEX,expected_manifest_sha256);root=root.resolve()
    status=read(root/'job_status.json');summary=read(root/'action_target_training_job_summary.json')
    require(status['status']=='complete' and status['stages_completed']==['export','training']
        and summary['status']=='offline_action_target_training_complete'
        and summary['training_status']=='complete' and summary['source_far_guard_snapshot_sha256']==FAR_SHA
        and summary['teacher_collection_index_sha256']==TEACHER_SHA
        and summary['neural_input_dimension']==84 and summary['wrapper_feature_dimension']==90
        and summary['arm_target_dimension']==6 and summary['train_rows']==300 and summary['validation_rows']==200
        and summary['training_families']==3 and summary['validation_families']==2
        and summary['current_proposal_used_as_neural_input'] is False
        and summary['new_component_closed_loop_validated'] is False
        and summary['existing_PPO_or_CFM_retrained'] is False
        and summary['old_successful_PPO_reference_unchanged'] is True
        and summary['source_far_guard_used_for_fit'] is False
        and summary['new_physics_rollouts']==summary['reserved_test_rollouts_executed']==0
        and summary['video_generated'] is False,'Training job completion or bounded offline scope differs')
    reference=root/'source_far_guard';binding=read(reference/'source_binding.json')
    require(binding['source_index_sha256']==FAR_SHA and binding['remote_source_files_verified']==1271
        and binding['used_for_training_or_normalization'] is False,'Historical reference was misclassified as fit data')
    require(verify_bound_subset(reference,'far_progress_guard_files.sha256',FAR_SHA,binding['copied_files_sha256'])==1271,
        'Historical reference index count differs')
    historical=read(reference/'far_progress_guard_comparison.json')
    for case in ('val_combined_neg','val_combined_pos'):
        require(historical['cases'][case]['methods']['PPO_far_guard']['native_success_at_end'] is True
            and historical['cases'][case]['methods']['CFM_far_guard']['native_success_at_end'] is False,
            'Bound prior development outcomes differ')
    arrays,identities,dataset,norm=verify_dataset(root/'dataset')
    require(summary['dataset_index_sha256']==digest(root/'dataset/action_target_dataset_files.sha256')
        and summary['training_index_sha256']==digest(root/'training/training_files.sha256')
        and summary['training_summary_sha256']==digest(root/'training/summary.json'),'Nested dataset/training identities differ')
    training,metrics,baseline=verify_training(root/'training',arrays,identities,norm,root/'dataset')
    for name in ('target_model.py','train_action_target.py'):
        require(digest(root/'training/sources'/name)==digest(root/'sources'/name),'Training source code differs from the staged reviewed code: '+name)
    return dict(status='verified',verified_utc=datetime.now(timezone.utc).isoformat(),directory=str(root),
        snapshot_sha256=expected_manifest_sha256,files_verified=count,
        teacher_source_index_sha256=TEACHER_SHA,teacher_source_index_entries=742,
        eligible_teacher_families=dict(train=3,validation=2),train_rows=300,validation_rows=200,
        distinct_supervised_pre_action_rows=500,duplicated_proposer_conditioned_rows=0,
        feature_dimension=84,target_dimension=6,neural_current_proposal_input=False,train_only_normalization_verified=True,
        original_absolute_teacher_labels_independently_bound=True,
        selected_epoch=training['selected_epoch'],epochs_run=training['epochs_run'],optimizer_updates=training['optimizer_updates'],
        checkpoint_sha256=training['checkpoint_sha256'],parameter_count=3974,
        saved_prediction_metrics_independently_recomputed=metrics,baseline_fit_checks=baseline,
        historical_far_guard_index_sha256=FAR_SHA,historical_remote_source_index_entries=1271,
        copied_historical_reference_components_independently_bound=len(binding['copied_files_sha256']),
        existing_PPO_and_CFM_retrained=False,new_neural_component_trained=True,
        new_physics_rollouts=0,reserved_initial_states_read=False,video_generated=False,runtime_filter_ready=False,
        tensor_state_deserialized_by_verifier=False,neural_inference_started_by_verifier=False,
        scope='Byte integrity, original teacher source labels, split/normalization, TRAIN-only baseline fit and saved prediction arithmetic only. Offline target fitting does not demonstrate closed-loop insertion, robustness, or a safety guarantee.')


def presentation_copy(root,output,report):
    root,output=Path(root).resolve(),Path(output).absolute()
    require(not output.exists() and not output.is_relative_to(root) and not root.is_relative_to(output),
        'Choose fresh presentation output outside source evidence')
    output.mkdir(parents=True)
    names=('action_target_training_job_summary.json','training/summary.json','training/learning_curve.csv',
        'training/baseline_results.json','training/baseline_parameters.json','training/normalization.json',
        'training/predictions_train.jsonl','training/predictions_validation.jsonl',
        'dataset/dataset_manifest.json','dataset/row_index.csv',
        'source_far_guard/far_progress_guard_comparison.json','source_far_guard/paired_metrics.csv')
    for name in names:
        target=output/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/name,target)
    (output/'PRESENTATION_README_EN.txt').write_text(
        'Offline proposal-independent action-target component: 84 causal history features map to an absolute arm6 target. '
        'Training uses 300 expert states from three TRAIN families; DEV uses 200 states from two separate families. '
        'The current proposal is excluded from the neural input. The adapter bounds the absolute target and subtracts the current proposal. '
        'Report saved action reconstruction errors against TRAIN mean and ridge baselines. These are offline metrics; '
        'this job contains no new robot motion, insertion result, video, or held-out evaluation. '
        'Historical PPO successes and CFM failures remain visible as separate source evidence.\n',encoding='ascii')
    copied={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}
    (output/'presentation_sources.json').write_text(json.dumps(dict(source_verified_directory=str(root),
        source_index_sha256=report['snapshot_sha256'],files_sha256=copied),indent=2)+'\n',encoding='ascii')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--expected-manifest-sha256',required=True)
    parser.add_argument('--presentation-dir',type=Path)
    args=parser.parse_args();report=verify(args.root,args.expected_manifest_sha256)
    if args.presentation_dir:
        presentation_copy(args.root,args.presentation_dir,report)
        report['presentation_directory']=str(args.presentation_dir)
    print('MAC_ACTION_TARGET_TRAINING_BACKUP_OK '+json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()

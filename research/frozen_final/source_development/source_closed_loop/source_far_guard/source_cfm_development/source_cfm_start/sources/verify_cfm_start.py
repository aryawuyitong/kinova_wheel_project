#!/usr/bin/env python3
"""Verify the offline CFM-start backup without NumPy, PyTorch or tensor loading."""
from __future__ import annotations
import argparse
import ast
import csv
from datetime import datetime,timezone
import io
import json
import math
from pathlib import Path
import shutil
import struct
import zipfile
from freeze_method import (ACTION_AUDIT_SHA,BASELINE_SHA,TERMINAL_SHA,PPO_SHA,
    RESIDUAL_SHA,MEAN_SHA,accepted_learned_outcomes,declarations,digest,read,require,save,verify_index)

def close(actual,expected,label,tolerance=1e-10):
    require(type(actual) in (int,float) and math.isfinite(float(actual))
        and math.isclose(float(actual),float(expected),rel_tol=tolerance,abs_tol=tolerance),
        'Recomputed value differs: '+label)

def numeric_rows_from_npz(path,key,count):
    with zipfile.ZipFile(path) as archive:raw=archive.read(key+'.npy')
    stream=io.BytesIO(raw);require(stream.read(6)==b'\x93NUMPY','Invalid NPZ numeric array')
    version=stream.read(2);require(version in (b'\x01\x00',b'\x02\x00',b'\x03\x00'),'Unsupported NPY version')
    width=2 if version[0]==1 else 4
    size=struct.unpack('<H' if width==2 else '<I',stream.read(width))[0]
    require(0<size<=100000,'Invalid numeric header size')
    header=ast.literal_eval(stream.read(size).decode('utf8' if version[0]==3 else 'latin1'))
    require(header['shape']==(count,7) and header['fortran_order'] is False
        and header['descr'] in ('<f4','<f8'),'Numeric dataset shape/order/dtype differs')
    data=stream.read();size,code=(4,'f') if header['descr']=='<f4' else (8,'d')
    require(len(data)==count*7*size,'Truncated numeric array')
    values=struct.unpack('<'+str(count*7)+code,data)
    require(all(math.isfinite(x) for x in values),'Nonfinite numeric dataset value')
    return [list(values[i:i+7]) for i in range(0,len(values),7)]

def verify_dataset(folder):
    folder=Path(folder);index=folder/'cfm_dataset_files.sha256'
    verify_index(folder,index.name,digest(index));manifest=read(folder/'dataset_manifest.json')
    require(manifest['policy_observation_dimension']==manifest['policy_action_dimension']==7
        and manifest['privileged_teacher_actor_input_used_as_policy_condition'] is False
        and manifest['current_PPO_proposal_used_as_condition'] is False
        and manifest['validation_labels_used_for_training'] is False
        and manifest['held_out_rows_read']==0 and manifest['row_random_split'] is False,
        'CFM training input or split isolation contract differs')
    require(manifest['teacher_collection_index_sha256']==
        '236b13da6072a77b163e6081dac67b28b732d8094c84c0c79f68c1e7d6f85524'
        and manifest['verified_teacher_source_files']==742,'Teacher source anchor differs')
    for name,sha in manifest['files_sha256'].items():require(digest(folder/name)==sha,'Dataset component differs')
    with (folder/'row_index.csv').open(newline='') as stream:index_rows=list(csv.DictReader(stream))
    require(len(index_rows)==500,'Expected 500 eligible source rows')
    arrays={};families={}
    for split,count,expected in [('train',300,{'train_diagonal_neg','train_diagonal_pos','train_y_neg'}),
        ('validation',200,{'val_combined_neg','val_combined_pos'})]:
        selected=[r for r in index_rows if r['split']==split]
        require([int(r['row']) for r in selected]==list(range(count)),'Dataset row identity differs')
        obs=numeric_rows_from_npz(folder/(split+'.npz'),'obs',count)
        actions=numeric_rows_from_npz(folder/(split+'.npz'),'actions',count)
        require(all(json.loads(r['observation_native_tcp7'])==o and json.loads(r['executed_wrapper_action7'])==a
            for r,o,a in zip(selected,obs,actions)),'CSV/NPZ observations or absolute actions differ')
        require(all(int(r['pre_action_frame'])==int(r['control'])-1 for r in selected),'Pre-action timing differs')
        require({r['family'] for r in selected}==expected,'Whole-family split differs')
        require(len({(r['case_id'],int(r['control'])) for r in selected})==count,'Duplicated policy supervision')
        require(all(abs(x)<=1.000001 for row in actions for x in row),'Wrapper action outside normalized bounds')
        arrays[split]=(obs,actions);families[split]=expected
    require(not families['train']&families['validation'],'Training/validation families overlap')
    norm=read(folder/'normalization.json')
    require(norm['fitted_split']=='train' and norm['source_rows']==300
        and norm['validation_rows_used']==norm['held_out_rows_used']==0,'Normalization fit provenance differs')
    for prefix,values in [('obs',arrays['train'][0]),('action',arrays['train'][1])]:
        for col in range(7):
            column=[r[col] for r in values];mean=math.fsum(column)/300
            std=math.sqrt(math.fsum((x-mean)**2 for x in column)/300)
            for suffix,value in [('mean',mean),('std',std),('scale',max(std,1e-6))]:
                close(norm[prefix+'_'+suffix][col],value,prefix+'_'+suffix,tolerance=1e-12)
    return arrays,manifest,norm

def prediction_metrics(pre,post,target):
    n=len(target);result={}
    for prefix,pred in [('pre_clip',pre),('post_clip',post)]:
        for scope,columns in [('arm6',range(6)),('full7',range(7)),('seventh',[6])]:
            errors=[pred[i][j]-target[i][j] for i in range(n) for j in columns]
            result[prefix+'_'+scope+'_mse']=math.fsum(e*e for e in errors)/len(errors)
            result[prefix+'_'+scope+'_mae']=math.fsum(abs(e) for e in errors)/len(errors)
    result.update(coordinate_clip_fraction=sum(abs(x)>1 for row in pre for x in row)/(n*7),
        arm6_coordinate_clip_fraction=sum(abs(x)>1 for row in pre for x in row[:6])/(n*6),
        rows_with_any_clip=sum(any(abs(x)>1 for x in row) for row in pre),rows=n)
    return result

def verify_training(folder,arrays,dataset_folder):
    folder=Path(folder);index=folder/'training_files.sha256'
    verify_index(folder,index.name,digest(index));summary=read(folder/'summary.json')
    require(summary['status']=='complete' and summary['source_unchanged'] is True
        and summary['learner_trained'] is True and summary['new_PPO_training'] is False
        and summary['new_closed_loop_rollouts']==summary['reserved_rollouts_executed']==summary['test_rows_used']==0
        and summary['runtime_filter_ready'] is False and summary['safety_guarantee'] is False,
        'Offline CFM scope or source integrity differs')
    require(summary['source_dataset_snapshot_sha256']==digest(Path(dataset_folder)/'cfm_dataset_files.sha256')
        and summary['train_rows']==300 and summary['validation_rows']==200
        and summary['training_families']==3 and summary['validation_families']==2,
        'Training split/source differs')
    require(digest(folder/'best_model.pt')==summary['checkpoint_sha256']
        and digest(folder/'normalization.json')==summary['normalization_sha256']
        and digest(folder/'normalization.json')==digest(Path(dataset_folder)/'normalization.json'),
        'New model or copied TRAIN normalization differs')
    require(summary['model_spec']['observation_dimension']==summary['model_spec']['action_dimension']==7
        and summary['model_spec']['time_dimension']==1 and summary['model_spec']['hidden_dimensions']==[64,64]
        and summary['model_spec']['trainable_parameters']==5639 and summary['sampling_spec']['steps']==32,
        'CFM policy architecture or sampler contract differs')
    config=read(folder/'training_config.json')
    require(config['config']['epochs']==summary['epochs_run']==1000
        and config['config']['batch_size']==64 and config['config']['seed']==785
        and summary['optimizer_steps']==5000,'The bounded single training configuration differs')
    with (folder/'learning_curve.csv').open(newline='') as stream:curve=list(csv.DictReader(stream))
    require([int(r['epoch']) for r in curve]==list(range(10,1001,10)),'Training evaluation coverage differs')
    selected=min(curve,key=lambda r:(float(r['validation_post_clip_arm6_mse']),float(r['validation_fixed_velocity_mse']),int(r['epoch'])))
    require(int(selected['epoch'])==summary['selected_epoch'],'Selected checkpoint does not match the fixed validation rule')
    with (Path(dataset_folder)/'row_index.csv').open(newline='') as stream:identities=list(csv.DictReader(stream))
    report={}
    for split,(obs,target) in arrays.items():
        prediction=[json.loads(line) for line in (folder/(split+'_predictions.jsonl')).read_text(encoding='ascii').splitlines()]
        require([r['row'] for r in prediction]==list(range(len(obs))) and all(r['split']==split for r in prediction),
            'Offline prediction coverage differs')
        require(all(r['observation']==o and r['teacher_action']==a for r,o,a in zip(prediction,obs,target)),
            'Offline prediction source conditions or labels differ')
        identity=[r for r in identities if r['split']==split]
        require(all(p['case']==r['case_id'] and p['family']==r['family']
            and p['control']==int(r['control']) and p['pre_action_frame']==int(r['pre_action_frame'])
            for p,r in zip(prediction,identity)),'Prediction trajectory identity differs')
        pre=[r['cfm_pre_clip_action'] for r in prediction];post=[r['cfm_action'] for r in prediction]
        require(all(len(a)==len(b)==7 and all(math.isfinite(x) for x in a+b) and
            b==[max(-1.,min(1.,x)) for x in a] for a,b in zip(pre,post)), 'CFM clipping or shape differs')
        recomputed=prediction_metrics(pre,post,target)
        for key,value in recomputed.items():close(summary['selected_model_metrics'][split][key],value,split+'/'+key)
        for family in sorted({r['family'] for r in prediction}):
            indices=[i for i,r in enumerate(prediction) if r['family']==family]
            values=prediction_metrics([pre[i] for i in indices],[post[i] for i in indices],[target[i] for i in indices])
            for key,value in values.items():close(summary['per_family_metrics'][split][family][key],value,split+'/'+family+'/'+key)
        baseline_metrics={}
        for name in ('train_action_mean','train_ridge_linear'):
            baseline=[r['baselines'][name] for r in prediction]
            values=prediction_metrics(baseline,[[max(-1.,min(1.,x)) for x in row] for row in baseline],target)
            for key,value in values.items():close(summary['baselines'][split][name][key],value,split+'/'+name+'/'+key)
            baseline_metrics[name]=values
        report[split]=dict(CFM=recomputed,baselines=baseline_metrics)
    return summary,report

def verify(root,expected):
    root=Path(root).resolve();listed=verify_index(root,'cfm_policy_start_files.sha256',expected)
    require(read(root/'job_status.json')['status']=='complete','CFM start did not complete')
    summary=read(root/'cfm_policy_start_summary.json');freeze=read(root/'freeze/method_freeze.json')
    require(summary['status']=='offline_CFM_start_complete' and summary['method_frozen'] is True
        and summary['existing_PPO_or_filter_retrained'] is False
        and summary['new_physics_rollouts']==summary['CFM_closed_loop_rollouts']==summary['held_out_test_rollouts_executed']==0
        and summary['CFM_insertion_success_claim'] is False and summary['runtime_filter_ready'] is False,
        'CFM start claims unsupported physical or safety outcomes')
    verify_index(root/'freeze','method_freeze_files.sha256',summary['method_freeze_index_sha256'])
    expected_sources={'terminal_trial':(TERMINAL_SHA,355),'training_mean_baseline':(BASELINE_SHA,307),'action_audit':(ACTION_AUDIT_SHA,21)}
    for key,(sha,count) in expected_sources.items():
        require(freeze['sources'][key]['index_sha256']==sha and freeze['sources'][key]['files_verified']==count,
            'Frozen evidence identity differs')
    require(summary['source_terminal_snapshot_sha256']==TERMINAL_SHA
        and summary['source_baseline_snapshot_sha256']==BASELINE_SHA
        and summary['source_action_audit_snapshot_sha256']==ACTION_AUDIT_SHA,'CFM source anchors differ')
    require(digest(root/'freeze/models/ppo_final_ckpt.pt')==freeze['ppo_checkpoint_sha256']==PPO_SHA
        and digest(root/'freeze/models/action_residual_best.pt')==freeze['action_residual_checkpoint_sha256']==RESIDUAL_SHA
        and freeze['training_mean_pose_sha256']==MEAN_SHA,'Frozen policy/filter identity differs')
    for entry in freeze['copied_files']:require(digest(root/'freeze'/entry['relative_output'])==entry['sha256'],'Frozen copy changed')
    require(digest(root/'freeze/terminal_evidence/terminal_hold_trial_files.sha256')==TERMINAL_SHA
        and digest(root/'freeze/source_indexes/training_mean_files.sha256')==BASELINE_SHA
        and digest(root/'freeze/source_indexes/action_filter_audit_files.sha256')==ACTION_AUDIT_SHA,
        'Copied original source indexes differ')
    original=declarations(root/'freeze/terminal_evidence/terminal_hold_trial_files.sha256')
    for relative,source_name in [('models/action_residual_best.pt','frozen_component/best_model.pt'),
        ('training_mean_calibration.json','training_mean_calibration.json'),
        ('runtime_calibration.json','runtime_calibration.json'),
        ('terminal_evidence/protocol.json','protocol.json'),
        ('terminal_evidence/terminal_hold_trial_comparison.json','terminal_hold_trial_comparison.json'),
        ('terminal_evidence/paired_metrics.csv','paired_metrics.csv')]:
        require(digest(root/'freeze'/relative)==original[source_name],'Frozen evidence is not bound to its original source index')
    for path in (root/'freeze/filter_sources').iterdir():
        require(path.is_file() and digest(path)==original['sources/'+path.name], 'Frozen method code differs from accepted trial')
    outcomes=accepted_learned_outcomes(read(root/'freeze/terminal_evidence/terminal_hold_trial_comparison.json'))
    require(outcomes==freeze['selected_development_outcomes'],'Frozen outcome summary differs')
    require(freeze['policy_interface']['condition_dimension']==freeze['policy_interface']['action_dimension']==7
        and freeze['new_source_rollouts_executed']==freeze['new_training_runs']==freeze['held_out_test_rollouts_executed']==0,
        'Freeze interface or execution scope differs')
    arrays,dataset,norm=verify_dataset(root/'dataset')
    require(digest(root/'dataset/cfm_dataset_files.sha256')==summary['dataset_index_sha256']
        and digest(root/'training/training_files.sha256')==summary['training_index_sha256'], 'Nested data/training anchor differs')
    require(digest(root/'training/summary.json')==summary['training_summary_sha256']
        and digest(root/'dataset/dataset_manifest.json')==summary['dataset_manifest_sha256'],
        'Stage summary hashes differ')
    training,metrics=verify_training(root/'training',arrays,root/'dataset')
    return dict(status='verified',verified_utc=datetime.now(timezone.utc).isoformat(),directory=str(root),
        snapshot_sha256=expected,files_verified=listed['files_verified'],method_frozen=True,
        remote_source_file_counts_checked_by_freezer={'terminal_trial':355,'training_mean_baseline':307,'action_audit':21},
        source_evidence_anchors_independently_bound={'terminal_trial':TERMINAL_SHA,'training_mean_baseline':BASELINE_SHA,'action_audit':ACTION_AUDIT_SHA},
        CFM_train_rows=300,CFM_validation_rows=200,training_families=3,validation_families=2,
        observation_dimension=7,action_dimension=7,TRAIN_only_normalization_independently_recomputed=True,
        offline_action_metrics_independently_recomputed=metrics,selected_epoch=training['selected_epoch'],
        checkpoint_sha256=training['checkpoint_sha256'],new_physics_rollouts=0,CFM_closed_loop_rollouts=0,
        CFM_insertion_success_claim=False,video_generated=False,runtime_filter_ready=False,
        scope='Byte/source/split/normalization and saved-prediction arithmetic verification only; tensor state is not deserialized and policy success is not evaluated')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--expected-manifest-sha256',required=True);p.add_argument('--presentation-dir',type=Path)
    args=p.parse_args();report=verify(args.root,args.expected_manifest_sha256)
    if args.presentation_dir:
        target=args.presentation_dir.absolute();require(not target.exists() and not target.is_relative_to(args.root.resolve()),'Use a fresh presentation directory')
        target.mkdir(parents=True)
        for relative in ('cfm_policy_start_summary.json','freeze/method_freeze.json','freeze/policy_interface.json',
            'dataset/dataset_manifest.json','dataset/normalization.json','training/summary.json','training/learning_curve.csv','training/baseline_results.json'):
            destination=target/relative;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(args.root/relative,destination)
        save(target/'presentation_source.json',report);report['presentation_directory']=str(target)
    print('MAC_CFM_POLICY_START_BACKUP_OK '+json.dumps(report,allow_nan=False),flush=True)

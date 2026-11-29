#!/usr/bin/env python3
"""Train one plain CFM proposal policy from immutable teacher trajectories.

Run by the user only. Training and validation use saved data, with no physics,
new PPO training, hidden wheel-state conditions, or closed-loop success claim.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path,PurePosixPath
import platform
import random
import shutil
import time

import numpy as np
import torch
from cfm_model import (ConditionalVectorField, MODEL_SPEC, SAMPLING_SPEC,
    euler_proposal, fixed_initial_noise, flow_matching_loss, require)

CONFIG=dict(version='plain_cfm_native_tcp_teacher_policy_v1',seed=785,epochs=1000,
    batch_size=64,optimizer='AdamW',learning_rate=.001,weight_decay=.0001,
    precision='float32_without_AMP_or_TF32',
    gradient_norm_clip=1.,evaluation_every_epochs=10,euler_steps=32,
    validation_action_noise_seed=100785,training_action_noise_seed=200785,
    fixed_velocity_noise_seed=300785,fixed_velocity_time_grid=[.125,.375,.625,.875],
    normalization_fit_split='train',normalization_scale_floor=.000001,
    model_selection='Lowest validation post-clip arm-6 MSE in original normalized wrapper action units; exact ties use fixed validation velocity MSE, then earliest epoch',
    minimum_selected_epoch=10,hyperparameter_search=False,closed_loop_selection=False,
    baseline_ridge_penalty=.001)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='ascii')


def read(path):
    return json.loads(Path(path).read_text(encoding='ascii'),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))


def verify_dataset_snapshot(folder):
    index=folder/'cfm_dataset_files.sha256';entries={}
    for line in index.read_text(encoding='ascii').splitlines():
        sha,name=line[:64],line[66:];rel=PurePosixPath(name)
        require(line[64:66]=='  ' and len(sha)==64 and all(c in '0123456789abcdef' for c in sha)
            and name and name not in entries and rel.as_posix()==name and not rel.is_absolute()
            and '..' not in rel.parts and '\\' not in name, 'Invalid dataset snapshot entry')
        entries[name]=sha
    require(entries, 'Empty dataset snapshot')
    files=set()
    for path in folder.rglob('*'):
        require(not path.is_symlink(), 'Dataset contains a symlink')
        if path.is_file():files.add(path.relative_to(folder).as_posix())
    require(files==set(entries)|{index.name}, 'Dataset snapshot file-set coverage differs')
    for name,sha in entries.items():require(digest(folder/name)==sha,'Changed dataset file: '+name)
    return digest(index),entries


def load_data(folder):
    snapshot,files=verify_dataset_snapshot(folder)
    normalization=read(folder/'normalization.json')
    result={}
    for split,name,count in (('train','train.npz',300),('validation','validation.npz',200)):
        with np.load(folder/name,allow_pickle=False) as data:
            obs=np.asarray(data['obs'],dtype=np.float32).copy()
            actions=np.asarray(data['actions'],dtype=np.float32).copy()
            families=[str(v) for v in data['family_ids'].tolist()]
            case_ids=[str(v) for v in data['case_ids'].tolist()]
            controls=[int(v) for v in data['control'].tolist()]
            pre_action=[int(v) for v in data['pre_action_frame'].tolist()]
        require(obs.shape==actions.shape==(count,7) and np.isfinite(obs).all()
            and np.isfinite(actions).all() and (np.abs(actions)<=1.000001).all(),
            'Incorrect split shape or nonfinite/out-of-range teacher data: '+split)
        require(len(set(families))==(3 if split=='train' else 2)
            and len(families)==len(case_ids)==len(controls)==len(pre_action)==count
            and families==case_ids
            and len(set(zip(case_ids,controls)))==count
            and all(c in range(1,101) and p==c-1 for c,p in zip(controls,pre_action)),
            'Incorrect family or pre-action timing coverage: '+split)
        result[split]=(obs,actions)
        result[split+'_families']=set(families)
    require(not result['train_families'] & result['validation_families'], 'Family leakage across splits')
    del result['train_families'],result['validation_families']
    for prefix,array in (('obs',result['train'][0]),('action',result['train'][1])):
        values=np.asarray(array,dtype=np.float64);mean=values.mean(axis=0);std=values.std(axis=0,ddof=0)
        scale=np.maximum(std,CONFIG['normalization_scale_floor'])
        for suffix,expected in (('mean',mean),('std',std),('scale',scale)):
            declared=np.asarray(normalization[prefix+'_'+suffix],dtype=np.float64)
            require(declared.shape==(7,) and np.max(np.abs(declared-expected))<=1e-12,
                'TRAIN-only normalization differs: '+prefix+'_'+suffix)
    require(normalization['source_rows']==300 and normalization['fitted_split']=='train'
        and normalization['validation_rows_used']==normalization['held_out_rows_used']==0,
        'Normalization did not use only the 300 training rows')
    return result,normalization,snapshot,files


def prediction_metrics(pre_clip,post_clip,target):
    require(pre_clip.shape==post_clip.shape==target.shape and target.ndim==2
        and target.shape[1]==7, 'Prediction metric shapes differ')
    out={}
    for prefix,prediction in (('pre_clip',pre_clip),('post_clip',post_clip)):
        error=np.asarray(prediction,dtype=np.float64)-np.asarray(target,dtype=np.float64)
        out.update({prefix+'_arm6_mse':float(np.mean(error[:,:6]**2)),
            prefix+'_arm6_mae':float(np.mean(np.abs(error[:,:6]))),
            prefix+'_full7_mse':float(np.mean(error**2)),
            prefix+'_full7_mae':float(np.mean(np.abs(error))),
            prefix+'_seventh_mse':float(np.mean(error[:,6]**2)),
            prefix+'_seventh_mae':float(np.mean(np.abs(error[:,6])))})
    clipped=np.abs(pre_clip)>1.
    out.update(coordinate_clip_fraction=float(clipped.mean()),
        arm6_coordinate_clip_fraction=float(clipped[:,:6].mean()),
        rows_with_any_clip=int(np.any(clipped,axis=1).sum()),
        rows=int(target.shape[0]))
    return out


@torch.inference_mode()
def evaluate(model,obs,actions,normalization,initial_noise,*,velocity_seed):
    model.eval()
    proposal=euler_proposal(model,obs,normalization,initial_noise,steps=CONFIG['euler_steps'])
    pre=proposal['pre_clip_action'].cpu().numpy();post=proposal['action'].cpu().numpy()
    metrics=prediction_metrics(pre,post,actions.cpu().numpy())
    obs_mean=torch.as_tensor(normalization['obs_mean'],dtype=obs.dtype,device=obs.device)
    obs_scale=torch.as_tensor(normalization['obs_scale'],dtype=obs.dtype,device=obs.device)
    action_mean=torch.as_tensor(normalization['action_mean'],dtype=actions.dtype,device=actions.device)
    action_scale=torch.as_tensor(normalization['action_scale'],dtype=actions.dtype,device=actions.device)
    condition=(obs-obs_mean)/obs_scale;target=(actions-action_mean)/action_scale
    losses=[]
    for i,t in enumerate(CONFIG['fixed_velocity_time_grid']):
        noise=fixed_initial_noise(obs.shape[0],velocity_seed+i).to(obs.device)
        times=torch.full((obs.shape[0],1),t,dtype=obs.dtype,device=obs.device)
        losses.append(float(flow_matching_loss(model,condition,target,noise=noise,time=times).item()))
    metrics['fixed_velocity_mse']=math.fsum(losses)/len(losses)
    require(all(math.isfinite(v) for v in metrics.values()), 'Nonfinite offline evaluation metric')
    return metrics,pre,post


def baselines(data,normalization):
    xtrain,ytrain=data['train']
    mean=np.asarray(ytrain,dtype=np.float64).mean(axis=0)
    design=np.c_[(np.asarray(xtrain,dtype=np.float64)-normalization['obs_mean'])/normalization['obs_scale'],
                 np.ones((len(xtrain),1))]
    penalty=np.eye(8)*CONFIG['baseline_ridge_penalty'];penalty[-1,-1]=0.
    coefficients=np.linalg.solve(design.T@design+penalty,design.T@np.asarray(ytrain,dtype=np.float64))
    metrics={};predictions={}
    for split,(obs,target) in data.items():
        x=np.c_[(np.asarray(obs,dtype=np.float64)-normalization['obs_mean'])/normalization['obs_scale'],
                np.ones((len(obs),1))]
        predictions[split]={'train_action_mean':np.tile(mean,(len(obs),1)),
                            'train_ridge_linear':x@coefficients}
        metrics[split]={name:prediction_metrics(pred,np.clip(pred,-1.,1.),target)
                        for name,pred in predictions[split].items()}
    return dict(fit_split='train',source_rows=300,ridge_penalty=CONFIG['baseline_ridge_penalty'],
                action_mean=mean.tolist(),ridge_coefficients=coefficients.tolist(),metrics=metrics),predictions


def checkpoint(model,normalization,epoch,metrics,dataset_sha):
    return dict(schema_version=1,model_spec=MODEL_SPEC,sampling_spec=SAMPLING_SPEC,
        model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        normalization=normalization,training_config=CONFIG,epoch=int(epoch),
        validation_metrics=metrics,source_dataset_snapshot_sha256=dataset_sha,
        condition='Native seven-dimensional pre-action TCP observation only',
        proposed_action='Seven normalized wrapper action coordinates; safety filter is separate',
        physical_gripper_semantics='The unchanged environment overrides the physical gripper closed; the seventh proposal is not a learned grasp decision',
        closed_loop_rollouts=0,runtime_filter_ready=False)


def write_predictions(path,split,obs,targets,noise,pre,post,baseline_predictions,identity):
    with Path(path).open('x',encoding='ascii') as stream:
        for k in range(len(obs)):
            row=dict(split=split,row=k,observation=obs[k].tolist(),teacher_action=targets[k].tolist(),
                initial_noise=noise[k].tolist(),cfm_pre_clip_action=pre[k].tolist(),
                cfm_action=post[k].tolist(),baselines={n:v[k].tolist() for n,v in baseline_predictions.items()},
                case=str(identity['case_ids'][k]),family=str(identity['family_ids'][k]),
                control=int(identity['control'][k]),pre_action_frame=int(identity['pre_action_frame'][k]))
            stream.write(json.dumps(row,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args();dataset=args.dataset_dir.resolve();output=args.output_dir.absolute()
    require(not output.exists(), 'Use a fresh training output directory')
    require(not output.is_relative_to(dataset) and not dataset.is_relative_to(output),
        'Training output must be separate from the immutable dataset')
    require(args.device!='cuda' or torch.cuda.is_available(), 'CUDA is unavailable; no silent device fallback')
    data,normalization,dataset_sha,dataset_files=load_data(dataset)
    output.mkdir(parents=True);started=time.monotonic()
    random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(CONFIG['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device(args.device)
    source_files={name:digest(Path(__file__).parent/name) for name in ('cfm_model.py','train_cfm.py')}
    (output/'sources').mkdir()
    for name in source_files:shutil.copy2(Path(__file__).parent/name,output/'sources'/name)
    save(output/'normalization.json',normalization)
    save(output/'training_config.json',dict(config=CONFIG,model_spec=MODEL_SPEC,sampling_spec=SAMPLING_SPEC,
        source_dataset_directory=str(dataset),source_dataset_snapshot_sha256=dataset_sha,
        source_dataset_files_sha256=dataset_files,source_files_sha256=source_files,
        device=str(device),python=platform.python_version(),torch=str(torch.__version__),numpy=str(np.__version__),
        cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
        reference='https://arxiv.org/abs/2210.02747',
        method_scope='Plain independent Gaussian-to-action conditional flow matching; not PointFlowMatch, PPO training or a reproduced safety-filter algorithm'))
    baselines_report,baseline_predictions=baselines(data,normalization)
    save(output/'baseline_results.json',baselines_report)
    tensors={split:(torch.as_tensor(obs,dtype=torch.float32,device=device),
                    torch.as_tensor(actions,dtype=torch.float32,device=device))
             for split,(obs,actions) in data.items()}
    noises={split:fixed_initial_noise(len(pair[0]),CONFIG['training_action_noise_seed'] if split=='train'
                                    else CONFIG['validation_action_noise_seed']).to(device)
            for split,pair in data.items()}
    model=ConditionalVectorField().to(device)
    require(sum(p.numel() for p in model.parameters())==MODEL_SPEC['trainable_parameters'], 'Parameter count differs')
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    generator=torch.Generator(device=device).manual_seed(CONFIG['seed']+1)
    train_obs,train_actions=tensors['train']
    om=torch.as_tensor(normalization['obs_mean'],dtype=torch.float32,device=device)
    oscale=torch.as_tensor(normalization['obs_scale'],dtype=torch.float32,device=device)
    am=torch.as_tensor(normalization['action_mean'],dtype=torch.float32,device=device)
    ascale=torch.as_tensor(normalization['action_scale'],dtype=torch.float32,device=device)
    condition=(train_obs-om)/oscale;target=(train_actions-am)/ascale
    initial=evaluate(model,*tensors['validation'],normalization,noises['validation'],
                     velocity_seed=CONFIG['fixed_velocity_noise_seed'])[0]
    save(output/'initial_validation_metrics.json',initial)
    log=[];best_key=None;best_epoch=None;best_metrics=None;optimizer_steps=0
    for epoch in range(1,CONFIG['epochs']+1):
        model.train();permutation=torch.randperm(len(train_obs),generator=generator,device=device)
        weighted_loss=0.
        for indices in permutation.split(CONFIG['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss=flow_matching_loss(model,condition[indices],target[indices],generator=generator)
            require(bool(torch.isfinite(loss)), 'Nonfinite training loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['gradient_norm_clip'])
            require(bool(torch.isfinite(norm)), 'Nonfinite training gradient')
            optimizer.step();optimizer_steps+=1;weighted_loss+=float(loss.item())*len(indices)
        if epoch%CONFIG['evaluation_every_epochs']==0:
            metrics=evaluate(model,*tensors['validation'],normalization,noises['validation'],
                             velocity_seed=CONFIG['fixed_velocity_noise_seed'])[0]
            row=dict(epoch=epoch,optimizer_steps=optimizer_steps,training_velocity_mse=weighted_loss/len(train_obs),
                     **{'validation_'+k:v for k,v in metrics.items()})
            log.append(row)
            key=(metrics['post_clip_arm6_mse'],metrics['fixed_velocity_mse'],epoch)
            if best_key is None or key<best_key:
                best_key,best_epoch,best_metrics=key,epoch,metrics
                torch.save(checkpoint(model,normalization,epoch,metrics,dataset_sha),output/'best_model.pt')
            if epoch%100==0:
                print('CFM_TRAIN_PROGRESS '+json.dumps(dict(epoch=epoch,best_epoch=best_epoch,
                    validation_arm6_mse=metrics['post_clip_arm6_mse'],best_validation_arm6_mse=best_key[0])),flush=True)
    final=checkpoint(model,normalization,CONFIG['epochs'],metrics,dataset_sha)
    final.update(optimizer_state_dict=optimizer.state_dict(),training_generator_state=generator.get_state(),
                 optimizer_steps=optimizer_steps)
    torch.save(final,output/'last_model.pt')
    selected=torch.load(output/'best_model.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(selected['model_state_dict'],strict=True)
    selected_results={};per_family_metrics={}
    for split,(obs,actions) in tensors.items():
        metrics,pre,post=evaluate(model,obs,actions,normalization,noises[split],
            velocity_seed=CONFIG['fixed_velocity_noise_seed']+(0 if split=='validation' else 100))
        selected_results[split]=metrics
        with np.load(dataset/(split+'.npz'),allow_pickle=False) as original:
            identity={k:original[k].copy() for k in ('case_ids','family_ids','control','pre_action_frame')}
        per_family_metrics[split]={str(family):prediction_metrics(pre[identity['family_ids']==family],
            post[identity['family_ids']==family],data[split][1][identity['family_ids']==family])
            for family in sorted(set(identity['family_ids'].tolist()))}
        write_predictions(output/(split+'_predictions.jsonl'),split,*data[split],noises[split].cpu().numpy(),
                          pre,post,baseline_predictions[split],identity)
    require(selected_results['validation']==best_metrics, 'Selected checkpoint does not reproduce frozen validation metrics')
    with (output/'learning_curve.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(log[0]));writer.writeheader();writer.writerows(log)
    require(verify_dataset_snapshot(dataset)[0]==dataset_sha, 'Dataset changed during training')
    require(all(digest(Path(__file__).parent/n)==s for n,s in source_files.items()),'Training source changed during execution')
    summary=dict(status='complete',method='Plain observation-conditioned CFM proposal policy',
        source_dataset_snapshot_sha256=dataset_sha,model_spec=MODEL_SPEC,sampling_spec=SAMPLING_SPEC,
        train_rows=300,validation_rows=200,training_families=3,validation_families=2,
        epochs_run=CONFIG['epochs'],selected_epoch=best_epoch,optimizer_steps=optimizer_steps,
        initial_validation_metrics=initial,selected_model_metrics=selected_results,baselines=baselines_report['metrics'],
        per_family_metrics=per_family_metrics,
        checkpoint_sha256=digest(output/'best_model.pt'),normalization_sha256=digest(output/'normalization.json'),
        validation_used_for_checkpoint_selection=True,test_rows_used=0,reserved_rollouts_executed=0,
        source_unchanged=True,learner_trained=True,new_PPO_training=False,
        new_closed_loop_rollouts=0,video_generated=False,runtime_filter_ready=False,safety_guarantee=False,
        physical_gripper_semantics='The environment forces physical gripper closure; arm-6 errors are the primary policy metric',
        training_wall_seconds=time.monotonic()-started,
        scope='Offline teacher-action imitation using conditional flow matching. Offline errors do not establish insertion or collision avoidance.')
    save(output/'summary.json',summary)
    files=[p for p in output.rglob('*') if p.is_file()]
    (output/'training_files.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(output).as_posix()}\n'
        for p in sorted(files)),encoding='ascii')
    print('CFM_POLICY_TRAINING_COMPLETE '+json.dumps(summary,allow_nan=False),flush=True)


if __name__=='__main__':main()

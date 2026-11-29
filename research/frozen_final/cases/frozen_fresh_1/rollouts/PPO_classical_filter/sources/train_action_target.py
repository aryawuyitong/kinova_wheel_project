#!/usr/bin/env python3
"""Train one fixed proposal-independent absolute action target, offline only."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import numpy as np
import torch
from target_model import ActionTargetMLP, MODEL_KIND, MODEL_VERSION, PARAMETER_COUNT, family_weights, fit_normalizer, load_target

CONFIG = dict(seed=785, maximum_epochs=1000, batch_size=64, learning_rate=0.001,
    weight_decay=0.0001, optimizer='AdamW', evaluation_interval=10, progress_interval=100,
    torch_num_threads=1, ridge_lambda=1.0, selection_metric='validation family-macro pre-clip absolute arm6 MSE',
    input_dimension=84, hidden_dimensions=[32, 32], output_dimension=6, parameter_count=3974)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='ascii')


def verify_index(root, filename):
    root = Path(root).resolve(); index = root / filename; bindings = {}
    for line in index.read_text(encoding='ascii').splitlines():
        require(len(line) > 66 and line[64:66] == '  ', 'Malformed dataset index')
        sha, name = line[:64], line[66:]; p = root / name
        require(name not in bindings and not Path(name).is_absolute() and '..' not in Path(name).parts
            and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root) and digest(p) == sha, 'Dataset file changed: ' + name)
        bindings[name] = sha
    require(bindings, 'Empty dataset index')
    return digest(index), bindings


def load_data(root):
    root = Path(root).resolve(); sha, bindings = verify_index(root, 'action_target_dataset_files.sha256')
    manifest = json.loads((root / 'dataset_manifest.json').read_text())
    require(manifest['input_dimension'] == 84 and manifest['target_dimension'] == 6
        and manifest['train_rows'] == 300 and manifest['validation_rows'] == 200
        and manifest['current_proposal_used_as_model_input'] is False and manifest['held_out_rows'] == 0, 'Dataset contract changed')
    norm = json.loads((root / 'normalization.json').read_text()); data = {}
    for split in ('train', 'validation'):
        with np.load(root / (split + '.npz'), allow_pickle=False) as loaded:
            require(set(loaded.files) == {'X', 'teacher_arm', 'case_ids', 'family_ids', 'control', 'pre_action_frame'}, 'Dataset arrays changed')
            view = {k: loaded[k].copy() for k in loaded.files}
        n = 300 if split == 'train' else 200
        require(view['X'].shape == (n, 84) and view['teacher_arm'].shape == (n, 6)
            and view['X'].dtype == view['teacher_arm'].dtype == np.float32
            and np.isfinite(view['X']).all() and np.isfinite(view['teacher_arm']).all()
            and np.max(np.abs(view['teacher_arm'])) <= 1., 'Dataset numeric shape or units differ')
        view['family_indices'] = {str(f): np.flatnonzero(view['family_ids'] == f) for f in np.unique(view['family_ids'])}
        require(sorted(view['family_indices']) == manifest['split_families'][split], 'Family split changed')
        require(all(len(i) == 100 for i in view['family_indices'].values()), 'Family row counts differ')
        data[split] = view
    require(not set(data['train']['family_indices']) & set(data['validation']['family_indices']), 'Family leakage')
    mean, scale, active = fit_normalizer(data['train']['X'], data['train']['family_indices'])
    require(np.array_equal(mean, np.asarray(norm['input_mean'], np.float32))
        and np.array_equal(scale, np.asarray(norm['input_scale'], np.float32))
        and np.array_equal(active, np.asarray(norm['active_features'], bool)), 'TRAIN-only normalization differs')
    require(norm['fitted_split'] == 'train' and norm['validation_rows_used'] == norm['held_out_rows_used'] == 0, 'Normalization used non-TRAIN rows')
    return data, norm, sha, bindings


def metrics(prediction, view):
    p = np.asarray(prediction, dtype=np.float64); target = view['teacher_arm'].astype(np.float64)
    require(p.shape == target.shape and np.isfinite(p).all(), 'Nonfinite or invalid predictions')
    clipped = np.clip(p, -1., 1.)
    result = dict(rows=len(p), pre_clip_arm6_mse=float(np.mean((p-target)**2)),
        pre_clip_arm6_mae=float(np.mean(np.abs(p-target))), post_clip_arm6_mse=float(np.mean((clipped-target)**2)),
        post_clip_arm6_mae=float(np.mean(np.abs(clipped-target))), coordinate_clip_fraction=float(np.mean(np.abs(p)>1.)),
        rows_with_any_clip=int(np.any(np.abs(p)>1., axis=1).sum()))
    by_family = {}
    for family, indices in view['family_indices'].items():
        by_family[family] = dict(rows=len(indices), pre_clip_arm6_mse=float(np.mean((p[indices]-target[indices])**2)),
            post_clip_arm6_mse=float(np.mean((clipped[indices]-target[indices])**2)))
    result['family_macro_pre_clip_arm6_mse'] = float(np.mean([r['pre_clip_arm6_mse'] for r in by_family.values()]))
    result['family_macro_post_clip_arm6_mse'] = float(np.mean([r['post_clip_arm6_mse'] for r in by_family.values()]))
    result['by_family'] = by_family
    return result


def baselines(data, mean, scale, active):
    train = data['train']; weights = family_weights(len(train['X']), train['family_indices'])
    action_mean = (weights[:, None] * train['teacher_arm'].astype(np.float64)).sum(0)
    z = {}
    for split, view in data.items():
        normalized = (view['X'].astype(np.float64) - mean.astype(np.float64)) / scale.astype(np.float64)
        normalized[:, ~active] = 0.
        z[split] = np.column_stack([normalized, np.ones(len(normalized))])
    penalty = np.eye(85) * CONFIG['ridge_lambda']; penalty[-1, -1] = 0.
    lhs = np.einsum('ni,n,nj->ij', z['train'], weights, z['train'], optimize=False) + penalty
    rhs = np.einsum('ni,n,nj->ij', z['train'], weights, train['teacher_arm'].astype(np.float64), optimize=False)
    coefficients = np.linalg.solve(lhs, rhs)
    predictions = {s: {'train_action_mean': np.broadcast_to(action_mean, view['teacher_arm'].shape).copy(),
        'train_ridge_linear': np.einsum('ni,ij->nj', z[s], coefficients, optimize=False)} for s, view in data.items()}
    parameters = dict(fitted_split='train', source_rows=300, validation_rows_used=0,
        weighting='Equal family mass; equal row mass within each family', ridge_lambda=CONFIG['ridge_lambda'],
        ridge_intercept_regularized=False, train_action_mean=action_mean.tolist(),
        standardized_linear_weights85x6=coefficients.tolist(), input_mean=mean.tolist(), input_scale=scale.tolist(), active_features=active.tolist(),
        ridge_objective='sum_i family_weight_i ||standardized_x_with_intercept_i B - teacher_i||^2 + lambda ||B_without_intercept||_F^2')
    return predictions, parameters


def checkpoint(model, epoch, dataset_sha, config, validation_metrics):
    return dict(schema_version=1, kind=MODEL_KIND, method_version=MODEL_VERSION, input_dimension=84, output_dimension=6,
        parameter_count=PARAMETER_COUNT, hidden_dimensions=[32, 32], selected_epoch=int(epoch), dataset_snapshot_sha256=dataset_sha,
        model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, training_config=config,
        validation_metrics=validation_metrics, output_semantics='Absolute arm6 target; bound target then subtract current proposal; never clip residual',
        teacher_privileged_supervision_only=True, current_proposal_in_neural_input=False)


def train(dataset_dir, output_dir, device='cpu'):
    dataset_dir, output = Path(dataset_dir).resolve(), Path(output_dir).resolve()
    require(not output.exists(), 'Training output must be fresh')
    data, normalization, dataset_sha, source_bindings = load_data(dataset_dir)
    require(device == 'cpu', 'This fixed small-model recipe uses CPU only')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    random.seed(CONFIG['seed']); np.random.seed(CONFIG['seed']); torch.manual_seed(CONFIG['seed'])
    output.mkdir(parents=True)
    recipe = dict(config=CONFIG, device='cpu', python=sys.version, torch=str(torch.__version__), numpy=str(np.__version__),
        dataset_directory=str(dataset_dir), dataset_snapshot_sha256=dataset_sha, dataset_files_sha256=source_bindings,
        method_version=MODEL_VERSION, architecture='84 -> 32 Tanh -> 32 Tanh -> 6 linear',
        loss='Equal-family per-row mean squared absolute normalized arm action error before clipping',
        split_policy='TRAIN-only optimizer/normalizer/baselines; DEV only fixed checkpoint selection; no held-out rows',
        scope='Offline supervised action reconstruction only; no insertion or safety claim')
    save(output/'training_config.json', recipe); save(output/'normalization.json', normalization)
    mean, scale, active = fit_normalizer(data['train']['X'], data['train']['family_indices'])
    model = ActionTargetMLP(); model.set_normalizer(mean, scale, active)
    require(sum(p.numel() for p in model.parameters()) == PARAMETER_COUNT, 'Parameter count differs')
    x = {s:torch.as_tensor(v['X']) for s,v in data.items()}; y = torch.as_tensor(data['train']['teacher_arm'])
    weights = torch.as_tensor(family_weights(len(y), data['train']['family_indices']), dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    initial_state = {k:v.clone() for k,v in model.state_dict().items()}
    with torch.no_grad():
        initial_metrics = {s:metrics(model(x[s]).numpy(), v) for s,v in data.items()}
    save(output/'initial_metrics.json', initial_metrics)
    curves = []; best_state = None; best_score = float('inf'); best_epoch = None
    generator = torch.Generator(device='cpu'); generator.manual_seed(CONFIG['seed'])
    for epoch in range(1, CONFIG['maximum_epochs'] + 1):
        model.train(); order = torch.randperm(len(y), generator=generator)
        for start in range(0, len(y), CONFIG['batch_size']):
            indices = order[start:start+CONFIG['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            error = (model(x['train'][indices]) - y[indices]).square().mean(1)
            loss = (error * weights[indices]).sum() * (len(y) / len(indices))
            require(bool(torch.isfinite(loss)), 'Training loss is nonfinite'); loss.backward(); optimizer.step()
        if epoch == 1 or epoch % CONFIG['evaluation_interval'] == 0:
            model.eval()
            with torch.no_grad():
                mm = {s:metrics(model(x[s]).numpy(), v) for s,v in data.items()}
            score = mm['validation']['family_macro_pre_clip_arm6_mse']
            curves.append(dict(epoch=epoch, train_pre_clip_arm6_mse=mm['train']['family_macro_pre_clip_arm6_mse'],
                validation_pre_clip_arm6_mse=score, train_post_clip_arm6_mse=mm['train']['family_macro_post_clip_arm6_mse'],
                validation_post_clip_arm6_mse=mm['validation']['family_macro_post_clip_arm6_mse']))
            if score < best_score:
                best_score, best_epoch = score, epoch
                best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
            if epoch == 1 or epoch % CONFIG['progress_interval'] == 0:
                print('ACTION_TARGET_TRAIN_PROGRESS ' + json.dumps(dict(epoch=epoch, train_mse=curves[-1]['train_pre_clip_arm6_mse'], validation_mse=score, selected_epoch=best_epoch)), flush=True)
    require(best_state is not None and any(not torch.equal(initial_state[k], best_state[k]) for k in best_state), 'No trained model selected')
    last_state = {k:v.clone() for k,v in model.state_dict().items()}
    torch.save(checkpoint(model, CONFIG['maximum_epochs'], dataset_sha, recipe, mm['validation']), output/'last_model.pt')
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prediction = {s:model(x[s]).numpy() for s in data}
    selected_metrics = {s:metrics(prediction[s], v) for s,v in data.items()}
    torch.save(checkpoint(model, best_epoch, dataset_sha, recipe, selected_metrics['validation']), output/'best_model.pt')
    reloaded, _ = load_target(output/'best_model.pt', dataset_sha)
    with torch.no_grad():
        require(all(np.array_equal(reloaded(x[s]).numpy(), prediction[s]) for s in data), 'Checkpoint reload differs')
    baseline_predictions, baseline_parameters = baselines(data, mean, scale, active)
    baseline_metrics = {s:{n:metrics(p,v) for n,p in baseline_predictions[s].items()} for s,v in data.items()}
    save(output/'baseline_parameters.json', baseline_parameters); save(output/'baseline_results.json', baseline_metrics)
    for split, view in data.items():
        with (output/f'predictions_{split}.jsonl').open('w', encoding='ascii') as stream:
            for i in range(len(view['X'])):
                row = dict(split=split,row=i,case=str(view['case_ids'][i]),family=str(view['family_ids'][i]),
                    control=int(view['control'][i]),pre_action_frame=int(view['pre_action_frame'][i]),
                    feature84=view['X'][i].tolist(),teacher_action6=view['teacher_arm'][i].tolist(),
                    action_pre_clip=prediction[split][i].tolist(),action_clipped=np.clip(prediction[split][i],-1.,1.).tolist(),
                    baselines={n:p[i].tolist() for n,p in baseline_predictions[split].items()})
                stream.write(json.dumps(row, allow_nan=False)+'\n')
    with (output/'learning_curve.csv').open('w',newline='',encoding='ascii') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    source_dir=output/'sources';source_dir.mkdir()
    for filename in ('target_model.py','train_action_target.py'):
        shutil.copy2(Path(__file__).parent/filename, source_dir/filename)
    summary=dict(status='complete',learner_trained=True,runtime_filter_ready=False,method_version=MODEL_VERSION,
        train_rows=300,validation_rows=200,training_families=sorted(data['train']['family_indices']),
        validation_families=sorted(data['validation']['family_indices']),selected_epoch=best_epoch,epochs_run=CONFIG['maximum_epochs'],
        optimizer_updates=CONFIG['maximum_epochs']*((300+CONFIG['batch_size']-1)//CONFIG['batch_size']),
        parameter_count=PARAMETER_COUNT,neural_input_dimension=84,output_dimension=6,current_proposal_in_neural_input=False,
        selected_model_metrics=selected_metrics,baselines=baseline_metrics,dataset_snapshot_sha256=dataset_sha,
        checkpoint_sha256=digest(output/'best_model.pt'),checkpoint_reload_predictions_identical=True,
        validation_used_for_optimizer_updates=False,normalization_fitted_split='train',new_physics_rollouts=0,
        held_out_rows_read=0,video_generated=False,
        correction_semantics='bounded_absolute_target_minus_current_proposal; residual may reach [-2,2]; residual must not be clipped',
        limitations=['Only 300 correlated teacher states from three successful training families.',
            'DEV labels select this model; these are not independent final test results.',
            'No closed-loop rollout or insertion/safety result is produced by this offline training.'])
    save(output/'summary.json',summary)
    current_sha,current_bindings=verify_index(dataset_dir,'action_target_dataset_files.sha256')
    require(current_sha==dataset_sha and current_bindings==source_bindings,'Dataset changed during training')
    from export_action_targets import snapshot
    snapshot(output,'training_files.sha256')
    print('ACTION_TARGET_TRAINING '+json.dumps({k:summary[k] for k in ('status','learner_trained','runtime_filter_ready','train_rows','validation_rows','selected_epoch','epochs_run','optimizer_updates','parameter_count','selected_model_metrics','baselines','checkpoint_sha256')}) ,flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu'],default='cpu')
    args=parser.parse_args();train(args.dataset_dir,args.output_dir,args.device)


if __name__=='__main__':
    main()

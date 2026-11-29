#!/usr/bin/env python3
"""Standard-library verification of downloaded Step 4 component evidence."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


def require(condition,message):
    if not condition:raise ValueError(message)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):
    def invalid(value):raise ValueError('Nonfinite JSON number: '+value)
    return json.loads(Path(path).read_text(encoding='ascii'),parse_constant=invalid)


def snapshot(root,name,expected):
    root=Path(root).resolve();index=root/name
    require(index.is_file() and not index.is_symlink(),'Missing evidence snapshot')
    require(digest(index)==expected,'Training snapshot differs from its source anchor')
    declarations={}
    for line in index.read_text(encoding='ascii').splitlines():
        require(len(line)>66 and re.fullmatch('[0-9a-f]{64}',line[:64]) is not None and
                line[64:66]=='  ','Invalid training snapshot line')
        relative=line[66:];path=PurePosixPath(relative)
        require(relative not in declarations and not path.is_absolute() and '..' not in path.parts
                and path.as_posix()==relative and '\\' not in relative and relative!=name,
                'Unsafe or duplicate training snapshot path')
        declarations[relative]=line[:64]
    actual=set()
    for path in root.rglob('*'):
        require(not path.is_symlink(),'Symlink in downloaded training evidence')
        if path.is_file():actual.add(path.relative_to(root).as_posix())
    require(actual==set(declarations)|{name},'Downloaded training evidence file coverage differs')
    for relative,sha in declarations.items():
        require(digest(root/relative)==sha,'Training evidence SHA differs: '+relative)
    return declarations


def verify(root,expected):
    root=Path(root).resolve()
    declarations=snapshot(root,'training_job_files.sha256',expected)
    snapshot(root/'fit','training_files.sha256',declarations['fit/training_files.sha256'])
    job=read(root/'job_status.json');summary=read(root/'fit/training_summary.json')
    require(job['status']==summary['status']=='complete' and
            job['learner_trained'] is summary['learner_trained'] is True and
            job['runtime_filter_ready'] is summary['runtime_filter_ready'] is False and
            job['simulation_started'] is summary['simulation_started'] is False and
            job['all_source_hashes_unchanged'] is True,
            'Training completion/offline-readiness status differs')
    require(summary['training_rows']==300 and summary['validation_rows']==200 and
            sorted(summary['training_families'])==['train_diagonal_neg','train_diagonal_pos','train_y_neg'] and
            sorted(summary['validation_families'])==['val_combined_neg','val_combined_pos'],
            'Predeclared train/validation family coverage differs')
    require(summary['test_conditions_executed'] is False and summary['held_out_test_rows']==0 and
            summary['validation_used_for_optimizer_updates'] is False and
            summary['normalization_fit_split']=='train_only' and
            summary['frozen_ppo_weights_unchanged'] is True and
            summary['selected_parameters_changed'] is True and summary['selected_output_head_changed'] is True and
            summary['checkpoint_reload_predictions_identical'] is True and summary['single_selected_checkpoint'] is True,
            'Training source/normalization/checkpoint checks failed')
    require(summary['parameter_count']==4166,'Residual architecture parameter count differs')
    recipe=read(root/'fit/training_recipe.json')
    expected_recipe=dict(seed=0,device='cpu',input_dimension=90,hidden_dimensions=[32,32],output_dimension=6,
        optimizer='AdamW',learning_rate=.001,weight_decay=.0001,maximum_epochs=1000,
        early_stop_patience=100,minimum_improvement=1e-8,ridge_lambda=1.)
    require(all(recipe.get(key)==value for key,value in expected_recipe.items()),
            'Training recipe differs from the predeclared candidate')
    checkpoint=root/'fit/best_model.pt'
    require([p.name for p in (root/'fit').glob('*.pt')]==['best_model.pt'],'Expected exactly one selected checkpoint')
    require(digest(checkpoint)==summary['checkpoint_sha256']==job['checkpoint_sha256'],
            'Selected checkpoint digest differs')
    with (root/'fit/learning_curves.csv').open(newline='') as stream:curves=list(csv.DictReader(stream))
    require([int(r['epoch']) for r in curves]==list(range(1,summary['epochs_run']+1)),
            'Training-curve epoch coverage differs')
    scores=[float(r['validation_residual_macro_mse']) for r in curves]
    require(all(math.isfinite(s) and s>=0 for s in scores),'Invalid validation curve')
    best=scores.index(min(scores))+1
    require(summary['selected_epoch']==best and
            math.isclose(summary['selected_validation_residual_mse'],min(scores),rel_tol=1e-10,abs_tol=1e-14),
            'Selected checkpoint is not the logged best validation epoch')
    normalizer=read(root/'fit/normalization.json')
    checks=read(root/'fit/normalization_and_causality_checks.json')
    require(normalizer['training_rows']==300 and normalizer['validation_supplied_to_fit'] is False and
            len(normalizer['input_mean'])==len(normalizer['input_scale'])==len(normalizer['active_features'])==90 and
            all(math.isfinite(s) and s>=.001 for s in normalizer['input_scale']) and
            checks['normalizer_training_only'] is True and checks['normalization_buffers_unchanged'] is True and
            checks['validation_tensor_requires_grad'] is False,'Normalizer contract checks failed')
    synthetic=read(root/'synthetic_self_check.json')
    require(synthetic['status']=='passed' and synthetic['synthetic_only'] is True and
            synthetic['actual_project_data_read'] is False and synthetic['weights_only_reload_identical'] is True,
            'Synthetic preflight did not pass')
    metrics=read(root/'fit/offline_metrics.json')
    require(set(metrics)=={'zero_residual','train_mean_residual','ridge_fixed_lambda','mlp_residual'},
            'Offline model comparison is incomplete')
    for method,results in metrics.items():
        for split in ('train','validation'):
            require(math.isfinite(results[split]['clipped_action_macro_rmse']) and
                    results[split]['clipped_action_macro_rmse']>=0,'Invalid offline metric: '+method)
    report=dict(status='verified',files_verified=len(declarations),directory=str(root),
        learner_trained=True,runtime_filter_ready=False,checkpoint_sha256=summary['checkpoint_sha256'],
        selected_epoch=summary['selected_epoch'],training_rows=300,validation_rows=200,
        held_out_test_rows=0,scope='Integrity and committed offline training checks; no closed-loop safety or insertion claim')
    print('MAC_LEARNED_TRAINING_BACKUP_OK '+json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--expected-manifest-sha256',required=True)
    args=parser.parse_args();verify(args.root,args.expected_manifest_sha256)

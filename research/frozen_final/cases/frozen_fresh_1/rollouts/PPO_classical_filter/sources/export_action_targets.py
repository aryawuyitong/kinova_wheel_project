#!/usr/bin/env python3
"""Export verified causal 84D histories and absolute six-arm teacher labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from training_data import load_training_data

TEACHER_INDEX_SHA256 = '236b13da6072a77b163e6081dac67b28b732d8094c84c0c79f68c1e7d6f85524'
FAMILIES = {'train': ['train_diagonal_neg', 'train_diagonal_pos', 'train_y_neg'],
            'validation': ['val_combined_neg', 'val_combined_pos']}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='ascii')


def require(value, message):
    if not value:
        raise ValueError(message)


def snapshot(root, name):
    files = sorted(p for p in root.rglob('*') if p.is_file() and p.name != name)
    (root / name).write_text(''.join(f'{digest(p)}  {p.relative_to(root).as_posix()}\n' for p in files), encoding='ascii')


def export(project, teacher_job, output):
    project, teacher_job, output = map(lambda p: Path(p).resolve(), (project, teacher_job, output))
    require(digest(teacher_job / 'collection_files.sha256') == TEACHER_INDEX_SHA256, 'Teacher archive identity differs')
    data = load_training_data(project, teacher_job, np)
    require(not output.exists(), 'Export output must be fresh')
    output.mkdir(parents=True)
    entries = []
    for split in ('train', 'validation'):
        view = data[split]
        require(sorted(view['family_indices']) == FAMILIES[split], 'Teacher family split differs')
        require(len(view['X']) == (300 if split == 'train' else 200), 'Teacher row count differs')
        x, target = view['X'][:, :84].copy(), view['teacher_arm'].copy()
        metadata = view['row_index']
        np.savez_compressed(output / (split + '.npz'), X=x, teacher_arm=target,
            case_ids=np.asarray([r['case_id'] for r in metadata]), family_ids=np.asarray([r['family'] for r in metadata]),
            control=view['control'], pre_action_frame=view['control'] - 1)
        for i, row in enumerate(metadata):
            entries.append(dict(split=split, row=i, case_id=row['case_id'], family=row['family'],
                control=int(row['control']), pre_action_frame=int(row['pre_action_frame']), source_teacher_row=int(row['teacher_row']),
                feature84=json.dumps(x[i].tolist(), separators=(',', ':')),
                teacher_action6=json.dumps(target[i].tolist(), separators=(',', ':'))))
    with (output / 'row_index.csv').open('w', newline='', encoding='ascii') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0])); writer.writeheader(); writer.writerows(entries)
    x = data['train']['X'][:, :84].astype(np.float64)
    w = np.zeros(len(x), dtype=np.float64)
    for indices in data['train']['family_indices'].values():
        w[indices] = 1. / (len(FAMILIES['train']) * len(indices))
    mean = (w[:, None] * x).sum(0)
    scale = np.maximum(np.sqrt((w[:, None] * (x - mean) ** 2).sum(0)), 1e-3)
    active = np.ptp(x, axis=0) > 1e-8
    normalization = dict(fitted_split='train', source_rows=300, validation_rows_used=0, held_out_rows_used=0,
        weighting='Equal family mass; equal row mass within each family', minimum_scale=0.001,
        active_feature_threshold=1e-8, dtype='float32 after float64 weighted fitting',
        input_mean=mean.astype(np.float32).tolist(), input_scale=scale.astype(np.float32).tolist(),
        active_features=active.tolist(), source_families=FAMILIES['train'])
    save(output / 'normalization.json', normalization)
    source_names = ['collection_files.sha256'] + ['dataset/' + n for n in
        ('train.npz', 'validation.npz', 'row_index.csv', 'feature_contract.json', 'dataset_summary.json', 'files_sha256.json')]
    for split in ('train', 'validation'):
        for case in data[split]['eligible_case_ids']:
            source_names.append(f'collection/cases/{case}/rollout/filter_actions.jsonl')
    source_hashes = {}
    for name in source_names:
        source, destination = teacher_job / name, output / 'source_teacher' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination); source_hashes[name] = digest(source)
        require(digest(destination) == source_hashes[name], 'Source copy changed')
    require(all(digest(p) == sha for p, sha in data['source_hashes'].items()), 'Teacher source changed during export')
    save(output / 'dataset_manifest.json', dict(schema_version=1, status='exported',
        teacher_job=str(teacher_job), teacher_collection_index_sha256=TEACHER_INDEX_SHA256,
        verified_teacher_source_files=742, source_files_sha256=source_hashes,
        input_dimension=84, target_dimension=6, history_states=3,
        feature_order='First 84 entries of frozen 90D runtime feature contract: current and two past causal histories; current proposal excluded',
        input_fields_per_history=['fixture_TCP_pose7', 'joint_positions13', 'previous_executed_arm6', 'state_valid', 'previous_command_valid'],
        label='Absolute normalized executed six-arm action of eligible offline teacher',
        train_rows=300, validation_rows=200, split_families=FAMILIES, row_random_split_allowed=False,
        current_proposal_used_as_model_input=False, teacher_privileged_information_used_only_for_offline_supervision=True,
        future_or_current_executed_action_used_as_feature=False,
        failed_training_trajectories_retained_as_diagnostics=5, failed_training_targets_included=False,
        diagnostic_training_rows=800, diagnostic_validation_rows=200, held_out_rows=0,
        new_physics_rollouts=0, optimizer_updates=0, runtime_filter_ready=False))
    snapshot(output, 'action_target_dataset_files.sha256')
    print('ACTION_TARGET_DATA_EXPORT ' + json.dumps(dict(status='exported', train_rows=300, validation_rows=200,
        input_dimension=84, output_dimension=6, current_proposal_in_model_input=False,
        teacher_collection_index_sha256=TEACHER_INDEX_SHA256, output=str(output))), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--teacher-job', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(); export(args.project_dir, args.teacher_job, args.output_dir)


if __name__ == '__main__':
    main()

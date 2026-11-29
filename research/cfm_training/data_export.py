#!/usr/bin/env python3
"""Export independent CFM policy observations and absolute action labels.

This reads frozen teacher logs only. It never starts an actor, model forward
pass, physics, or training. The policy condition is the same native TCP seven-
vector used by PPO. Current PPO proposals and privileged teacher actor inputs
are excluded. The environment still owns its forced-closed gripper behavior.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import numpy as np

TEACHER_INDEX_SHA256 = '236b13da6072a77b163e6081dac67b28b732d8094c84c0c79f68c1e7d6f85524'
PINNED_DATASET_SHA256 = {
    'files_sha256.json': '7a01c164832e8b004abd29710ccba5c14d4ea1bc8c1dca5566da30ff1176f69b',
    'train.npz': '12c436d050d133c471bb45acb07407be83848cc450784e10fb45db2c4d0f9ae9',
    'validation.npz': '21b80a5f05951643b96044c527596d8c4fd077699a8f7f7b739005c22b923b4c',
    'row_index.csv': 'db0835e5701fd6014c94a452d280368cff1462d0bcb9d7c9850128dc62c21af2',
    'feature_contract.json': 'c48b4f7da52663eaf1677d7267bca51cbffde0395c56d541d790269b2250319f',
    'dataset_summary.json': 'a500341822f154c25a5dacabaa7faa25bdbc4ede7dc7d8336176062bf94070c4',
}
FAMILIES = {
    'train': ('train_diagonal_neg', 'train_diagonal_pos', 'train_y_neg'),
    'validation': ('val_combined_neg', 'val_combined_pos'),
}
MINIMUM_SCALE = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    def invalid(value):
        raise ValueError('Nonfinite JSON value: ' + value)
    return json.loads(Path(path).read_text(encoding='ascii'), parse_constant=invalid)


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='ascii')


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='ascii').splitlines() if line.strip()]


def verify_teacher_sources(source):
    source = Path(source).resolve()
    index = source / 'collection_files.sha256'
    require(digest(index) == TEACHER_INDEX_SHA256, 'Frozen teacher collection index changed')
    declared = {}
    for line in index.read_text(encoding='ascii').splitlines():
        require(len(line) > 66 and line[64:66] == '  ', 'Malformed teacher source index')
        sha, name = line[:64], line[66:]
        relative = PurePosixPath(name)
        require(len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)
            and not relative.is_absolute() and '..' not in relative.parts and '\\' not in name
            and relative.as_posix() == name and name not in declared, 'Unsafe teacher source entry')
        path = source / name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(source)
            and digest(path) == sha, 'Teacher source changed: ' + name)
        declared[name] = sha
    require(len(declared) == 742, 'Teacher source snapshot coverage changed')
    for name, sha in PINNED_DATASET_SHA256.items():
        path = source / 'dataset' / name
        require(digest(path) == sha and declared.get('dataset/' + name) == sha,
            'Frozen policy-supervision source changed: ' + name)
    dataset_hashes = read(source / 'dataset/files_sha256.json')
    for name, sha in dataset_hashes.items():
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and '..' not in relative.parts
            and declared.get('dataset/' + name) == sha
            and digest(source / 'dataset' / name) == sha, 'Dataset provenance changed: ' + name)
    summary = read(source / 'dataset/dataset_summary.json')
    require(summary['training_rows'] == 300 and summary['validation_rows'] == 200
        and summary['held_out_test_rows'] == 0 and summary['test_conditions_executed'] is False
        and summary['row_random_split_allowed'] is False, 'Teacher split/scope differs')
    return declared


def reconstruct_split(source, split, arrays, index_rows, source_bindings=None):
    """Recover seven-dimensional actions and verify PRE-action observation timing."""
    source = Path(source)
    selected = [r for r in index_rows if r['split'] == split and r['teacher_eligible'] == 'True']
    require(selected, 'No eligible teacher rows in ' + split)
    selected.sort(key=lambda r: int(r['teacher_row']))
    require([int(r['teacher_row']) for r in selected] == list(range(len(selected))),
        'Teacher row mapping has gaps or duplicates')
    require(arrays['X'].shape == (len(selected), 90) and arrays['teacher_arm'].shape == (len(selected), 6),
        'Teacher feature/action dimensions differ')
    require(np.isfinite(arrays['X']).all() and np.isfinite(arrays['teacher_arm']).all(),
        'Nonfinite teacher array')
    observations = []
    actions = []
    metadata = []
    cache = {}
    for target_row, item in enumerate(selected):
        case, family = item['case_id'], item['family']
        require(case == family and '/' not in case and '\\' not in case and '..' not in case,
            'Unexpected family/case identity')
        control = int(item['control'])
        require(1 <= control <= 100 and int(item['pre_action_frame']) == control - 1,
            'Pre-action timing differs')
        require(item['role'] == 'offline_oracle_teacher_target', 'Eligible source row role differs')
        if case not in cache:
            run = source / 'collection/cases' / case / 'rollout'
            for name in ('rollout.jsonl', 'filter_actions.jsonl', 'measurements/evaluation/controls.jsonl'):
                if source_bindings is not None:
                    relative = (run / name).relative_to(source).as_posix()
                    require(source_bindings.get(relative) == digest(run / name),
                        'Raw teacher action source is not bound: ' + relative)
            frames = {r['step']: r for r in rows(run / 'rollout.jsonl') if r.get('event') == 'frame'}
            action_rows = rows(run / 'filter_actions.jsonl')
            observed_rows = rows(run / 'measurements/evaluation/controls.jsonl')
            require(set(frames) == set(range(101))
                and [r['control'] for r in action_rows] == list(range(1, 101))
                and [r['control_id'] for r in observed_rows] == list(range(1, 101)),
                'Incomplete teacher trajectory')
            cache[case] = (frames, {r['control']: r for r in action_rows},
                {r['control_id']: r for r in observed_rows})
        frames, teacher, observed = cache[case]
        condition = np.asarray(frames[control - 1]['observation'], dtype=np.float64)
        executed = np.asarray(teacher[control]['executed_action'], dtype=np.float64)
        wrapper = np.asarray(observed[control]['action_at_wrapper'], dtype=np.float64)
        require(condition.shape == (7,) and executed.shape == (7,) and wrapper.shape == (1, 7),
            'Native policy observation/action shape differs')
        require(np.isfinite(condition).all() and np.isfinite(executed).all()
            and np.max(np.abs(executed)) <= 1.000001, 'Invalid normalized policy action')
        require(abs(float(np.linalg.norm(condition[3:])) - 1.) <= 1e-3,
            'Native TCP quaternion is not unit wxyz')
        require(np.array_equal(executed, wrapper[0]), 'Executed teacher action differs from physics wrapper')
        require(np.array_equal(condition.astype(np.float32), arrays['X'][target_row, :7]),
            'CFM condition differs from native PRE-action TCP observation')
        require(np.array_equal(executed[:6].astype(np.float32), arrays['teacher_arm'][target_row]),
            'Absolute teacher arm differs from the exported teacher target')
        require(control == int(arrays['control'][target_row]), 'Teacher control index differs')
        observations.append(condition)
        actions.append(executed)
        metadata.append(dict(split=split, row=target_row, case_id=case, family=family, control=control,
            pre_action_frame=control - 1, source_teacher_row=target_row,
            observation_native_tcp7=json.dumps(condition.astype(np.float32).tolist(), separators=(',', ':')),
            executed_wrapper_action7=json.dumps(executed.astype(np.float32).tolist(), separators=(',', ':'))))
    return dict(obs=np.asarray(observations, dtype=np.float32), actions=np.asarray(actions, dtype=np.float32),
        case_ids=np.asarray([r['case_id'] for r in metadata]),
        family_ids=np.asarray([r['family'] for r in metadata]),
        control=np.asarray([r['control'] for r in metadata], dtype=np.int32),
        pre_action_frame=np.asarray([r['pre_action_frame'] for r in metadata], dtype=np.int32)), metadata


def fit_train_normalization(train):
    """Fit using TRAIN observations and absolute actions only."""
    result = dict(fitted_split='train', source_rows=len(train['obs']), minimum_scale=MINIMUM_SCALE,
        validation_rows_used=0, held_out_rows_used=0, row_weighting='Equal rows; frozen TRAIN families each contain 100 rows.')
    for key, field in (('obs', 'obs'), ('action', 'actions')):
        values = np.asarray(train[field], dtype=np.float64)
        require(values.ndim == 2 and values.shape[1] == 7 and len(values) > 0
            and np.isfinite(values).all(), 'Invalid TRAIN normalization data')
        result[key + '_mean'] = values.mean(axis=0).tolist()
        result[key + '_std'] = values.std(axis=0, ddof=0).tolist()
        result[key + '_scale'] = np.maximum(values.std(axis=0, ddof=0), MINIMUM_SCALE).tolist()
    return result


def export_cfm_data(teacher_job, output_dir):
    teacher_job = Path(teacher_job).resolve()
    output = Path(output_dir).resolve()
    require(not output.exists() and not output.is_relative_to(teacher_job)
        and not teacher_job.is_relative_to(output), 'Choose a fresh dataset output outside source evidence')
    bindings = verify_teacher_sources(teacher_job)
    with (teacher_job / 'dataset/row_index.csv').open(newline='', encoding='ascii') as stream:
        index = list(csv.DictReader(stream))
    require(set(r['split'] for r in index) == {'train', 'validation'}, 'Unexpected source data split')
    require({r['family'] for r in index if r['split'] == 'train'}.isdisjoint(
        {r['family'] for r in index if r['split'] == 'validation'}), 'TRAIN and validation families overlap')
    exported = {}
    all_metadata = []
    for split in ('train', 'validation'):
        with np.load(teacher_job / 'dataset' / (split + '.npz'), allow_pickle=False) as data:
            arrays = {k: data[k] for k in ('X', 'teacher_arm', 'control')}
        exported[split], metadata = reconstruct_split(teacher_job, split, arrays, index, bindings)
        require(set(exported[split]['family_ids']) == set(FAMILIES[split])
            and len(metadata) == 100 * len(FAMILIES[split]), 'Eligible teacher family coverage differs')
        require(all(sorted(r['control'] for r in metadata if r['family'] == family) == list(range(1, 101))
            for family in FAMILIES[split]), 'A family does not have exactly 100 teacher controls')
        all_metadata.extend(metadata)
    normalization = fit_train_normalization(exported['train'])
    output.mkdir(parents=True)
    for split, data in exported.items():
        np.savez_compressed(output / (split + '.npz'), **data)
    save(output / 'normalization.json', normalization)
    with (output / 'row_index.csv').open('x', newline='', encoding='ascii') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_metadata[0]))
        writer.writeheader()
        writer.writerows(all_metadata)
    raw_used = {name: sha for name, sha in bindings.items() if name.startswith('dataset/') or any(
        name.startswith('collection/cases/' + family + '/rollout/') for families in FAMILIES.values() for family in families)}
    manifest = dict(status='cfm_policy_data_exported', created_utc=datetime.now(timezone.utc).isoformat(),
        teacher_job=str(teacher_job), teacher_collection_index_sha256=TEACHER_INDEX_SHA256,
        verified_teacher_source_files=len(bindings), source_files_sha256=raw_used,
        splits={split: dict(rows=len(data['obs']), families=sorted(set(data['family_ids'])),
            observation_shape=list(data['obs'].shape), action_shape=list(data['actions'].shape))
            for split, data in exported.items()},
        policy_observation_dimension=7, policy_action_dimension=7,
        policy_observation='Native PRE-action TCP-in-fixture translation in metres and quaternion wxyz; same seven-vector as PPO.',
        label='Absolute normalized teacher action at the environment wrapper: six arm plus one gripper; not a residual.',
        teacher_supervision_privileged=True, privileged_teacher_actor_input_used_as_policy_condition=False,
        current_PPO_proposal_used_as_condition=False, history84_used_as_policy_condition=False,
        condition_source='Source dataset X[:, :7], independently matched to every raw PRE-action frame.observation.',
        target_source='Raw filter_actions.executed_action, independently matched to every action_at_wrapper.',
        discarded_failed_training_families_for_expert_targets=5,
        diagnostic_failure_logs_preserved_in_original_teacher_archive=True,
        source_teacher_train_families=8, eligible_policy_train_families=3,
        normalization_fitted_split='train', row_random_split=False,
        validation_labels_used_for_training=False, held_out_rows_read=0,
        validation_scope='Development validation previously used for method development; not an independent held-out test.',
        gripper_semantics='Environment _step_action replaces incoming gripper channel by closed_gripper_action; this is not free physical grasp control.',
        training_started=False, neural_inference_started=False, physics_started=False,
        files_sha256={p.name: digest(p) for p in output.iterdir() if p.is_file()})
    save(output / 'dataset_manifest.json', manifest)
    names = sorted(p.name for p in output.iterdir() if p.is_file())
    index_text = ''.join(digest(output / name) + '  ' + name + '\n' for name in names)
    (output / 'cfm_dataset_files.sha256').write_text(index_text, encoding='ascii')
    verify_teacher_sources(teacher_job)
    return dict(status='cfm_policy_data_exported', output=str(output), train_rows=300, validation_rows=200,
        dataset_manifest_sha256=digest(output / 'dataset_manifest.json'),
        dataset_snapshot_sha256=digest(output / 'cfm_dataset_files.sha256'),
        native_observation_dimension=7, absolute_action_dimension=7, held_out_rows_read=0,
        training_started=False, policy_inference_started=False, physics_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-job', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = export_cfm_data(args.teacher_job, args.output_dir)
    print('CFM_POLICY_DATA_EXPORT ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

"""Read and validate the frozen grouped residual-demonstration dataset.

This module imports only the standard library.  The caller supplies NumPy;
loading never imports PyTorch, runs a simulator, creates a model or fits a
normalizer.  Validation observations and diagnostic failures have separate
return views and never appear in the returned training target arrays.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


CHECKPOINT_SHA = 'cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'
CHECKPOINT = 'runs/gripper-ppo-order2-baseline-1048576-20261102T173918.353732Z/final_ckpt.pt'
SPLITS = ('train', 'validation')
EXPECTED_COUNTS = {'train': 8, 'validation': 2, 'test_reserved': 4}
FEATURE_DIM, ACTION_DIM, HISTORY = 90, 6, 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    def invalid(value):
        raise ValueError(f'Nonfinite JSON number: {value}')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), parse_constant=invalid,
                      object_pairs_hook=unique)


def bound_path(root, relative):
    require(isinstance(relative, str) and relative and '\n' not in relative
            and '\r' not in relative, 'Invalid source-manifest path')
    name = Path(relative)
    require(not name.is_absolute() and '..' not in name.parts
            and name.as_posix() == relative, f'Unsafe source-manifest path: {relative}')
    path = root / name
    require(not any(part.is_symlink() for part in (path, *path.parents)
                    if part == root or root in part.parents),
            f'Symlink in frozen evidence: {path}')
    require(path.resolve().is_relative_to(root) and path.is_file(),
            f'Missing frozen evidence: {path}')
    return path


def verify_manifest(root, declarations, excluded=()):
    """Require exact file coverage, safe relative paths and matching SHA256s."""
    require(isinstance(declarations, dict) and declarations,
            f'Empty source manifest: {root}')
    actual = set()
    for path in root.rglob('*'):
        require(not path.is_symlink(), f'Symlink in frozen evidence: {path}')
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    require(actual == set(declarations) | set(excluded),
            f'Frozen file coverage differs in {root}; missing={sorted(set(declarations)-actual)}, '
            f'extra={sorted(actual-set(declarations)-set(excluded))}')
    bindings = {}
    for relative, expected in declarations.items():
        require(isinstance(expected, str) and len(expected) == 64
                and all(c in '0123456789abcdef' for c in expected), 'Invalid SHA256 declaration')
        path = bound_path(root, relative)
        require(digest(path) == expected, f'Frozen source SHA256 differs: {path}')
        bindings[str(path)] = expected
    return bindings


def snapshot_declarations(path):
    result = {}
    for line in path.read_text().splitlines():
        require(len(line) >= 67 and line[64:66] == '  ', 'Invalid frozen snapshot line')
        checksum, relative = line[:64], line[66:]
        require(relative not in result, f'Duplicate frozen snapshot entry: {relative}')
        result[relative] = checksum
    return result


def expected_feature_names():
    names = []
    for lag in range(HISTORY):
        prefix = f'lag{lag}_'
        names += [prefix + 'tcp_in_calibrated_fixture_' + s
                  for s in ('px_m', 'py_m', 'pz_m', 'qw', 'qx', 'qy', 'qz')]
        names += [prefix + f'joint_{i}_rad' for i in range(13)]
        names += [prefix + f'previous_executed_arm_{i}' for i in range(6)]
        names += [prefix + 'state_valid', prefix + 'previous_command_valid']
    return names + [f'native_tcp_ppo_arm_{i}' for i in range(6)]


def eligible(metrics):
    return (metrics.get('native_success_at_end') is True
            and metrics.get('valid_geometry_frames') == 1001
            and metrics.get('unknown_geometry_frames') == 0
            and metrics.get('reference_overlap_above_tol_frames') == 0)


def boolean(value):
    require(value in ('True', 'False'), f'Invalid CSV boolean: {value}')
    return value == 'True'


def integer(value):
    require(isinstance(value, str) and value.isdigit(), f'Invalid CSV integer: {value}')
    return int(value)


def rows(path):
    return [read_line for line in Path(path).read_text().splitlines() if line.strip()
            for read_line in [json.loads(line)]]


def load_training_data(project, job, np):
    """Return verified, segregated training/validation views and source hashes.

    ``project`` contains the original frozen PPO checkpoint. ``job`` is a
    completed ``teacher-data.*`` directory with collection/, dataset/ and
    collection_files.sha256. Returned arrays are read-only; fit any normalizer
    exclusively on result['train']['X']. Family indices address that split's
    eligible target rows. ``source_hashes`` binds every frozen job file plus
    the original checkpoint/config, for end-of-training re-verification.
    """
    project, job = Path(project).resolve(), Path(job).resolve()
    require(job.is_dir() and job != project, 'Missing or invalid teacher collection job')
    frozen_manifest = job / 'collection_files.sha256'
    require(frozen_manifest.is_file() and not frozen_manifest.is_symlink(),
            'Completed job has no frozen collection_files.sha256')
    source_hashes = verify_manifest(job, snapshot_declarations(frozen_manifest),
                                    excluded=('collection_files.sha256',))
    source_hashes[str(frozen_manifest)] = digest(frozen_manifest)
    collection, dataset = job / 'collection', job / 'dataset'
    dataset_manifest = read(dataset / 'files_sha256.json')
    source_hashes.update(verify_manifest(dataset, dataset_manifest, excluded=('files_sha256.json',)))
    source_hashes[str(dataset / 'files_sha256.json')] = digest(dataset / 'files_sha256.json')
    require(read(job / 'job_status.json').get('status') == 'complete', 'Teacher job is not complete')

    summary = read(dataset / 'dataset_summary.json')
    collection_summary = read(collection / 'collection_summary.json')
    plan = read(collection / 'collection_plan.json')
    contract = read(dataset / 'feature_contract.json')
    require(summary.get('status') == 'data_exported' and summary.get('train_eval_ready') is True,
            'Export is not ready for grouped imitation training')
    require(collection_summary.get('status') == summary.get('source_collection_status') == 'complete',
            'Teacher collection is incomplete')
    require(summary.get('feature_dimension') == FEATURE_DIM
            and summary.get('residual_target_dimension') == ACTION_DIM
            and summary.get('history_states') == HISTORY, 'Dataset dimensions differ from 90D/6D/history3')
    require(contract.get('feature_dimension') == FEATURE_DIM and contract.get('history_states') == HISTORY
            and contract.get('feature_names') == expected_feature_names(), 'Runtime feature contract differs')
    require(contract.get('label') == 'eligible teacher executed normalized arm minus native-TCP PPO normalized arm',
            'Residual target definition differs')
    require(summary.get('normalization_fitted') is False and summary.get('row_random_split_allowed') is False,
            'Source data was normalized or row-random-split before training')
    require(summary.get('checkpoint_sha256') == CHECKPOINT_SHA, 'Dataset PPO checkpoint differs')
    require(summary.get('distinct_initial_states_check_passed') is True
            and summary.get('all_planned_executed_cases_have_results') is True
            and collection_summary.get('all_initial_features_distinct') is True,
            'Initial-state diversity or execution completeness failed')
    novelty = summary.get('novelty_checks', {})
    for key in ('family_cross_split_conflicts', 'duplicate_planned_conditions',
                'duplicate_measured_initial_states', 'duplicate_initial_feature_rows',
                'cross_split_duplicate_initial_features'):
        require(novelty.get(key) == [], f'Unresolved initial-state/family duplication: {key}')
    require(summary.get('test_reserved_cases') == 4 and summary.get('held_out_test_rows') == 0
            and summary.get('test_conditions_executed') is False
            and collection_summary.get('reserved_test_runs_executed') == 0,
            'Reserved tests were executed or exported')

    provenance = dataset / 'provenance'
    for name, declared in (('collection_plan.json', summary.get('source_plan_sha256')),
                           ('collection_summary.json', summary.get('source_collection_summary_sha256'))):
        require(digest(collection / name) == digest(provenance / name) == declared,
                f'Export provenance differs from committed collection: {name}')
    require(digest(provenance / 'export_teacher_dataset.py') == summary.get('exporter_sha256')
            and digest(provenance / 'prepare_runtime_learning_data.py') == summary.get('feature_helper_sha256')
            == contract.get('feature_helper_sha256'), 'Exporter/feature helper provenance differs')

    checkpoint = project / CHECKPOINT
    metadata_path, config_path = checkpoint.with_name('final_ckpt.pt.metadata.json'), checkpoint.with_name('run_config.json')
    require(digest(checkpoint) == CHECKPOINT_SHA, 'Frozen PPO checkpoint SHA256 differs')
    metadata = read(metadata_path)
    require(metadata.get('checkpoint_sha256') == CHECKPOINT_SHA
            and digest(config_path) == metadata.get('run_config_sha256'), 'Original PPO metadata/config differs')
    require(digest(metadata_path) == summary.get('source_checkpoint_metadata_sha256'),
            'Dataset checkpoint declaration differs from original checkpoint metadata')
    dimensions = metadata['semantics']['model_dimensions']
    arm = metadata['semantics']['action_semantics']['controller_config']['arm']
    require(dimensions.get('actor_obs_dim') == 7 and dimensions.get('action_dim') == 7
            and arm.get('normalize_action') is True and arm.get('use_delta') is True
            and arm.get('use_target') is False, 'Frozen native PPO/controller semantics differ')
    for path in (checkpoint, metadata_path, config_path):
        source_hashes[str(path)] = digest(path)

    conditions = plan.get('conditions')
    require(isinstance(conditions, list) and len(conditions) == 14, 'Expected frozen 8/2/4 grouped condition plan')
    ids, family_split, vectors = {}, {}, []
    for condition in conditions:
        case_id, split, family = condition['id'], condition['split'], condition['family']
        require(isinstance(case_id, str) and Path(case_id).name == case_id
                and case_id not in ('.', '..') and case_id not in ids, 'Duplicate or unsafe case identifier')
        require(split in EXPECTED_COUNTS and isinstance(family, str) and family, 'Invalid family/split')
        require(family_split.setdefault(family, split) == split, 'A condition family crosses splits')
        values = []
        for key, width in (('mount_pose', 6), ('wheel_offset_seat_mm', 3), ('wheel_rotvec_seat_deg', 3)):
            value = np.asarray(condition[key], dtype=float)
            require(value.shape == (width,) and np.isfinite(value).all(), f'Invalid reset field: {case_id}/{key}')
            values.extend(value.tolist())
        vector = np.asarray(values)
        require(all(float(np.max(np.abs(vector-other))) > 1e-6 for other in vectors), 'Duplicate planned initial condition')
        vectors.append(vector)
        ids[case_id] = condition
        if split == 'test_reserved':
            require(not (collection / 'cases' / case_id).exists(), f'Reserved test case folder exists: {case_id}')
    require({split:sum(c['split'] == split for c in conditions) for split in EXPECTED_COUNTS} == EXPECTED_COUNTS,
            'Frozen grouped split counts differ from 8/2/4')
    require(plan.get('controls_per_rollout') == 100 and plan.get('teacher') == 'frozen_F_seating_reserve_oracle',
            'Teacher algorithm or control budget differs')
    expected_ids = {name for name, c in ids.items() if c['split'] in SPLITS}
    require({p.name for p in (collection / 'cases').iterdir()} == expected_ids, 'Unexpected/missing executed case folders')
    require(collection_summary.get('planned_teacher_rollouts') == 10
            and collection_summary.get('valid_completed_rollouts') == 10
            and collection_summary.get('errors') == [], 'Expected 10 complete recording-valid teacher rollouts')

    declared_cases = {c['condition']['id']: c for c in summary.get('cases', [])}
    collection_cases = {c['condition']['id']: c for c in collection_summary.get('cases', [])}
    require(len(summary.get('cases', [])) == len(collection_summary.get('cases', [])) == 10
            and set(declared_cases) == set(collection_cases) == expected_ids, 'Case summaries have duplicate/missing cases')
    case_results = {}
    for case_id in sorted(expected_ids):
        case_dir = collection / 'cases' / case_id
        result_path = case_dir / 'case_result.json'
        case = read(result_path)
        declared = declared_cases[case_id]
        require(case == collection_cases[case_id] and case['condition'] == ids[case_id]
                and declared['condition'] == ids[case_id], f'Case differs between plan and summaries: {case_id}')
        require(case.get('status') == declared.get('status') == 'complete'
                and case.get('recording_valid') is True, f'Case is not a complete valid recording: {case_id}')
        require(digest(result_path) == digest(provenance / 'case_results' / (case_id + '.json'))
                == declared.get('source_case_result_sha256'), f'Case result provenance differs: {case_id}')
        metrics = case['metrics']
        require(metrics == declared.get('metrics'), f'Case metrics differ: {case_id}')
        require(type(case.get('teacher_eligible')) is bool and case['teacher_eligible'] == eligible(metrics)
                and declared.get('teacher_eligible') is case['teacher_eligible'], f'Teacher eligibility differs: {case_id}')
        require(type(metrics.get('native_success_at_end')) is bool
                and metrics.get('valid_geometry_frames', -1) + metrics.get('unknown_geometry_frames', -1) == 1001,
                f'Invalid success/geometry metadata: {case_id}')
        validation = declared.get('validation', {})
        error = validation.get('same_input_cpu_max_abs')
        require(isinstance(error, (int, float)) and math.isfinite(error) and 0 <= error <= 5e-6
                and validation.get('causal_future_mutation_invariant') is True
                and validation.get('privileged_context_mutation_invariant') is True,
                f'Actor reproduction/causal feature check failed: {case_id}')
        coverage = validation.get('coverage', {})
        require(coverage.get('physics_samples') == 1000 and coverage.get('control_states') == 101
                and coverage.get('reference_geometry_samples') == 1001
                and all(coverage.get(k) is True for k in ('chunk_hashes_checked',
                    'control_physics_pose_alignment_checked', 'observed_executed_actions_checked',
                    'reference_geometry_metrics_checked')), f'Unverified recorded source coverage: {case_id}')
        bindings = case.get('source_sha256', {})
        require(isinstance(bindings, dict) and 'rollout/rollout.jsonl' in bindings, f'Missing case source bindings: {case_id}')
        for relative, checksum in bindings.items():
            path = bound_path(case_dir, relative)
            require(source_hashes.get(str(path)) == checksum, f'Case source differs from frozen job: {path}')
        require(bindings['rollout/rollout.jsonl'] == declared.get('source_rollout_sha256'), f'Rollout provenance differs: {case_id}')
        case_results[case_id] = case

    with (dataset / 'row_index.csv').open(newline='') as stream:
        row_index = list(csv.DictReader(stream))
    require(len(row_index) == 1000, 'Expected 100 diagnostic rows for each of 10 cases')
    output = {'feature_contract': contract, 'summary': summary, 'plan': plan,
              'case_results': case_results, 'source_hashes': source_hashes, 'diagnostics': {}}
    for split in SPLITS:
        split_cases = [c for c in conditions if c['split'] == split]
        eligible_cases = [c for c in split_cases if case_results[c['id']]['teacher_eligible']]
        info = summary['splits'][split]
        expected_info = dict(planned_cases=EXPECTED_COUNTS[split], complete_cases=EXPECTED_COUNTS[split],
            eligible_cases=len(eligible_cases), teacher_rows=100*len(eligible_cases),
            diagnostic_rows=100*len(split_cases), eligible_families=sorted({c['family'] for c in eligible_cases}))
        require(info == expected_info, f'Exported split counts differ: {split}')
        collection_info = collection_summary['split_counts'][split]
        require(collection_info.get('planned') == collection_info.get('completed') == EXPECTED_COUNTS[split]
                and collection_info.get('eligible_teacher_runs') == len(eligible_cases), f'Collection split counts differ: {split}')
        split_rows = [r for r in row_index if r['split'] == split]
        expected_order = [(c['id'], k) for c in split_cases for k in range(1, 101)]
        require([(r['case_id'], integer(r['control'])) for r in split_rows] == expected_order,
                f'Case-grouped row coverage/order differs: {split}')
        arrays_path = dataset / (split + '.npz')
        with np.load(arrays_path, allow_pickle=False) as loaded:
            required = {'X', 'y', 'native_ppo_arm', 'teacher_arm', 'control', 'diagnostic_X',
                        'diagnostic_native_ppo_arm', 'diagnostic_teacher_eligible', 'diagnostic_control'}
            require(set(loaded.files) == required, f'Unexpected exported array names: {split}')
            arrays = {name:loaded[name].copy() for name in required}
        n, d = info['teacher_rows'], info['diagnostic_rows']
        for name, shape in (('X', (n,90)), ('y', (n,6)), ('native_ppo_arm', (n,6)),
                            ('teacher_arm', (n,6)), ('diagnostic_X', (d,90)), ('diagnostic_native_ppo_arm', (d,6))):
            require(arrays[name].shape == shape and arrays[name].dtype == np.dtype('float32')
                    and np.isfinite(arrays[name]).all(), f'Invalid float array {split}/{name}')
        for name, size in (('control', n), ('diagnostic_control', d)):
            require(arrays[name].shape == (size,) and arrays[name].dtype == np.dtype('int32')
                    and np.array_equal(arrays[name], np.tile(np.arange(1,101), size//100)),
                    f'Invalid control array {split}/{name}')
        mask = arrays['diagnostic_teacher_eligible']
        require(mask.shape == (d,) and mask.dtype == np.dtype('bool'), f'Invalid eligibility mask: {split}')
        require(np.array_equal(arrays['X'][:, -6:], arrays['native_ppo_arm'])
                and np.array_equal(arrays['diagnostic_X'][:, -6:], arrays['diagnostic_native_ppo_arm']),
                f'Native-PPO feature tail differs: {split}')
        require(np.allclose(arrays['native_ppo_arm'] + arrays['y'], arrays['teacher_arm'], rtol=0, atol=2e-7)
                and np.max(np.abs(arrays['native_ppo_arm']), initial=0) <= 1.000001
                and np.max(np.abs(arrays['teacher_arm']), initial=0) <= 1.000001,
                f'Residual/action semantics differ: {split}')
        eligible_rows, family_indices = [], {}
        cursor = 0
        for i, row in enumerate(split_rows):
            case_id = row['case_id']
            case, condition = case_results[case_id], ids[case_id]
            is_eligible = case['teacher_eligible']
            require(row['family'] == condition['family'] and integer(row['diagnostic_row']) == i
                    and integer(row['pre_action_frame']) == integer(row['control']) - 1
                    and boolean(row['teacher_eligible']) is is_eligible and bool(mask[i]) is is_eligible,
                    f'Row metadata differs: {split}/{i}')
            declared = declared_cases[case_id]
            require(row['source_rollout_sha256'] == declared['source_rollout_sha256']
                    and row['source_case_result_sha256'] == declared['source_case_result_sha256'],
                    f'Row provenance differs: {split}/{i}')
            if is_eligible:
                require(integer(row['teacher_row']) == cursor and row['role'] == 'offline_oracle_teacher_target'
                        and np.array_equal(arrays['X'][cursor], arrays['diagnostic_X'][i]),
                        f'Eligible teacher row differs: {split}/{i}')
                family_indices.setdefault(row['family'], []).append(cursor)
                eligible_rows.append(row)
                cursor += 1
            else:
                require(row['teacher_row'] == '' and row['role'] == 'diagnostic_no_action_target',
                        f'Ineligible outcome has an action target: {split}/{i}')
        require(cursor == n and int(mask.sum()) == n, f'Incomplete eligible teacher coverage: {split}')
        for case in eligible_cases:
            source_actions = rows(collection / 'cases' / case['id'] / 'rollout/filter_actions.jsonl')
            require([r['control'] for r in source_actions] == list(range(1,101)), 'Teacher source action order differs')
            teacher = np.asarray([r['executed_action'][:6] for r in source_actions], dtype=np.float32)
            indices = [i for i,r in enumerate(eligible_rows) if r['case_id'] == case['id']]
            require(np.array_equal(arrays['teacher_arm'][indices], teacher), f'Teacher targets differ from executed log: {case["id"]}')
        for array in arrays.values():
            array.setflags(write=False)
        output[split] = {name:arrays[name] for name in ('X','y','native_ppo_arm','teacher_arm','control')}
        output[split].update(row_index=eligible_rows,
            family_indices={k:np.asarray(v, dtype=np.int64) for k,v in family_indices.items()},
            eligible_case_ids=[c['id'] for c in eligible_cases])
        output['diagnostics'][split] = {name:arrays[name] for name in required if name.startswith('diagnostic_')}
        output['diagnostics'][split]['row_index'] = split_rows
    require(len(output['train']['family_indices']) >= 2 and len(output['validation']['eligible_case_ids']) >= 1,
            'Insufficient eligible training-family or validation coverage')
    require(not (set(output['train']['family_indices']) & set(output['validation']['family_indices'])),
            'Eligible training/validation family leakage')
    initial_features = []
    for split in SPLITS:
        diagnostic = output['diagnostics'][split]
        for row in diagnostic['row_index']:
            if integer(row['control']) != 1:
                continue
            vector = diagnostic['diagnostic_X'][integer(row['diagnostic_row'])]
            for previous_id, previous in initial_features:
                require(float(np.max(np.abs(vector-previous))) > 1e-6,
                        f'Exported initial feature rows are duplicates: {previous_id}/{row["case_id"]}')
            initial_features.append((row['case_id'], vector))
    require(summary.get('training_rows') == len(output['train']['X'])
            and summary.get('validation_rows') == len(output['validation']['X'])
            and summary.get('eligible_training_families') == len(output['train']['family_indices']),
            'Top-level eligible row/family counts differ')
    for path, checksum in source_hashes.items():
        require(digest(path) == checksum, f'Source changed during validation: {path}')
    output['coverage'] = dict(training_teacher_cases=len(output['train']['eligible_case_ids']),
        training_teacher_families=len(output['train']['family_indices']),
        training_target_rows=len(output['train']['X']),
        training_diagnostic_cases=8, training_diagnostic_rows=800,
        validation_teacher_cases=len(output['validation']['eligible_case_ids']),
        validation_target_rows=len(output['validation']['X']),
        validation_diagnostic_cases=2, validation_diagnostic_rows=200,
        reserved_test_cases=4, reserved_test_rows=0,
        bias_note='Imitation targets cover eligible successful teachers only; all recording-valid failures remain diagnostic. This is selection bias, not evidence of success on all starts.')
    return output

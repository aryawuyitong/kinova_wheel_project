"""Read-only recovery of the existing all-TRAIN-family grasp mean.

This module performs saved-array arithmetic only. Development labels, live
wheel poses, contact values and success flags never fit the constant.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run_runtime_baseline import digest, read, require

FULL_BUDGET_SHA = '2bd4bf21aea7e2f9f540ae23ad9b3422a395b88019c7b7086f2ed5cc1c74ffce'
TRAINING_MEAN7 = [-0.06884630893344937, 0.0003042434140643078, 0.010129532800184651,
    0.2936330642907769, 0.6829140106600499, 0.34869119061576453, 0.5708086642530701]
TRAINING_MEAN_POSE_SHA256 = '1c6952acff464360d2b93ccbf849a7a72d92a901a791360e52ab0bacdc711327'
CALIBRATION_SOURCE_NAMES = ('prepared_data.npz', 'per_row_predictions.csv', 'split_index.csv', 'summary.json')


def pose_sha256(pose):
    return hashlib.sha256(json.dumps(list(pose), separators=(',', ':'), allow_nan=False).encode('ascii')).hexdigest()


def family_weighted_mean(grasp7, case_ids):
    """Equal weight per TRAIN family; Markley quaternion mean with pinned sign."""
    truth = np.asarray(grasp7, dtype=float)
    cases = [str(case) for case in case_ids]
    require(truth.shape == (len(cases), 7) and len(cases) > 0 and np.isfinite(truth).all(),
        'Expected finite TRAIN grasp labels and family identities')
    counts = Counter(cases)
    weights = np.asarray([1. / (len(counts) * counts[case]) for case in cases], dtype=np.float64)
    quaternions = truth[:, 3:]
    require(np.all(np.abs(np.linalg.norm(quaternions, axis=1)-1.) < 1e-3), 'Nonunit TRAIN label quaternion')
    _, vectors = np.linalg.eigh(np.einsum('n,ni,nj->ij', weights, quaternions, quaternions))
    mean_q = vectors[:, -1]
    if np.dot(mean_q, quaternions[0]) < 0.:
        mean_q = -mean_q
    return np.r_[(weights[:, None] * truth[:, :3]).sum(axis=0), mean_q]


def recover_training_mean(full_budget_job):
    """Validate the pinned source and independently recompute all 1,600 rows."""
    root = Path(full_budget_job)
    index = root / 'full_budget_files.sha256'
    require(digest(index) == FULL_BUDGET_SHA, 'The all-TRAIN source snapshot differs')
    entries = {}
    for line in index.read_text(encoding='ascii').splitlines():
        require(line[64:66] == '  ' and line[66:] not in entries, 'Malformed or duplicate full-budget source entry')
        entries[line[66:]] = line[:64]
    bound = {}
    for name in CALIBRATION_SOURCE_NAMES:
        path = root / 'fit' / name
        require(entries.get('fit/' + name) == digest(path), 'TRAIN calibration source differs: ' + name)
        bound[name] = digest(path)
    # Only TRAIN keys are accessed. NPZ validation and V2 labels are not read.
    with np.load(root / 'fit/prepared_data.npz', allow_pickle=False) as data:
        truth = np.asarray(data['train_true_grasp7'], dtype=float)
        cases = data['train_case_ids'].tolist()
        controls = data['train_controls'].tolist()
        cohorts = data['train_cohort'].tolist()
    require(truth.shape == (1600, 7) and len(cases) == len(controls) == len(cohorts) == 1600,
        'Expected all 1,600 original TRAIN labels')
    counts = Counter(str(case) for case in cases)
    require(len(counts) == 8 and set(counts.values()) == {200}
        and all(case.startswith('train_') for case in counts), 'Expected eight complete TRAIN families')
    keys = [(str(case), str(cohort), int(control)) for case, cohort, control in zip(cases, cohorts, controls)]
    expected = {(case, cohort, control) for case in counts for cohort in ('teacher', 'runtime')
        for control in range(1, 101)}
    require(len(set(keys)) == 1600 and set(keys) == expected, 'TRAIN family/cohort/control coverage differs')
    recomputed = family_weighted_mean(truth, cases)
    mean_rows = []
    train_labels = {}
    with (root / 'fit/per_row_predictions.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method'] != 'train_mean_grasp':
                continue
            # Development predictions are checked for constancy; their labels
            # are deliberately never decoded or used for calibration.
            pose = np.asarray(json.loads(row['predicted_grasp_p_qwxyz']), dtype=float)
            require(pose.shape == (7,) and np.isfinite(pose).all(), 'Invalid archived mean prediction')
            mean_rows.append(pose)
            if row['split'] == 'train':
                key = (row['case'], row['cohort'], int(row['control']))
                require(key not in train_labels, 'Duplicate TRAIN mean label row')
                train_labels[key] = np.asarray(json.loads(row['true_grasp_offline_label_p_qwxyz']), dtype=float)
    require(len(mean_rows) == 2000 and set(train_labels) == expected, 'Archived mean prediction coverage differs')
    first = mean_rows[0]
    require(all(np.array_equal(pose, first) for pose in mean_rows), 'Existing mean baseline is not constant')
    require(np.array_equal(first, np.asarray(TRAINING_MEAN7)) and pose_sha256(first.tolist()) == TRAINING_MEAN_POSE_SHA256,
        'The prespecified existing TRAIN mean differs')
    require(all(np.array_equal(train_labels[key], label) for key, label in zip(keys, truth)),
        'TRAIN NPZ and independently archived CSV labels differ')
    difference = float(np.max(np.abs(recomputed-first)))
    require(difference <= 1e-12, 'Independent family-weighted mean differs from existing baseline')
    summary = read(root / 'fit/summary.json')
    require(summary['train_rows'] == 1600 and summary['train_cases'] == 8
        and summary['teacher_train_rows'] == summary['runtime_train_rows'] == 800
        and summary['all_original_training_task_failures_included'] is True
        and summary['training_task_failure_cases'] == 5
        and summary['validation_used_for_optimizer_updates'] is False
        and np.array_equal(np.asarray(summary['training_mean_grasp7']), first),
        'Pinned TRAIN coverage or failure retention differs')
    return dict(schema_version=1, status='verified_existing_training_mean',
        source_full_budget_job=str(root), source_snapshot_sha256=FULL_BUDGET_SHA,
        source_files_sha256=bound, source_manifest_sha256=FULL_BUDGET_SHA,
        mean_grasp_tcp_p_qwxyz=first.tolist(), training_mean_pose_sha256=TRAINING_MEAN_POSE_SHA256,
        independently_recomputed_mean_grasp_tcp_p_qwxyz=recomputed.tolist(),
        calibration_recomputation_max_abs=difference, calibration_recomputation_atol=1e-12,
        mean_fit_rows=1600, mean_fit_families=8, mean_fit_cohorts=['teacher', 'runtime'],
        family_row_counts=dict(sorted(counts.items())), all_training_failures_retained=True,
        original_training_task_failure_cases=5, train_csv_labels_match_npz_exactly=True,
        existing_mean_prediction_rows=2000, existing_mean_predictions_identical=True,
        development_used_to_fit_mean=False, development_labels_read_for_mean=False,
        live_wheel_state_used_for_calibration=False, all_rows_retained_without_outcome_filtering=True,
        fitting='Equal total weight per TRAIN family; weighted arithmetic translation and Markley quaternion mean; sign matches first TRAIN quaternion',
        output_source='Exact seven values of first archived train_mean_grasp prediction; recomputation verifies identity',
        uncertainty_scope='One fixed nominal TRAIN mean point; no bounded range or hardware safety guarantee',
        optimizer_updates=0)


def build_training_mean_estimator(calibration):
    """Use the unchanged FixedGraspEstimator with the exact archived constant."""
    from runtime_grasp_estimator import FixedGraspEstimator
    values = calibration['mean_grasp_tcp_p_qwxyz']
    require(pose_sha256(values) == TRAINING_MEAN_POSE_SHA256 and values == TRAINING_MEAN7,
        'Unexpected runtime TRAIN mean constant')
    estimator = FixedGraspEstimator(values)
    require(np.allclose(estimator.calibration7, values, rtol=0, atol=1e-15),
        'Fixed estimator changed the TRAIN mean')
    # scipy may round an already unit quaternion while composing zero rotation.
    # Preserve the exact archived seven values for every logged fixed estimate.
    estimator.calibration7 = np.asarray(values, dtype=float).copy()
    estimator.estimator_kind = 'training_mean'
    return estimator

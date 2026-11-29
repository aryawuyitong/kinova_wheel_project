"""Frozen causal grasp estimator for a user-run development diagnostic.

Only the existing 90-dimensional feature packet is accepted. The pose network
uses its first 84 coordinates and cannot inspect the current PPO proposal,
evaluation wheel truth, contact, phase, case identity or a success predicate.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

POSE_MODEL_SHA256 = 'ef283eed08e3400cee96f6c34908def79e229984595ee4c581d3e311a65003cb'
POSE_INPUT_DIMENSION = 84


def pose_features_from_features90(features90):
    """Copy the allowed prefix; deliberately do not test or use the last six."""
    try:
        values = np.asarray(features90, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError('Expected a numeric 90-dimensional feature packet') from error
    if values.shape != (90,):
        raise ValueError('Expected the existing 90-dimensional feature packet')
    prefix = values[:POSE_INPUT_DIMENSION].copy()
    if not np.isfinite(prefix).all():
        raise ValueError('Nonfinite permitted pose features')
    return prefix


def grasp_from_residual(calibration7, residual6):
    """Apply TCP translation in mm and right-relative rotation in degrees."""
    calibration = np.asarray(calibration7, dtype=float)
    residual = np.asarray(residual6, dtype=float)
    if calibration.shape != (7,) or residual.shape != (6,):
        raise ValueError('Expected a seven-value calibration and six pose residuals')
    if not np.isfinite(calibration).all() or not np.isfinite(residual).all():
        raise ValueError('Nonfinite grasp calibration or residual')
    if abs(float(np.linalg.norm(calibration[3:]))-1.) > 1e-3:
        raise ValueError('Calibration quaternion is not unit wxyz')
    rotation = (Rotation.from_quat(calibration[3:], scalar_first=True)
                * Rotation.from_rotvec(np.radians(residual[3:])))
    return np.r_[calibration[:3]+residual[:3]/1000., rotation.as_quat(scalar_first=True)]


class RuntimeGraspEstimator:
    """Load the pinned CPU model without changing its parameters or statistics."""

    estimator_kind = 'frozen_learned_grasp_mlp'
    pose_model_used_for_control = True

    def __init__(self, checkpoint_path, *, support_npz=None):
        # The frozen worker changes sys.path. Select the reviewed sibling model
        # file explicitly rather than importing a similarly named project file.
        source = Path(__file__).resolve().with_name('grasp_pose_model.py')
        module_name = '_kinova_estimated_feedback_grasp_model'
        if module_name in sys.modules:
            module = sys.modules[module_name]
            if Path(module.__file__).resolve() != source:
                raise ValueError('A different grasp-model source was already imported')
        else:
            spec = importlib.util.spec_from_file_location(module_name, source)
            if spec is None or spec.loader is None:
                raise ValueError('Cannot load the reviewed sibling grasp-model source')
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        load_model, predict = module.load_model, module.predict

        checkpoint = Path(checkpoint_path)
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != POSE_MODEL_SHA256:
            raise ValueError('The frozen full-budget pose checkpoint differs')
        self.model, payload = load_model(checkpoint)
        if payload.get('selected_epoch') != 1405:
            raise ValueError('The selected full-budget pose epoch differs')
        self.calibration7 = np.asarray(payload['calibration7'], dtype=float)
        grasp_from_residual(self.calibration7, np.zeros(6))
        self._predict = lambda x: predict(self.model, np.asarray(x, dtype=np.float32)[None, :])[0]
        self._input_mean = self.model.input_mean.detach().cpu().numpy().copy()
        self._input_scale = self.model.input_scale.detach().cpu().numpy().copy()
        self._active = self.model.active_features.detach().cpu().numpy().copy()
        self._support_low = self._support_high = self._support_normalized = None
        if support_npz is not None:
            # No labels, validation rows or case identities are loaded here.
            with np.load(Path(support_npz), allow_pickle=False) as archive:
                training = np.asarray(archive['train_X'], dtype=np.float64)
            if training.shape != (1600, POSE_INPUT_DIMENSION) or not np.isfinite(training).all():
                raise ValueError('Expected the frozen 1600-row TRAIN feature support')
            self._support_low, self._support_high = training.min(axis=0), training.max(axis=0)
            self._support_normalized = np.where(self._active,
                (training-self._input_mean)/self._input_scale, 0.)

    def input_support(self, prefix):
        if self._support_low is None:
            return dict(available=False, used_for_action_admission=False,
                        scope='No runtime support acceptance threshold is introduced')
        outside = (prefix < self._support_low) | (prefix > self._support_high)
        previous = np.array([lag*28+j for lag in range(3) for j in range(20, 26)])
        normalized = np.where(self._active,
            (prefix-self._input_mean)/self._input_scale, 0.)
        distance = np.sqrt(np.mean((self._support_normalized-normalized)**2, axis=1))
        return dict(available=True, any_feature_outside_training_axis_ranges=bool(outside.any()),
            outside_feature_count=int(outside.sum()), outside_feature_indices=np.flatnonzero(outside).tolist(),
            previous_command_outside_training_axis_ranges=bool(outside[previous].any()),
            nearest_training_normalized_rms=float(distance.min()),
            rms_definition='RMS over all 84 training-standardized coordinates; inactive coordinates are zero',
            used_for_action_admission=False,
            scope='Descriptive training support only; not an OOD probability or safety certificate')

    def estimate(self, features90):
        prefix = pose_features_from_features90(features90)
        started = perf_counter()
        residual = np.asarray(self._predict(prefix), dtype=float)
        inference_ms = 1000.*(perf_counter()-started)
        grasp = grasp_from_residual(self.calibration7, residual)
        return dict(grasp_p_qwxyz=grasp.tolist(), residual_mm_deg=residual.tolist(),
            pose_features84=prefix.tolist(), feature_dimension=POSE_INPUT_DIMENSION,
            pose_model_sha256=POSE_MODEL_SHA256, selected_epoch=1405,
            estimator_kind=self.estimator_kind, pose_model_used_for_control=True,
            learned_pose_used=True, pose_model_inference_ms=inference_ms,
            input_support=self.input_support(prefix),
            output_units='TCP translation in mm; right-relative rotation vector in degrees',
            ground_truth_used_for_estimation=False, current_ppo_proposal_used_for_estimation=False,
            uncertainty_scope='Point estimate only; no OOF envelope or robust range certificate')


class FixedGraspEstimator:
    """Shared nominal-screen baseline using only the original fixed calibration.

    The 84D prefix is validated and logged for audit parity. Its numeric values
    do not affect the returned grasp and no learned model is loaded or used.
    """

    estimator_kind = 'fixed_calibration'
    pose_model_used_for_control = False

    def __init__(self, calibration):
        if isinstance(calibration, dict):
            source = calibration['calibration']
            calibration = [*source['position_TCP_W_m'], *source['quaternion_TCP_W_wxyz']]
        self.calibration7 = grasp_from_residual(calibration, np.zeros(6))

    def estimate(self, features90):
        prefix = pose_features_from_features90(features90)
        return dict(grasp_p_qwxyz=self.calibration7.tolist(), residual_mm_deg=[0.]*6,
            pose_features84=prefix.tolist(), feature_dimension=POSE_INPUT_DIMENSION,
            pose_model_sha256=None, selected_epoch=None,
            estimator_kind=self.estimator_kind, pose_model_used_for_control=False,
            learned_pose_used=False, pose_model_inference_ms=None,
            input_support=dict(available=False, used_for_action_admission=False,
                scope='Fixed calibration output does not depend on feature values'),
            output_units='Fixed original calibration in metres and wxyz; zero learned pose residual',
            ground_truth_used_for_estimation=False, current_ppo_proposal_used_for_estimation=False,
            uncertainty_scope='Fixed point calibration only; no residual-envelope or robust guarantee')


# The runner may use this descriptive alias; both names denote the same baseline.
ConstantGraspEstimator = FixedGraspEstimator

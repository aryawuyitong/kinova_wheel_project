#!/usr/bin/env python3
"""CPU residual component shared by training and later closed-loop integration.

This predicts a normalized six-arm correction. It is not a collision detector,
runtime pose estimator, final guard, recovery controller or safety guarantee.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

INPUT_DIM = 90
ACTION_DIM = 6
HIDDEN_DIM = 32
CHECKPOINT_SHA = 'cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf'


def family_weights(size, family_indices):
    result = np.zeros(size, dtype=np.float64)
    coverage = np.zeros(size, dtype=np.int64)
    if not family_indices:
        raise ValueError('No training families')
    for indices in family_indices.values():
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0 or np.any(indices < 0) or np.any(indices >= size):
            raise ValueError('Invalid family row indices')
        np.add.at(coverage, indices, 1)
        result[indices] += 1. / (len(family_indices) * len(indices))
    if not np.all(coverage == 1) or not np.isclose(result.sum(), 1.) or not np.all(result > 0):
        raise ValueError('Families must cover each teacher row exactly once')
    return result


def fit_normalizer(training_x, family_indices):
    x = np.asarray(training_x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != INPUT_DIM or not np.isfinite(x).all():
        raise ValueError('Expected finite training-only 90D input')
    weights = family_weights(len(x), family_indices)
    mean = (weights[:, None] * x).sum(axis=0)
    variance = (weights[:, None] * (x - mean)**2).sum(axis=0)
    scale = np.maximum(np.sqrt(np.maximum(variance, 0.)), 1e-3)
    active = np.ptp(x, axis=0) > 1e-8
    return mean.astype(np.float32), scale.astype(np.float32), active


class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('input_mean', torch.zeros(INPUT_DIM))
        self.register_buffer('input_scale', torch.ones(INPUT_DIM))
        self.register_buffer('active_features', torch.ones(INPUT_DIM, dtype=torch.bool))
        self.network = nn.Sequential(nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.Tanh(),
                                     nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.Tanh(),
                                     nn.Linear(HIDDEN_DIM, ACTION_DIM))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def set_normalizer(self, mean, scale, active):
        with torch.no_grad():
            self.input_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
            self.input_scale.copy_(torch.as_tensor(scale, dtype=torch.float32))
            self.active_features.copy_(torch.as_tensor(active, dtype=torch.bool))

    def normalized(self, x):
        if x.ndim < 1 or x.shape[-1] != INPUT_DIM:
            raise ValueError('Expected 90 features in the saved contract order')
        if not bool(torch.isfinite(x).all()):
            raise ValueError('Runtime features must be finite')
        z = (x - self.input_mean) / self.input_scale
        return torch.where(self.active_features, z, torch.zeros_like(z))

    def forward(self, x):
        return self.network(self.normalized(x))

    def arm_action(self, x):
        return (x[..., -ACTION_DIM:] + self(x)).clamp(-1., 1.)


def load_component(checkpoint, expected_feature_contract_sha256=None):
    """Load safe tensor/primitive state on CPU; validate integration convention."""
    payload = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
    if payload.get('schema_version') != 1 or payload.get('kind') != 'learned_arm_residual_mlp':
        raise ValueError('Unexpected residual checkpoint format')
    if payload.get('frozen_ppo_checkpoint_sha256') != CHECKPOINT_SHA:
        raise ValueError('Frozen PPO identity differs')
    if payload.get('input_dimension') != INPUT_DIM or payload.get('output_dimension') != ACTION_DIM:
        raise ValueError('Learned component dimensions differ')
    if expected_feature_contract_sha256 is not None and payload.get('feature_contract_sha256') != expected_feature_contract_sha256:
        raise ValueError('Feature contract SHA differs')
    if payload.get('selected_epoch', 0) < 1:
        raise ValueError('Checkpoint contains no trained optimizer update')
    model = ResidualMLP().cpu().eval()
    model.load_state_dict(payload['model_state_dict'], strict=True)
    if not all(bool(torch.isfinite(tensor).all()) for tensor in model.state_dict().values()
               if tensor.is_floating_point()):
        raise ValueError('Nonfinite learned state')
    if not bool((model.input_scale >= 1e-3).all()):
        raise ValueError('Invalid training normalization scale')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, payload


def checkpoint_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

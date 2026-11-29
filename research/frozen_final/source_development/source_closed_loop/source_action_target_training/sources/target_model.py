#!/usr/bin/env python3
"""Proposal-independent teacher action target; not a safety certificate."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

INPUT_DIM = 84
OUTPUT_DIM = 6
HIDDEN_DIM = 32
MODEL_KIND = 'runtime_history_absolute_arm_target_mlp'
MODEL_VERSION = 'proposal_independent_action_target_v1'
PARAMETER_COUNT = 3974


def family_weights(size, family_indices):
    weights = np.zeros(size, dtype=np.float64)
    covered = np.zeros(size, dtype=np.int64)
    if not family_indices:
        raise ValueError('No training families')
    for indices in family_indices.values():
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0 or np.any(indices < 0) or np.any(indices >= size):
            raise ValueError('Invalid family indices')
        np.add.at(covered, indices, 1)
        weights[indices] += 1. / (len(family_indices) * len(indices))
    if not np.all(covered == 1) or not np.isclose(weights.sum(), 1.):
        raise ValueError('Family indices must cover each row once')
    return weights


def fit_normalizer(x, family_indices):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != INPUT_DIM or not np.isfinite(x).all():
        raise ValueError('Expected finite TRAIN-only 84D features')
    weights = family_weights(len(x), family_indices)
    mean = (weights[:, None] * x).sum(0)
    variance = (weights[:, None] * (x - mean) ** 2).sum(0)
    return mean.astype(np.float32), np.maximum(np.sqrt(np.maximum(variance, 0.)), 1e-3).astype(np.float32), np.ptp(x, axis=0) > 1e-8


class ActionTargetMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('input_mean', torch.zeros(INPUT_DIM))
        self.register_buffer('input_scale', torch.ones(INPUT_DIM))
        self.register_buffer('active_features', torch.ones(INPUT_DIM, dtype=torch.bool))
        self.network = nn.Sequential(nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.Tanh(),
                                     nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.Tanh(),
                                     nn.Linear(HIDDEN_DIM, OUTPUT_DIM))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def set_normalizer(self, mean, scale, active):
        with torch.no_grad():
            self.input_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
            self.input_scale.copy_(torch.as_tensor(scale, dtype=torch.float32))
            self.active_features.copy_(torch.as_tensor(active, dtype=torch.bool))

    def normalized(self, x):
        if x.ndim < 1 or x.shape[-1] != INPUT_DIM or not bool(torch.isfinite(x).all()):
            raise ValueError('Expected finite 84D runtime history; current proposal is excluded')
        return torch.where(self.active_features, (x - self.input_mean) / self.input_scale, torch.zeros_like(x))

    def forward(self, x):
        return self.network(self.normalized(x))

    def action(self, x):
        return self(x).clamp(-1., 1.)

    def residual(self, x, proposal):
        target = self.action(x)
        if proposal.shape != target.shape or not bool(torch.isfinite(proposal).all()) or bool((proposal.abs() > 1.000001).any()):
            raise ValueError('Expected bounded matching current arm proposal')
        return target - proposal


def load_target(path, expected_dataset_snapshot=None):
    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    if payload.get('schema_version') != 1 or payload.get('kind') != MODEL_KIND or payload.get('method_version') != MODEL_VERSION:
        raise ValueError('Unexpected action target checkpoint')
    if payload.get('input_dimension') != INPUT_DIM or payload.get('output_dimension') != OUTPUT_DIM or payload.get('parameter_count') != PARAMETER_COUNT:
        raise ValueError('Action target dimensions or architecture differ')
    if expected_dataset_snapshot is not None and payload.get('dataset_snapshot_sha256') != expected_dataset_snapshot:
        raise ValueError('Action target dataset identity differs')
    if payload.get('selected_epoch', 0) < 1:
        raise ValueError('No trained model selected')
    model = ActionTargetMLP().cpu().eval()
    model.load_state_dict(payload['model_state_dict'], strict=True)
    if not all(bool(torch.isfinite(t).all()) for t in model.state_dict().values() if t.is_floating_point()) or not bool((model.input_scale >= 1e-3).all()):
        raise ValueError('Invalid action target parameters or normalization')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, payload

"""Turn a proposer-independent learned arm target into the existing residual API.

The neural model receives the 84D causal state/history prefix only. The final
six current-proposal coordinates are used solely for explicit subtraction.
This does not remove history distribution shift or certify an admitted action.
"""
from __future__ import annotations

import copy
import torch
from torch import nn

ADAPTER_SPEC=dict(version='proposer_independent_state_target_to_residual_v1',
    wrapper_input_dimension=90,neural_input_dimension=84,arm_action_dimension=6,
    neural_condition='Existing causal TCP, joint and previously executed-action histories; no current proposal',
    bounded_target='Clamp the neural absolute arm target to [-1,1]',
    returned_residual='bounded_target - current_proposal',
    residual_clipped=False,residual_possible_range=[-2.,2.],
    reconstructed_candidate='clip(current_proposal + returned_residual, -1, 1)',
    identity_scope='At identical causal history, the learned candidate is independent of the current proposer up to floating-point rounding',
    unchanged='Existing candidate checks, ordering, phase logic, calibration, fallback and terminal behavior',
    not_established=['Closed-loop success','History/state distribution coverage','Safety guarantee'])


def require(value,message):
    if not value:raise ValueError(message)


def residual_from_target(absolute_target6,current_proposal6):
    """Return the algebraic residual without clipping that residual itself."""
    require(isinstance(absolute_target6,torch.Tensor) and isinstance(current_proposal6,torch.Tensor)
        and absolute_target6.shape==current_proposal6.shape and absolute_target6.ndim>=1
        and absolute_target6.shape[-1]==6,'Expected matching six-arm target/proposal tensors')
    require(absolute_target6.is_floating_point() and current_proposal6.is_floating_point()
        and bool(torch.isfinite(absolute_target6).all()) and bool(torch.isfinite(current_proposal6).all()),
        'Targets and proposals must be finite floating-point values')
    require(bool((current_proposal6.abs()<=1.).all()),'Current arm proposal exceeds the normalized wrapper bounds')
    return absolute_target6.clamp(-1.,1.)-current_proposal6


class ActionTargetResidualAdapter(nn.Module):
    def __init__(self,target_model):
        super().__init__()
        require(isinstance(target_model,nn.Module),'Expected a learned target module')
        self.target_model=target_model.eval()
        self.last_record=None

    @staticmethod
    def adapter_spec():return copy.deepcopy(ADAPTER_SPEC)

    @torch.inference_mode()
    def forward(self,features90):
        require(isinstance(features90,torch.Tensor) and features90.ndim==2
            and features90.shape[1]==90 and features90.is_floating_point()
            and bool(torch.isfinite(features90).all()),'Expected finite [batch,90] runtime features')
        history=features90[:,:84]
        proposal=features90[:,84:90]
        # The target model owns TRAIN-only normalization. Do not normalize twice.
        target=self.target_model(history)
        require(tuple(target.shape)==(features90.shape[0],6),'Target model returned an invalid shape')
        residual=residual_from_target(target,proposal)
        bounded=target.clamp(-1.,1.)
        self.last_record=dict(batch_size=features90.shape[0],neural_input_dimension=84,
            pre_clip_target6=target.detach().cpu().tolist(),bounded_target6=bounded.detach().cpu().tolist(),
            current_proposal6=proposal.detach().cpu().tolist(),residual6=residual.detach().cpu().tolist(),
            residual_clipped=False)
        return residual

    @torch.inference_mode()
    def arm_action(self,features90):
        residual=self(features90)
        return (features90[:,84:90]+residual).clamp(-1.,1.)


def load_action_target_component(checkpoint_path,expected_dataset_snapshot=None):
    """Load a target checkpoint through its explicit loader, then wrap its API."""
    from target_model import load_target
    model,payload=load_target(checkpoint_path,expected_dataset_snapshot=expected_dataset_snapshot)
    return ActionTargetResidualAdapter(model).eval(),payload

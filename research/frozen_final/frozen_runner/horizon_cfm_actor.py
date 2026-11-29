"""Extend only the frozen CFM actor's sequential budget guard to110.

The original initial_noise_for_control and euler_proposal functions are reused
unchanged. Weight loading, conditioning, normalization and32 Euler steps match.
"""
from __future__ import annotations
import copy
from time import perf_counter
import torch
from cfm_actor_adapter import CFMProposalActor
from cfm_model import euler_proposal,initial_noise_for_control,require
from horizon_session import HORIZON

class HorizonCFMProposalActor(CFMProposalActor):
    @torch.inference_mode()
    def forward(self,observation):
            require(isinstance(observation,torch.Tensor) and tuple(observation.shape)==(1,7)
                and bool(torch.isfinite(observation).all()),'CFM condition must be one finite native TCP observation')
            control=self.control_provider()
            require(type(control) is int and control==self.calls+1 and 1<=control<=HORIZON,
                'CFM proposal control is duplicate, skipped or out of the 110-control sensitivity budget')
            started=perf_counter()
            noise=initial_noise_for_control(control,base_seed=785000)
            generated=euler_proposal(self.model,observation,self.normalization,noise,steps=32)
            record=dict(control=control,native_observation7=observation.detach().cpu().reshape(-1).tolist(),
                noise_seed=785000+control,initial_noise7=noise.reshape(-1).tolist(),
                pre_clip_action7=generated['pre_clip_action'].detach().cpu().reshape(-1).tolist(),
                clipped_proposal7=generated['action'].detach().cpu().reshape(-1).tolist(),
                model_inference_ms=1000*(perf_counter()-started))
            self.calls+=1;self.last_record=copy.deepcopy(record)
            if self.on_proposal is not None:self.on_proposal(copy.deepcopy(record))
            # The unchanged Session clamps this raw output and records both forms.
            return generated['pre_clip_action']

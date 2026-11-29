"""Small observation-conditioned flow policy, separate from the safety filter.

This is a plain conditional flow-matching implementation, not PointFlowMatch,
an RL algorithm, a control barrier function, or a certified safe controller.
"""
from __future__ import annotations

import torch
from torch import nn

MODEL_SPEC = dict(kind='native_tcp_conditional_action_flow_v1', observation_dimension=7,
    action_dimension=7, time_dimension=1, hidden_dimensions=[64,64], activation='Tanh',
    input_order=['standardized_observation_7','time_1','standardized_action_state_7'],
    trainable_parameters=5639)
SAMPLING_SPEC = dict(kind='explicit_euler', steps=32, times='k/32 for k=0,...,31',
    initial_distribution='Independent standard normal action coordinates',
    runtime_noise_base_seed=785000,
    runtime_noise_schedule='A fresh torch CPU generator with seed base_seed+control for each one-based control; common schedule across matched CFM variants',
    output='Inverse TRAIN action standardization, then clip each wrapper coordinate to [-1,1]',
    interpretation='One deterministic seeded sample, not the conditional mean')


def require(value, message):
    if not value:
        raise ValueError(message)


class ConditionalVectorField(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(15,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,7))

    def forward(self, observation, time, action_state):
        require(observation.ndim==action_state.ndim==2 and observation.shape==action_state.shape
            and observation.shape[1]==7, 'Expected matched [batch,7] observation and action-state tensors')
        require(time.ndim==2 and time.shape==(observation.shape[0],1), 'Expected [batch,1] time tensor')
        return self.network(torch.cat((observation,time,action_state),dim=-1))


def conditional_path(noise, target, time):
    """Independent Gaussian-to-data straight path and its exact pairwise velocity."""
    require(noise.shape==target.shape and target.ndim==2 and target.shape[1]==7,
        'Expected matched [batch,7] path endpoints')
    require(time.shape==(target.shape[0],1), 'Expected [batch,1] path times')
    return (1.-time)*noise+time*target, target-noise


def flow_matching_loss(model, observation, target, *, noise=None, time=None, generator=None):
    if noise is None:
        noise=torch.randn(target.shape,dtype=target.dtype,device=target.device,generator=generator)
    if time is None:
        time=torch.rand((target.shape[0],1),dtype=target.dtype,device=target.device,generator=generator)
    point, velocity=conditional_path(noise,target,time)
    predicted=model(observation,time,point)
    return torch.mean((predicted-velocity)**2)


def normalization_tensors(normalization, *, dtype, device):
    result={}
    for key in ('obs_mean','obs_scale','action_mean','action_scale'):
        value=torch.as_tensor(normalization[key],dtype=dtype,device=device)
        require(value.shape==(7,) and bool(torch.isfinite(value).all()), 'Invalid normalization: '+key)
        if key.endswith('scale'):
            require(bool((value>0).all()), 'Normalization scales must be positive')
        result[key]=value
    return result


def fixed_initial_noise(count, seed):
    """CPU-generated fixed per-row noise; save actual vectors with predictions."""
    require(type(count) is int and count>0 and type(seed) is int, 'Invalid noise count or seed')
    generator=torch.Generator(device='cpu').manual_seed(seed)
    return torch.randn((count,7),generator=generator,dtype=torch.float32)


def initial_noise_for_control(control, *, base_seed=785000):
    """Branch-independent one-control noise for future paired policy rollouts."""
    require(type(control) is int and control>=1 and type(base_seed) is int,
        'Expected a one-based control and integer base seed')
    return fixed_initial_noise(1,base_seed+control)


@torch.inference_mode()
def euler_proposal(model, observation, normalization, initial_noise, *, steps=32):
    require(type(steps) is int and steps>0, 'Euler step count must be positive')
    require(observation.ndim==2 and observation.shape[1]==7 and initial_noise.shape==observation.shape,
        'Expected matched observation and initial-noise [batch,7] tensors')
    require(bool(torch.isfinite(observation).all()) and bool(torch.isfinite(initial_noise).all()),
        'Nonfinite policy input or noise')
    scale=normalization_tensors(normalization,dtype=observation.dtype,device=observation.device)
    condition=(observation-scale['obs_mean'])/scale['obs_scale']
    state=initial_noise.to(device=observation.device,dtype=observation.dtype).clone()
    for k in range(steps):
        time=torch.full((observation.shape[0],1),k/steps,dtype=observation.dtype,device=observation.device)
        state=state+model(condition,time,state)/steps
    raw=state*scale['action_scale']+scale['action_mean']
    require(bool(torch.isfinite(raw).all()), 'Nonfinite generated action')
    return dict(standardized_action=state,pre_clip_action=raw,action=torch.clamp(raw,-1.,1.))


def load_policy(checkpoint_path, *, device='cpu'):
    """Load only an explicit CFM policy checkpoint; never load simulator state."""
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    require(checkpoint['schema_version']==1 and checkpoint['model_spec']==MODEL_SPEC
        and checkpoint['sampling_spec']==SAMPLING_SPEC, 'CFM model or sampling contract differs')
    model=ConditionalVectorField()
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    model=model.to(device).eval()
    return model,checkpoint['normalization'],checkpoint

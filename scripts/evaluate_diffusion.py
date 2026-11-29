"""Evaluate a trained fixed-wheel Diffusion Policy on the lab GPU."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import gymnasium as gym
import torch

import kinova_wheel  # noqa: F401 - register the environment and robot
from train_diffusion import CONTROL_MODE, CRITIC_ONLY_DIM, ENV_ID, create_policy, create_scheduler


def actor_observation(observation, expected_dim: int, device: torch.device) -> torch.Tensor:
    state = torch.as_tensor(observation, dtype=torch.float32, device=device)
    if state.ndim != 2 or state.shape[0] != 1 or state.shape[1] != expected_dim + CRITIC_ONLY_DIM:
        raise ValueError(
            f"Expected one full-state observation with {expected_dim + CRITIC_ONLY_DIM} values; "
            f"received shape {tuple(state.shape)}."
        )
    return state[:, :-CRITIC_ONLY_DIM]


@torch.inference_mode()
def sample_actions(
    model: torch.nn.Module,
    scheduler,
    history: deque[torch.Tensor],
    pred_horizon: int,
    act_horizon: int,
    action_dim: int,
    device: torch.device,
) -> torch.Tensor:
    conditioning = torch.stack(tuple(history), dim=1).flatten(start_dim=1)
    sample = torch.randn((1, pred_horizon, action_dim), device=device)
    scheduler.set_timesteps(scheduler.config.num_train_timesteps, device=device)
    for timestep in scheduler.timesteps:
        noise = model(sample, timestep, global_cond=conditioning)
        sample = scheduler.step(noise, timestep, sample).prev_sample
    start = len(history) - 1
    return sample[:, start : start + act_horizon].clamp(-1, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.num_episodes < 1 or args.max_steps < 1:
        raise ValueError("num-episodes and max-steps must be positive.")
    if not torch.cuda.is_available():
        raise RuntimeError("This simulator evaluation requires the authorized CUDA machine.")

    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = checkpoint["config"]
    if config["env_id"] != ENV_ID or config["control_mode"] != CONTROL_MODE:
        raise ValueError("The checkpoint was trained for a different environment or control mode.")
    obs_horizon = int(config["obs_horizon"])
    act_horizon = int(config["act_horizon"])
    pred_horizon = int(config["pred_horizon"])
    obs_dim = int(config["obs_dim"])
    action_dim = int(config["action_dim"])

    from diffusers.training_utils import EMAModel

    model = create_policy(obs_dim, action_dim, obs_horizon, device)
    ema = EMAModel(model.parameters())
    ema.load_state_dict(checkpoint["ema"])
    ema.copy_to(model.parameters())
    model.eval()
    scheduler = create_scheduler()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    env = gym.make(
        ENV_ID,
        num_envs=1,
        obs_mode="state",
        control_mode=CONTROL_MODE,
        sim_backend="physx_cuda",
        render_backend="gpu",
        reconfiguration_freq=1,
    )
    results = []
    try:
        if env.unwrapped.agent.controller.action_space.shape[-1] != action_dim:
            raise ValueError("Checkpoint action dimension does not match the environment.")
        for episode in range(args.num_episodes):
            observation, info = env.reset(seed=args.seed + episode, options={"reconfigure": True})
            state = actor_observation(observation, obs_dim, device)
            history = deque((state.clone() for _ in range(obs_horizon)), maxlen=obs_horizon)
            success_once = False
            success_at_end = False
            steps = 0
            while steps < args.max_steps:
                actions = sample_actions(
                    model, scheduler, history, pred_horizon, act_horizon, action_dim, device
                )
                done = False
                for action in actions.unbind(dim=1):
                    observation, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    if "success" not in info:
                        raise KeyError("The environment did not report a success flag.")
                    success_at_end = bool(torch.as_tensor(info["success"]).any().item())
                    success_once |= success_at_end
                    history.append(actor_observation(observation, obs_dim, device))
                    done = bool(torch.as_tensor(terminated).any().item()) or bool(
                        torch.as_tensor(truncated).any().item()
                    )
                    if done or steps >= args.max_steps:
                        break
                if done:
                    break
            result = {
                "episode": episode,
                "seed": args.seed + episode,
                "steps": steps,
                "success_once": success_once,
                "success_at_end": success_at_end,
            }
            results.append(result)
            print(json.dumps(result), flush=True)
    finally:
        env.close()

    summary = {
        "checkpoint": str(args.checkpoint),
        "num_episodes": len(results),
        "success_once_rate": sum(row["success_once"] for row in results) / len(results),
        "success_at_end_rate": sum(row["success_at_end"] for row in results) / len(results),
        "episodes": results,
    }
    print(json.dumps({key: value for key, value in summary.items() if key != "episodes"}, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

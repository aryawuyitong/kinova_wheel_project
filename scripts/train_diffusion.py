"""Train a state-based diffusion policy from Kinova wheel demonstrations.

This entry point uses the ConditionalUnet1D from the adjacent ManiSkill fork's
Diffusion Policy baseline. It never creates a simulator during offline training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


ENV_ID = "KinovaWheelMountFixed-v1"
CONTROL_MODE = "pd_ee_delta_pose"
CRITIC_ONLY_DIM = 9


class DemoSequences(Dataset):
    """Windows from successful episodes, with the next action at obs_horizon - 1."""

    def __init__(
        self,
        path: Path,
        obs_horizon: int,
        pred_horizon: int,
        observation_kind: str,
        max_demos: int | None,
    ) -> None:
        metadata_path = path.with_suffix(".json")
        if not path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Expected both {path} and {metadata_path}; a PPO checkpoint is not a demonstration dataset."
            )
        metadata = json.loads(metadata_path.read_text())
        env_info = metadata.get("env_info", {})
        if env_info.get("env_id") != ENV_ID:
            raise ValueError(f"Dataset must use {ENV_ID}; found {env_info.get('env_id')!r}.")
        env_kwargs = env_info.get("env_kwargs", {})
        if env_kwargs.get("obs_mode") != "state":
            raise ValueError("Dataset must contain state observations (obs_mode='state').")
        mode = env_kwargs.get("control_mode")
        if mode is None and metadata.get("episodes"):
            mode = metadata["episodes"][0].get("control_mode")
        if mode != CONTROL_MODE:
            raise ValueError(f"Dataset control mode is {mode!r}; expected {CONTROL_MODE!r}.")
        for episode in metadata.get("episodes", []):
            episode_mode = episode.get("control_mode", mode)
            if episode_mode != CONTROL_MODE:
                raise ValueError(f"Episode control mode is {episode_mode!r}; expected {CONTROL_MODE!r}.")

        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.trajectories: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.indices: list[tuple[int, int]] = []
        self.skipped_unsuccessful = 0
        with h5py.File(path, "r") as file:
            keys = sorted(
                (key for key in file if key.startswith("traj_")),
                key=lambda key: int(key.removeprefix("traj_")),
            )
            if not keys:
                raise ValueError("The dataset contains no trajectories.")
            for key in keys:
                group = file[key]
                if "obs" not in group or "actions" not in group or "success" not in group:
                    raise ValueError(f"{key} must contain 'obs', 'actions', and per-step 'success'.")
                if not isinstance(group["obs"], h5py.Dataset):
                    raise ValueError(
                        f"{key}/obs must be a flat state array; replay or export the demonstrations with obs_mode='state'."
                    )
                observations = np.asarray(group["obs"], dtype=np.float32)
                actions = np.asarray(group["actions"], dtype=np.float32)
                success = np.asarray(group["success"])
                if observations.ndim != 2 or actions.ndim != 2:
                    raise ValueError(f"{key}: observations and actions must be 2D arrays.")
                if len(observations) != len(actions) + 1 or len(actions) == 0:
                    raise ValueError(f"{key}: expected T+1 observations and T>0 actions.")
                if success.shape != (len(actions),):
                    raise ValueError(f"{key}: expected one success flag per action.")
                if not bool(success[-1]):
                    self.skipped_unsuccessful += 1
                    continue
                if actions.shape[1] != 6:
                    raise ValueError(f"{key}: expected six end-effector action dimensions.")
                if not np.isfinite(observations).all() or not np.isfinite(actions).all():
                    raise ValueError(f"{key}: observations and actions must be finite.")
                if np.max(np.abs(actions)) > 1.001:
                    raise ValueError(f"{key}: actions must be in the normalized [-1, 1] range.")
                if observation_kind == "full-state":
                    if observations.shape[1] <= CRITIC_ONLY_DIM:
                        raise ValueError(f"{key}: observation is too small to remove critic-only values.")
                    observations = observations[:, :-CRITIC_ONLY_DIM]
                if self.trajectories and (
                    observations.shape[1] != self.trajectories[0][0].shape[1]
                    or actions.shape[1] != self.trajectories[0][1].shape[1]
                ):
                    raise ValueError(f"{key}: dimensions differ from the first trajectory.")
                self.trajectories.append(
                    (torch.from_numpy(observations.copy()), torch.from_numpy(actions.copy()))
                )
                self.indices.extend((len(self.trajectories) - 1, t) for t in range(len(actions)))
                if max_demos is not None and len(self.trajectories) >= max_demos:
                    break

        if not self.trajectories:
            raise ValueError("No successful demonstrations found. Do not train on failed PPO rollouts.")

        self.obs_dim = self.trajectories[0][0].shape[1]
        self.action_dim = self.trajectories[0][1].shape[1]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        trajectory, t = self.indices[index]
        observations, actions = self.trajectories[trajectory]
        obs_indices = torch.arange(t - self.obs_horizon + 1, t + 1).clamp(min=0)
        action_indices = torch.arange(
            t - self.obs_horizon + 1,
            t - self.obs_horizon + 1 + self.pred_horizon,
        )
        valid = (action_indices >= 0) & (action_indices < len(actions))
        action_window = torch.zeros(self.pred_horizon, self.action_dim)
        action_window[valid] = actions[action_indices[valid]]
        return observations[obs_indices], action_window, valid.float()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/diffusion_fixed_wheel"))
    parser.add_argument("--observation-kind", choices=("full-state", "actor"), default="full-state")
    parser.add_argument("--max-demos", type=int)
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--act-horizon", type=int, default=8)
    parser.add_argument("--pred-horizon", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--total-iters", type=int, default=10_000)
    parser.add_argument("--save-freq", type=int, default=1_000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--check-data", action="store_true", help="Validate and summarize demos without training")
    return parser.parse_args()


def create_policy(obs_dim: int, action_dim: int, obs_horizon: int, device: torch.device):
    # The adjacent fork's baseline has no __init__.py, so its editable install
    # does not expose the diffusion_policy namespace through find_packages().
    baseline_root = (
        Path(__file__).resolve().parents[2]
        / "maniskill-ur10e"
        / "examples"
        / "baselines"
        / "diffusion_policy"
    )
    if baseline_root.is_dir() and str(baseline_root) not in sys.path:
        sys.path.insert(0, str(baseline_root))
    from diffusion_policy.conditional_unet1d import ConditionalUnet1D

    return ConditionalUnet1D(
        input_dim=action_dim,
        global_cond_dim=obs_horizon * obs_dim,
        diffusion_step_embed_dim=64,
        down_dims=[64, 128, 256],
        n_groups=8,
    ).to(device)


def create_scheduler():
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

    return DDPMScheduler(
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )


def main() -> None:
    args = parse_args()
    if min(args.obs_horizon, args.act_horizon, args.pred_horizon) < 1:
        raise ValueError("All horizons must be positive.")
    if args.obs_horizon + args.act_horizon - 1 > args.pred_horizon:
        raise ValueError("pred_horizon must cover the observation and action horizons.")
    if args.max_demos is not None and args.max_demos < 1:
        raise ValueError("max_demos must be positive.")
    dataset = DemoSequences(
        args.demo_path,
        args.obs_horizon,
        args.pred_horizon,
        args.observation_kind,
        args.max_demos,
    )
    print(
        f"Loaded {len(dataset.trajectories)} trajectories, {len(dataset)} transitions, "
        f"actor observation dim {dataset.obs_dim}, action dim {dataset.action_dim}; "
        f"skipped {dataset.skipped_unsuccessful} unsuccessful trajectories."
    )
    if args.check_data:
        return
    if min(args.batch_size, args.total_iters, args.save_freq) < 1:
        raise ValueError("batch_size, total_iters, and save_freq must be positive.")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires authorized CUDA compute. Use --check-data for data validation.")

    try:
        from diffusers.training_utils import EMAModel
        model = create_policy(dataset.obs_dim, dataset.action_dim, args.obs_horizon, torch.device("cuda"))
        scheduler = create_scheduler()
    except ImportError as exc:
        raise ImportError(
            "Install the adjacent ManiSkill fork's diffusion_policy baseline and diffusers."
        ) from exc

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    batches = iter(loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    ema = EMAModel(model.parameters(), power=0.75)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["demo_path"] = str(args.demo_path)
    config["output_dir"] = str(args.output_dir)
    config.update(env_id=ENV_ID, control_mode=CONTROL_MODE, obs_dim=dataset.obs_dim, action_dim=dataset.action_dim)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    for step in range(1, args.total_iters + 1):
        try:
            obs, actions, valid = next(batches)
        except StopIteration:
            batches = iter(loader)
            obs, actions, valid = next(batches)
        obs, actions, valid = obs.cuda(), actions.cuda(), valid.cuda()
        noise = torch.randn_like(actions)
        timesteps = torch.randint(0, 100, (len(actions),), device="cuda")
        noisy_actions = scheduler.add_noise(actions, noise, timesteps)
        predicted_noise = model(noisy_actions, timesteps, global_cond=obs.flatten(start_dim=1))
        loss = ((predicted_noise - noise).square() * valid.unsqueeze(-1)).sum()
        loss = loss / (valid.sum() * dataset.action_dim)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.step(model.parameters())
        if step == 1 or step % 100 == 0:
            print(f"step={step} loss={loss.item():.6f}", flush=True)
        if step % args.save_freq == 0 or step == args.total_iters:
            torch.save(
                {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "config": config},
                args.output_dir / f"checkpoint_{step}.pt",
            )


if __name__ == "__main__":
    main()

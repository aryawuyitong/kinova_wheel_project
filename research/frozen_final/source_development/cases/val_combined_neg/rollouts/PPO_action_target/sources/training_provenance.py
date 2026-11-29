"""Record PPO provenance without changing the raw state-dict checkpoint format.

This module deliberately uses only the standard library so its metadata checks
can run before importing a simulator or allocating a GPU.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any


SCHEMA_VERSION = 1
_DISPLAY_ONLY_KEYS = {
    "diagnostic_cameras", "enable_diagnostic_cameras", "camera_profile",
}


def json_value(value: Any) -> Any:
    """Convert configuration objects to deterministic, finite JSON values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: json_value(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if hasattr(value, "item"):
        return json_value(value.item())
    raise TypeError(f"Unsupported provenance value: {type(value).__name__}")


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(json_value(payload), indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_metadata_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".metadata.json")


def reserve_run_directory(run_name: str, runs_root: str | Path = "runs") -> Path:
    """Fail before simulator setup rather than overwriting an earlier experiment."""
    root = Path(runs_root).resolve()
    destination = (root / run_name).resolve()
    if destination == root or not destination.is_relative_to(root):
        raise ValueError("Experiment name must identify a directory inside runs/.")
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def build_observation_schema(raw_observation: dict, critic_extra_dim: int) -> list[dict]:
    """Describe ManiSkill's insertion-ordered flattened, batched state fields."""
    fields: list[dict] = []
    offset = 0

    def visit(value: Any, path: str) -> None:
        nonlocal offset
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}.{key}" if path else str(key))
            return
        shape = tuple(int(dim) for dim in value.shape)
        if not shape:
            raise ValueError(f"Expected a batched observation field at {path}.")
        unbatched_shape = shape[1:]
        size = math.prod(unbatched_shape)
        fields.append({"path": path, "shape": list(unbatched_shape), "start": offset, "stop": offset + size})
        offset += size

    visit(raw_observation, "")
    actor_end = offset - int(critic_extra_dim)
    if actor_end <= 0 or critic_extra_dim < 0:
        raise ValueError("Invalid critic-only observation dimension.")
    for field in fields:
        field["audience"] = (
            "actor_and_critic" if field["stop"] <= actor_end
            else "critic_only" if field["start"] >= actor_end
            else "mixed_actor_and_critic_tail"
        )
    return fields


def _without_display_settings(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_display_settings(item) for key, item in value.items() if key not in _DISPLAY_ONLY_KEYS}
    if isinstance(value, list):
        return [_without_display_settings(item) for item in value]
    return value


def _portable_controller_config(value: Any) -> Any:
    value = json_value(value)
    if isinstance(value, dict):
        return {
            key: Path(item).name if key == "urdf_path" and isinstance(item, str)
            else _portable_controller_config(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_portable_controller_config(item) for item in value]
    return value


def build_semantics(
    base_env: Any,
    observation_shape: tuple,
    action_shape: tuple,
    *,
    env_id: str = "KinovaWheelMountFixed-v1",
    control_mode: str = "pd_ee_delta_pose",
    experiment_profile: str = "legacy",
) -> dict:
    """Capture actual observation/action semantics after the environment reset.

    Call after reset, with no pending action: get_obs(unflattened=True) reads the
    same state and preserves the insertion order used by ManiSkill flattening.
    Equal dimensions alone do not establish checkpoint compatibility.
    """
    critic_dim = int(getattr(base_env, "critic_extra_dim", 0))
    obs_dim = math.prod(observation_shape)
    action_dim = math.prod(action_shape)
    schema = build_observation_schema(base_env.get_obs(unflattened=True), critic_dim)
    if schema[-1]["stop"] != obs_dim:
        raise ValueError("Unflattened observation schema does not match the actual observation space.")
    controller = base_env.agent.controller
    controller_config = getattr(controller, "configs", getattr(controller, "config", None))
    sim_config = getattr(base_env, "sim_config", None)
    physics = {
        "sim_freq": int(base_env.sim_freq),
        "control_freq": int(base_env.control_freq),
        "scene_config": json_value(getattr(sim_config, "scene_config", None)),
        "default_materials_config": json_value(getattr(sim_config, "default_materials_config", None)),
    }
    profile_config = getattr(base_env, "experiment_config", {})
    if callable(profile_config):
        profile_config = profile_config()
    return json_value({
        "env_id": env_id,
        "experiment_profile": experiment_profile,
        "experiment_config": _without_display_settings(json_value(profile_config)),
        "robot_uid": getattr(base_env.agent, "uid", type(base_env.agent).__name__),
        "control_mode": control_mode,
        "obs_mode": getattr(base_env, "obs_mode", "state"),
        "model_dimensions": {
            "actor_obs_dim": obs_dim - critic_dim,
            "critic_obs_dim": obs_dim,
            "action_dim": action_dim,
            "critic_extra_dim": critic_dim,
        },
        "observation_schema": schema,
        "action_semantics": {
            "environment_action_scale": getattr(base_env, "_action_scale", None),
            "controller_config": _portable_controller_config(controller_config),
            "controller_class": f"{type(controller).__module__}.{type(controller).__qualname__}",
        },
        "physics": physics,
    })


def inspect_checkpoint_provenance(
    checkpoint_path: str | Path,
    current_semantics: dict,
    *,
    allow_distribution_shift: bool = False,
) -> dict:
    """Validate a sidecar when present; never invent provenance for older weights."""
    checkpoint_path = Path(checkpoint_path).resolve()
    result = {
        "path": str(checkpoint_path),
        "sha256": sha256_file(checkpoint_path),
        "metadata_path": str(checkpoint_metadata_path(checkpoint_path)),
        "status": "unknown_training_provenance",
        "warnings": [],
        "current_experiment_profile": current_semantics.get("experiment_profile"),
    }
    sidecar = checkpoint_metadata_path(checkpoint_path)
    if not sidecar.exists():
        result["warnings"].append(
            "Checkpoint has no metadata sidecar. Its training profile, observation semantics, "
            "and source configuration are unknown; successful state-dict loading does not verify them."
        )
    else:
        saved = json.loads(sidecar.read_text())
        if saved.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported checkpoint metadata schema version.")
        if saved.get("checkpoint_sha256") != result["sha256"]:
            raise ValueError("Checkpoint SHA256 does not match its metadata sidecar.")
        training_semantics = saved.get("semantics")
        if not isinstance(training_semantics, dict):
            raise ValueError("Checkpoint sidecar is missing training semantics.")
        current_semantics = json_value(current_semantics)
        core_keys = (
            "env_id", "robot_uid", "control_mode", "obs_mode", "model_dimensions",
            "observation_schema", "action_semantics", "physics",
        )
        differences = [key for key in core_keys if training_semantics.get(key) != current_semantics.get(key)]
        if differences:
            raise ValueError("Checkpoint semantic mismatch: " + ", ".join(differences))
        distribution_keys = ("experiment_profile", "experiment_config")
        shifted = [
            key for key in distribution_keys
            if _without_display_settings(training_semantics.get(key)) != _without_display_settings(current_semantics.get(key))
        ]
        if shifted and not allow_distribution_shift:
            raise ValueError(
                "Checkpoint training distribution differs in " + ", ".join(shifted)
                + ". Use a separate evaluation run for an explicitly recorded diagnostic shift."
            )
        result.update({
            "status": "recorded_distribution_shift" if shifted else "sidecar_semantics_match",
            "training_experiment_profile": training_semantics.get("experiment_profile"),
            "training_semantics": training_semantics,
            "source_run_config_sha256": saved.get("run_config_sha256"),
            "source_training_progress": saved.get("progress"),
            "distribution_shift_keys": shifted,
        })
        if shifted:
            result["warnings"].append(
                "Diagnostic evaluation uses a different profile/distribution from the recorded training configuration."
            )
    for warning in result["warnings"]:
        print(f"PROVENANCE WARNING: {warning}", file=sys.stderr)
    return result


def source_provenance(project_root: str | Path, extra_paths: tuple[str | Path, ...] = ()) -> dict:
    root = Path(project_root).resolve()
    paths = list((root / "kinova_wheel").rglob("*.py"))
    paths += list((root / "kinova_wheel" / "assets").rglob("*.urdf"))
    custom_assets = root / "kinova_wheel" / "assets" / "custom" / "wheel_and_mount"
    paths += [path for path in custom_assets.glob("*") if path.is_file()]
    paths += [Path(path).resolve() for path in extra_paths]
    hashes = {}
    for path in sorted(set(paths)):
        if path.is_file():
            key = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
            hashes[key] = sha256_file(path)
    git = {}
    for key, arguments in {
        "commit": ["rev-parse", "HEAD"],
        "status_porcelain": ["status", "--porcelain"],
    }.items():
        try:
            git[key] = subprocess.run(
                ["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True, timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            git[key] = None
    return {"project_root": str(root), "git": git, "file_sha256": hashes}


def package_versions() -> dict:
    versions = {"python": sys.version}
    for package in ("torch", "numpy", "gymnasium", "sapien", "mani_skill", "kinova-wheel-project"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def completed_episode_success_metric(evaluation: dict) -> tuple[str, float] | None:
    """Return a finite observed success rate, never a partial-rollout surrogate."""
    if int(evaluation.get("completed_episodes", 0)) <= 0:
        return None
    for key in ("success_at_end", "success_once", "success"):
        value = evaluation.get("metrics", {}).get(key)
        if isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= value <= 1.0:
            return key, float(value)
    return None


def write_checkpoint_metadata(
    checkpoint_path: str | Path,
    run_config_path: str | Path,
    run_config: dict,
    *,
    global_step: int,
    completed_updates: int,
    reason: str,
    evaluation: dict | None = None,
) -> None:
    write_json(checkpoint_metadata_path(checkpoint_path), {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "format": "raw_torch_state_dict",
        "run_config_path": str(Path(run_config_path).resolve()),
        "run_config_sha256": sha256_file(run_config_path),
        "semantics": run_config["semantics"],
        "source": run_config["source"],
        "source_checkpoint": run_config.get("source_checkpoint"),
        "progress": {
            "global_step": int(global_step),
            "completed_ppo_iterations": int(completed_updates),
            "reason": reason,
        },
        "evaluation": evaluation,
    })

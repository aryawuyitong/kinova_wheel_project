"""External, per-physics-step observer. No reward, action, or project-source edits."""
from pathlib import Path
import hashlib
import json
import math
import os
import numpy as np
import torch
import gymnasium as gym

CHANNELS = ([f"{actor}_{axis}" for actor in ("wheel", "hub", "leg")
             for axis in ("px", "py", "pz", "qw", "qx", "qy", "qz")]
            + [f"{actor}_force_{axis}_N" for actor in ("hub", "leg") for axis in "xyz"])
INFO_KEYS = ("success", "fail", "is_grasped", "worst_hole_dist", "worst_align_dist",
             "worst_depth", "tilt", "penetrating", "elapsed_steps")


def plain(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().clone().tolist()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(plain(value), indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def quality(array):
    nonfinite = int(np.count_nonzero(~np.isfinite(array)))
    bad = 0
    for start in (3, 10, 17):
        q = np.asarray(array[..., start:start+4], dtype=np.float64)
        finite = np.isfinite(q).all(axis=-1)
        bad += int(np.count_nonzero(~finite))
        if finite.any():
            bad += int(np.count_nonzero(np.abs(np.linalg.norm(q[finite], axis=-1)-1.) > 1e-3))
    return {"nonfinite_values": nonfinite, "bad_quaternions": bad,
            "valid": nonfinite == 0 and bad == 0}


class _Recorder:
    def __init__(self, manager, env, role):
        self.manager, self.base, self.role = manager, env.unwrapped, role
        self.path = manager.path / role
        self.path.mkdir(exist_ok=False)
        self.n = int(self.base.num_envs)
        if self.n != manager.expected_envs[role]:
            raise ValueError(f"{role}: expected {manager.expected_envs[role]} environments, got {self.n}")
        self.device = torch.device(self.base.device)
        self.env_class = type(self.base).__module__ + "." + type(self.base).__name__
        self.robot_uid = getattr(getattr(self.base, "agent", None), "uid", None)
        self.buffer = torch.empty((128, self.n, 27), device=self.device, dtype=torch.float32)
        self.fill = self.batches = self.calls = self.reset_count = 0
        self.episode_ids = np.full(self.n, -1, dtype=np.int64)
        self.episode_steps = np.zeros(self.n, dtype=np.int64)
        self.scene = self.original = self.active = None
        self.last_scene_id, self.generation, self.closed = None, 0, False
        self.errors, self.chunks, self.generations = [], [], []
        self.controls = (self.path / "controls.jsonl").open("x", buffering=1)
        self.resets = (self.path / "resets.jsonl").open("x", buffering=1)
        self.hook = self._physics_step
        self.attach()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def error(self, message):
        self.errors.append(str(message))

    def attach(self):
        if self.closed:
            raise RuntimeError("Observer is already closed")
        scene = self.base.scene
        if self.scene is scene and scene.step is self.hook:
            return
        if self.scene is not None:
            self.detach()
        self.dt = float(scene.px.timestep)
        if (int(self.base.sim_freq) != 200 or int(self.base.control_freq) != 20
                or not math.isclose(self.dt, .005, abs_tol=1e-9)):
            raise ValueError("Observer requires 200 Hz physics and 20 Hz control")
        if int(self.base.num_envs) != self.n:
            raise ValueError("Environment count changed after reset")
        if id(scene) != self.last_scene_id:
            self.generation += 1
            self.last_scene_id = id(scene)
            self.generations.append({"generation": self.generation, "after_control_id": self.calls,
                                     "after_physics_batch": self.batches})
        self.scene, self.original = scene, scene.step
        scene.step = self.hook
        self.manifest()

    def detach(self):
        if self.scene is not None:
            if self.scene.step is self.hook:
                self.scene.step = self.original
            else:
                self.error("Scene hook was replaced externally")
        self.scene = self.original = None

    def poses(self):
        return torch.cat([actor.pose.raw_pose for actor in
                          (self.base.wheel, self.base.mount_hub, self.base.mount_leg)], dim=-1)

    def reset_event(self, kwargs, kind="native_reset", indices=None):
        options = kwargs.get("options") or {}
        if indices is None:
            raw = options.get("env_idx")
            if raw is None:
                indices = np.arange(self.n)
            else:
                indices = np.asarray(plain(raw))
                indices = np.flatnonzero(indices) if indices.dtype == bool else indices.reshape(-1).astype(int)
        indices = np.asarray(indices, dtype=int).reshape(-1)
        if len(set(indices.tolist())) != len(indices) or np.any(indices < 0) or np.any(indices >= self.n):
            raise ValueError("Invalid partial-reset indices")
        self.base.scene.px.gpu_fetch_rigid_dynamic_data()
        self.sync()
        poses = self.poses()[indices.tolist()].detach().cpu().clone().numpy()
        self.episode_ids[indices] += 1
        self.episode_steps[indices] = 0
        self.reset_count += 1
        row = {"reset_id": self.reset_count, "kind": kind, "after_control_id": self.calls,
               "after_physics_batch": self.batches, "scene_generation": self.generation,
               "env_idx": indices.tolist(), "episode_ids": self.episode_ids[indices].tolist(),
               "seed": plain(kwargs.get("seed")), "options_keys": sorted(options),
               "poses_p_qwxyz": poses.tolist(), "hub_force_N": None, "leg_force_N": None}
        self.resets.write(json.dumps(row, allow_nan=False)+"\n")

    def begin(self, action):
        self.attach()
        missing = np.flatnonzero(self.episode_ids < 0)
        if len(missing):
            self.reset_event({}, "observed_initialized_state", missing)
        self.calls += 1
        self.active = {"control_id": self.calls, "physics_batch_start": self.batches+1,
                       "scene_generation": self.generation, "episode_ids": self.episode_ids.tolist(),
                       "episode_steps": (self.episode_steps+1).tolist(), "action_at_wrapper": plain(action)}
        self.peaks = torch.zeros((self.n, 2), device=self.device, dtype=torch.float32)

    def _physics_step(self):
        self.original()
        if self.active is None:
            return
        self.scene.px.gpu_fetch_rigid_dynamic_data()
        self.sync()
        hub = self.scene.get_pairwise_contact_forces(self.base.wheel, self.base.mount_hub)
        leg = self.scene.get_pairwise_contact_forces(self.base.wheel, self.base.mount_leg)
        self.sync()
        source = torch.cat((self.poses(), hub, leg), dim=-1)
        if tuple(source.shape) != (self.n, 27):
            raise ValueError(f"Unexpected measurement shape {tuple(source.shape)}")
        self.buffer[self.fill].copy_(source)
        self.sync()  # The driver may use another CUDA stream; it cannot overwrite this snapshot.
        owned = self.buffer[self.fill]
        force = torch.stack((torch.linalg.vector_norm(owned[:, 21:24], dim=-1),
                             torch.linalg.vector_norm(owned[:, 24:27], dim=-1)), dim=-1)
        self.peaks = torch.maximum(self.peaks, force)
        self.fill += 1
        self.batches += 1
        if self.fill == 128:
            self.flush()

    def end(self, returned=None, error=None):
        row, self.active = self.active, None
        if row is None:
            return
        count = self.batches-row["physics_batch_start"]+1
        row.update(physics_batch_end=self.batches, physics_substeps=count,
                   status="error" if error else "complete", error=str(error) if error else None)
        if count:
            self.sync()
            peaks = self.peaks.detach().cpu().clone().numpy()
            row["hub_substep_peak_N"], row["leg_substep_peak_N"] = plain(peaks[:, 0]), plain(peaks[:, 1])
        else:
            row["hub_substep_peak_N"] = row["leg_substep_peak_N"] = None
        if returned is not None:
            _, _, terminated, truncated, info = returned
            row["native_terminated"], row["native_truncated"] = plain(terminated), plain(truncated)
            row["native_info"] = {key: plain(info[key]) for key in INFO_KEYS if key in info}
            self.episode_steps += 1
        self.controls.write(json.dumps(plain(row), allow_nan=False)+"\n")
        if error:
            self.error(f"Control {self.calls}: {type(error).__name__}: {error}")
        if error is None and count != 10:
            self.error(f"Control {self.calls}: expected ten physics steps, observed {count}")
            raise RuntimeError(self.errors[-1])

    def flush(self):
        if not self.fill:
            return
        self.sync()
        array = self.buffer[:self.fill].detach().cpu().clone().numpy().copy()
        check = quality(array)
        file = f"chunk_{len(self.chunks):06d}.npy"
        with (self.path / file).open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
        entry = {"file": file, "start_physics_batch": self.batches-self.fill+1,
                 "end_physics_batch": self.batches, "batches": self.fill,
                 "shape": list(array.shape), "dtype": str(array.dtype), "quality": check,
                 "sha256": hashlib.sha256((self.path / file).read_bytes()).hexdigest()}
        self.chunks.append(entry)
        self.fill = 0
        if not check["valid"]:
            self.error(f"Invalid raw measurements in {file}: {check}")
        self.manifest()
        if not check["valid"]:
            raise RuntimeError(self.errors[-1])

    def manifest(self):
        value = {"schema_version": 1, "role": self.role, "num_envs": self.n, "channels": CHANNELS,
                 "env_class": self.env_class, "robot_uid": self.robot_uid, "device": str(self.device),
                 "dtype": "float32", "chunk_capacity": 128, "sim_freq": 200, "control_freq": 20,
                 "physics_dt_s": self.dt, "physics_steps_per_control": 10,
                 "control_calls": self.calls, "physics_batches": self.batches,
                 "persisted_physics_batches": self.batches-self.fill, "pending_gpu_batches": self.fill,
                 "env_transitions": self.calls*self.n, "env_physics_samples": self.batches*self.n,
                 "reset_events": self.reset_count, "closed": self.closed,
                 "errors": self.errors, "scene_generations": self.generations, "chunks": self.chunks,
                 "measurement_note": "Net pair force in N, pose positions in m, quaternion wxyz; no reward/observation change"}
        write_json(self.path / "manifest.json", value)
        return value

    def finish(self):
        if self.closed:
            return
        self.detach()
        try:
            self.flush()
        except Exception as error:
            self.error(f"Flush: {type(error).__name__}: {error}")
        finally:
            self.closed = True
            self.controls.close()
            self.resets.close()
            self.manifest()


class ObserverEnv(gym.Wrapper):
    def __init__(self, env, recorder):
        super().__init__(env)
        self.recorder = recorder

    def reset(self, *args, **kwargs):
        self.recorder.detach()
        try:
            result = self.env.reset(*args, **kwargs)
            self.recorder.attach()
            self.recorder.reset_event(kwargs)
            return result
        except BaseException as error:
            self.recorder.error(f"Reset: {type(error).__name__}: {error}")
            raise

    def step(self, action):
        self.recorder.begin(action)
        try:
            result = self.env.step(action)
        except BaseException as error:
            self.recorder.end(error=error)
            raise
        self.recorder.end(result)
        return result

    def close(self):
        self.recorder.finish()
        return self.env.close()


class ObserverManager:
    def __init__(self, run_dir, metadata):
        self.run_dir = Path(run_dir).resolve()
        if not self.run_dir.is_dir():
            raise FileNotFoundError("Native run directory must already be reserved")
        self.path = self.run_dir / "measurements"
        self.path.mkdir(exist_ok=True)  # Launcher has already saved source snapshots here.
        self.metadata, self.recorders, self.errors = plain(metadata), {}, []
        self.status, self.verification = "initializing", None
        self.expected_envs = metadata.get("expected_num_envs", {"training": 32, "evaluation": 4})
        write_json(self.path / "observer_metadata.json", self.metadata)

    def wrap_env(self, env, role="training"):
        if role not in ("training", "evaluation") or role in self.recorders:
            raise ValueError(f"Invalid or duplicate observer role: {role}")
        recorder = _Recorder(self, env, role)
        self.recorders[role] = recorder
        self.status = "running"
        return ObserverEnv(env, recorder)

    def finish(self, status="complete", error=None):
        if error is not None:
            message = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
            if message not in self.errors:
                self.errors.append(message)
        for recorder in self.recorders.values():
            recorder.finish()
        if self.status == "error" or status == "error" or self.errors or any(r.errors for r in self.recorders.values()):
            self.status = "error"
        elif self.verification is not None and not self.verification["passed"]:
            self.status = "measurement_verification_failed"
        else:
            self.status = status
        return self.summary()

    def summary(self):
        value = {"status": self.status, "errors": self.errors, "metadata": self.metadata,
                 "roles": {role: recorder.manifest() for role, recorder in self.recorders.items()},
                 "verification": self.verification}
        write_json(self.path / "summary.json", value)
        return value

    def verify(self, expected_train_transitions, expected_eval_controls=100):
        self.finish(self.status if self.status == "error" else "complete")
        errors, roles = list(self.errors), {}
        if self.status == "error" and not errors:
            errors.append("Observer manager was finalized with error status")
        expected_controls = {"evaluation": int(expected_eval_controls)}
        ntrain = int(self.expected_envs["training"])
        if int(expected_train_transitions) % ntrain:
            errors.append("Training transition budget is not divisible by environment count")
        expected_controls["training"] = int(expected_train_transitions)//ntrain
        for role in ("training", "evaluation"):
            try:
                roles[role] = self._verify_role(role, expected_controls[role])
                errors.extend(roles[role].pop("errors"))
            except Exception as error:
                errors.append(f"{role}: disk verification failed: {type(error).__name__}: {error}")
        expected_total = (int(expected_train_transitions)+int(expected_eval_controls)*int(self.expected_envs["evaluation"]))*10
        self.verification = {"passed": not errors, "errors": errors,
                             "expected_train_transitions": int(expected_train_transitions),
                             "expected_eval_controls": int(expected_eval_controls),
                             "expected_total_env_physics_samples": expected_total, "roles": roles}
        if errors:
            self.status = "measurement_verification_failed"
        self.summary()
        return self.verification

    def _verify_role(self, role, expected_calls):
        path = self.path / role
        manifest = json.loads((path / "manifest.json").read_text())
        n, errors, cursor = int(manifest["num_envs"]), list(manifest["errors"]), 1
        def check(condition, message):
            if not condition:
                errors.append(f"{role}: {message}")
        check(n == int(self.expected_envs[role]), "environment count mismatch")
        for chunk in manifest["chunks"]:
            file = path / chunk["file"]
            array = np.load(file, mmap_mode="r", allow_pickle=False)
            count = int(chunk["batches"])
            check(chunk["start_physics_batch"] == cursor, "noncontiguous chunk range")
            check(chunk["end_physics_batch"] == cursor+count-1, "invalid chunk end")
            check(tuple(array.shape) == (count, n, 27) and array.dtype == np.float32, "chunk shape/dtype mismatch")
            check(0 < count <= 128 and quality(array)["valid"], "invalid chunk values or batch count")
            check(hashlib.sha256(file.read_bytes()).hexdigest() == chunk["sha256"], "chunk hash mismatch")
            cursor += count
        controls = [json.loads(line) for line in (path / "controls.jsonl").read_text().splitlines() if line.strip()]
        resets = [json.loads(line) for line in (path / "resets.jsonl").read_text().splitlines() if line.strip()]
        check(len(controls) == expected_calls == manifest["control_calls"], "control budget/count mismatch")
        check(cursor-1 == expected_calls*10 == manifest["physics_batches"], "physics coverage mismatch")
        pending = {}
        for number, row in enumerate(resets, 1):
            check(row["reset_id"] == number and 0 <= row["after_control_id"] <= len(controls), "invalid reset mapping")
            check(row["after_physics_batch"] == row["after_control_id"]*10, "reset boundary mismatch")
            pending.setdefault(row["after_control_id"], []).append(row)
            poses = np.asarray(row["poses_p_qwxyz"], dtype=float)
            indices = np.asarray(row["env_idx"], dtype=int)
            check(len(set(indices.tolist())) == len(indices) and np.all((indices >= 0) & (indices < n)), "invalid reset indices")
            check(poses.shape == (len(indices), 21) and quality(poses)["valid"], "invalid reset poses")
            check(row["hub_force_N"] is None and row["leg_force_N"] is None, "reset force must be unmeasured")
        ids, steps = np.full(n, -1, dtype=int), np.zeros(n, dtype=int)
        for number, row in enumerate(controls, 1):
            for reset in pending.get(number-1, []):
                indices = np.asarray(reset["env_idx"], dtype=int)
                ids[indices] += 1
                steps[indices] = 0
                check(reset["episode_ids"] == ids[indices].tolist(), "reset episode IDs mismatch")
            steps += 1
            check(row["control_id"] == number and row["status"] == "complete", "invalid control record")
            check(row["physics_batch_start"] == (number-1)*10+1 and row["physics_batch_end"] == number*10
                  and row["physics_substeps"] == 10, "control-to-physics mapping mismatch")
            check(row["episode_ids"] == ids.tolist() and row["episode_steps"] == steps.tolist(), "episode/step mapping mismatch")
            for key in ("native_terminated", "native_truncated", "hub_substep_peak_N", "leg_substep_peak_N"):
                check(np.asarray(row.get(key)).size == n and None not in np.asarray(row.get(key), dtype=object).reshape(-1), f"invalid {key}")
        for reset in pending.get(len(controls), []):
            indices = np.asarray(reset["env_idx"], dtype=int)
            ids[indices] += 1
            check(reset["episode_ids"] == ids[indices].tolist(), "final reset episode IDs mismatch")
        check(len(resets) == manifest["reset_events"] and manifest["closed"], "recorder not finalized or reset count mismatch")
        return {"num_envs": n, "control_calls": len(controls), "physics_batches": cursor-1,
                "env_transitions": len(controls)*n, "env_physics_samples": (cursor-1)*n,
                "reset_events": len(resets), "chunks": len(manifest["chunks"]), "errors": errors}

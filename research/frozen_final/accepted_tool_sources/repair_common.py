"""Read-only evidence helpers; no policy, simulator, ROS or training imports."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

SOURCE_SHA = "50fb880f7f1879215d42d033827c85f22eb734c0419b5cba89c5bc21d42460db"
SOURCE_INDEX = "action_target_final_files.sha256"
SOURCE_FILES = 5860
OUTPUT_INDEX = "classical_first_advance_files.sha256"
CHANNELS = [f"{name}_{axis}" for name in ("wheel", "hub", "leg")
            for axis in ("px", "py", "pz", "qw", "qx", "qy", "qz")]
CHANNELS += [f"{name}_force_{axis}_N" for name in ("hub", "leg") for axis in "xyz"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    def invalid(value):
        raise ValueError("Nonfinite JSON constant: " + value)
    return json.loads(Path(path).read_text(encoding="ascii"), parse_constant=invalid)


def jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="ascii").splitlines():
        if line.strip():
            rows.append(json.loads(line, parse_constant=lambda v: (_ for _ in ()).throw(
                ValueError("Nonfinite JSON constant: " + v))))
    return rows


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="ascii")


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (json.dumps(value, allow_nan=False)
                                   if isinstance(value, (list, tuple, dict)) else value)
                             for key, value in row.items()})


def safe_relative(name):
    relative = PurePosixPath(name)
    require(name and not relative.is_absolute() and ".." not in relative.parts
            and "\\" not in name and relative.as_posix() == name,
            "Unsafe evidence path: " + name)
    return relative


def verify_snapshot(root, index_name, expected_sha=None, expected_count=None):
    root = Path(root).resolve()
    index = root / index_name
    require(index.is_file() and not index.is_symlink(), "Missing evidence index")
    if expected_sha is not None:
        require(digest(index) == expected_sha, "Evidence index differs from frozen anchor")
    entries = {}
    for line in index.read_text(encoding="ascii").splitlines():
        require(len(line) > 66 and line[64:66] == "  "
                and all(c in "0123456789abcdef" for c in line[:64]), "Invalid index row")
        name = line[66:]
        safe_relative(name)
        path = root / name
        require(name not in entries and path.is_file() and not path.is_symlink()
                and digest(path) == line[:64], "Changed or missing evidence: " + name)
        entries[name] = line[:64]
    if expected_count is not None:
        require(len(entries) == expected_count, "Evidence file count differs")
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(not any(p.is_symlink() for p in root.rglob("*"))
            and files == set(entries) | {index_name}, "Evidence index coverage differs")
    return {"index_sha256": digest(index), "files_verified": len(entries), "files_sha256": entries}


def verify_source(root):
    return verify_snapshot(root, SOURCE_INDEX, SOURCE_SHA, SOURCE_FILES)


def freeze_output(root, index_name=OUTPUT_INDEX):
    root = Path(root).resolve()
    require(not (root / index_name).exists(), "Output already frozen")
    require(not any(p.is_symlink() for p in root.rglob("*")), "Symlink in closeout output")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    (root / index_name).write_text("".join(
        digest(p) + "  " + p.relative_to(root).as_posix() + "\n" for p in files), encoding="ascii")
    return digest(root / index_name)


def load_frames(run):
    frames = [row for row in jsonl(Path(run) / "rollout.jsonl") if row.get("event") == "frame"]
    require([row.get("step") for row in frames] == list(range(111)),
            "Expected exact saved control states0 through110")
    return {row["step"]: row for row in frames}


def load_raw(run):
    import numpy as np
    folder = Path(run) / "measurements/evaluation"
    manifest = read(folder / "manifest.json")
    require(manifest["channels"] == CHANNELS, "Raw channels differ from frozen27-channel contract")
    require(manifest["sim_freq"] == 200 and manifest["control_freq"] == 20
            and manifest["physics_steps_per_control"] == 10
            and manifest["physics_batches"] == 1100 and manifest["control_calls"] == 110,
            "Raw sample coverage or sampling frequencies differ")
    require(math.isclose(float(manifest["physics_dt_s"]), .005, abs_tol=1e-9, rel_tol=0.),
            "Raw physics sample period differs")
    require(manifest["closed"] is True and not manifest["errors"], "Raw recording did not close cleanly")
    chunks, cursor = [], 1
    for item in manifest["chunks"]:
        safe_relative(item["file"])
        require(Path(item["file"]).name == item["file"], "Unexpected chunk subdirectory")
        path = folder / item["file"]
        require(digest(path) == item["sha256"], "Raw chunk digest differs")
        array = np.load(path, allow_pickle=False)
        require(array.dtype == np.dtype("float32") and list(array.shape) == item["shape"]
                and array.ndim == 3 and array.shape[1:] == (1, 27)
                and np.isfinite(array).all(), "Invalid raw chunk")
        require(item["start_physics_batch"] == cursor
                and item["end_physics_batch"] == cursor + len(array) - 1
                and item["batches"] == len(array), "Raw chunk sample ordering differs")
        chunks.append(array[:, 0, :].astype(np.float64))
        cursor += len(array)
    result = np.concatenate(chunks)
    require(cursor == 1101 and result.shape == (1100, 27), "Raw physics coverage differs")
    return manifest, result

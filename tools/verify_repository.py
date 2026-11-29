#!/usr/bin/env python3
"""Verify the current source manifest without importing simulation libraries."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    root = Path(root).expanduser().resolve()
    manifest_path = root / "code_manifest.json"
    require(manifest_path.is_file() and not manifest_path.is_symlink(),
            "Source manifest must be a regular file")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("schema_version") == 1, "Unsupported manifest schema")
    expected = set()
    code_hashes = set()
    python_files = 0
    for entry in manifest["files"]:
        name = entry["path"]
        require(isinstance(name, str) and bool(name) and "\\" not in name
                and not any(ord(c) < 32 for c in name), "Unsafe manifest path")
        relative = PurePosixPath(name)
        require(name == relative.as_posix() and not relative.is_absolute()
                and all(p not in ("", ".", "..", ".git")
                for p in relative.parts), "Unsafe manifest path: " + name)
        require(name not in expected and name != "code_manifest.json", "Duplicate manifest entry")
        expected.add(name)
        path = root / name
        require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)
                if p == root or root in p.parents), "Missing or linked source file: " + name)
        data = path.read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        require(isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64
                and all(c in "0123456789abcdef" for c in entry["sha256"]),
                "Invalid SHA256: " + name)
        require(checksum == entry["sha256"], "Source hash mismatch: " + name)
        if path.suffix == ".py":
            ast.parse(data, filename=name)
            python_files += 1
        if name.startswith("research/") and path.suffix in (".py", ".sh"):
            code_hashes.add(checksum)
    expected.add("code_manifest.json")
    tracked = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                             capture_output=True, check=True).stdout
    actual = set(tracked.decode("utf-8").split("\0")) - {""}
    require(actual == expected, "Tracked file coverage differs: "
            + str({"missing": sorted(expected-actual), "unexpected": sorted(actual-expected)}))
    require(len(code_hashes) == manifest["unique_research_code_contents"],
            "Unique research source coverage differs")
    return {"status": "CURRENT_CODE_MANIFEST_VERIFIED", "files_verified": len(expected),
            "python_files_parsed": python_files,
            "unique_research_code_contents": len(code_hashes),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "simulation_started": False, "models_loaded": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))


if __name__ == "__main__":
    main()

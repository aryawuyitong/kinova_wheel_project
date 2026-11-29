#!/usr/bin/env bash
set -euo pipefail
exec /usr/bin/python3 -B - "$@" <<'PY'
"""Create and publish one verified code-only root commit without touching source Git."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

DEFAULT_BRANCH = "final-code-20261128"
DEFAULT_GITHUB = "git@github.com:aryawuyitong/kinova_wheel_project.git"
DEFAULT_GITLAB = "git@gitlab.com:aryawuyitong/kinova_wheel_project.git"
CANONICAL_SHA256 = "dd0e060046e0da07db76507aa65905b099c9de3b290d3c37cf0acf749c912517"
MANIFEST = "source_manifest.json"
CURRENT_ROLES = {"current_project_source", "runtime_asset", "project_configuration", "license", "nominal_helper"}
ARCHIVE_PREFIX = "research/frozen_final/"
RECEIPT_NAME = "kinova_code_publication_receipt.json"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def git(root, *args, allowed=(0,), raw=False):
    env = os.environ.copy()
    env.update({"GIT_LITERAL_PATHSPECS": "1", "GIT_TERMINAL_PROMPT": "0"})
    if args and args[0] in {"ls-remote", "push"}:
        env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes -o ConnectTimeout=15"
    result = subprocess.run(["git", "-C", str(root), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env, check=False)
    if result.returncode not in allowed:
        detail = result.stderr.decode("utf-8", "replace").strip()
        hint = (" SSH access must already be configured for both accounts; this helper does not create keys."
                if args and args[0] in {"ls-remote", "push"} else "")
        raise ValueError("Git operation failed: " + " ".join(args[:2]) + ". " + detail + hint)
    return result.stdout if raw else result.stdout.decode("utf-8", "strict").strip()

def load_release(root):
    require(root.is_dir() and not root.is_symlink(), "Release directory must be a real existing directory.")
    path = root / MANIFEST
    require(path.is_file() and not path.is_symlink(), "source_manifest.json is missing or is a symlink.")
    manifest = json.loads(path.read_text())
    require(manifest.get("schema_version") == 1, "Unsupported source-manifest schema.")
    require(manifest.get("canonical_final_index_sha256") == CANONICAL_SHA256,
            "Source manifest is not bound to the accepted final numerical snapshot.")
    entries = manifest.get("files")
    require(isinstance(entries, list) and entries, "Source manifest has no file entries.")
    expected = {MANIFEST: digest(path)}
    for entry in entries:
        name = entry.get("path")
        require(isinstance(name, str) and name and "\\" not in name and "\x00" not in name,
                "Invalid source-manifest path.")
        rel = PurePosixPath(name)
        require(not rel.is_absolute() and all(p not in {"", ".", "..", ".git"} for p in rel.parts)
                and rel.as_posix() == name, "Unsafe or noncanonical manifest path: " + name)
        require(name not in expected, "Duplicate manifest path: " + name)
        value = entry.get("sha256")
        require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
                "Invalid SHA256 for " + name)
        file = root / name
        require(file.is_file() and not file.is_symlink(), "Missing or linked release file: " + name)
        require(digest(file) == value, "Release file hash differs: " + name)
        expected[name] = value
    observed = set()
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in list(dirs):
            candidate = Path(directory) / name
            require(not candidate.is_symlink(), "Linked directory is forbidden: " + str(candidate))
            if candidate == root / ".git":
                dirs.remove(name)
        for name in files:
            candidate = Path(directory) / name
            require(not candidate.is_symlink(), "Linked file is forbidden: " + str(candidate))
            observed.add(candidate.relative_to(root).as_posix())
    require(observed == set(expected), "Release file set differs from the verified manifest; remove generated or unlisted files first.")
    tool = root / "tools/verify_code_release.py"
    require("tools/verify_code_release.py" in expected, "The release verifier is not manifest-bound.")
    result = subprocess.run([sys.executable, "-B", str(tool), "--release-dir", str(root)], check=False)
    require(result.returncode == 0, "Independent code-only release verification failed.")
    return manifest, expected

def source_locations(args, receipt=None):
    project = Path(args.project_dir or (receipt or {}).get("source_project_root")
                   or str(Path.home() / "kinova-work/kinova_wheel_project")).expanduser().resolve()
    final = Path(args.final_run or (receipt or {}).get("source_final_root")
                 or str(project / "runs/diagnostics/classical-first-final.x6taryy_")).expanduser().resolve()
    return project, final

def verify_sources(root, manifest, project, final):
    require(project.is_dir() and final.is_dir(), "Original project/final snapshot is unavailable; supply --project-dir and --final-run.")
    require(root != project and project not in root.parents,
            "Publication directory must be outside the original project.")
    require(root != final and final not in root.parents, "Publication directory must be outside the final source snapshot.")
    index_name = manifest.get("canonical_final_index_relative_path")
    require(isinstance(index_name, str), "Source manifest lacks its canonical index path.")
    rel = PurePosixPath(index_name)
    require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe canonical source index path.")
    index = final / index_name
    require(index.is_file() and not index.is_symlink() and digest(index) == CANONICAL_SHA256,
            "Original final snapshot index is missing or changed.")
    index_hashes = {}
    for line in index.read_text().splitlines():
        require(len(line) >= 66 and re.fullmatch("[0-9a-f]{64}", line[:64]), "Malformed canonical source index.")
        name = line[64:].strip()
        if name.startswith("*"):
            name = name[1:]
        if name.startswith("./"):
            name = name[2:]
        index_hashes[name] = line[:64]
    checked = 0
    for entry in manifest["files"]:
        name, role, expected = entry["path"], entry["source_role"], entry["sha256"]
        if name.startswith(ARCHIVE_PREFIX):
            source_name = name[len(ARCHIVE_PREFIX):]
            require(index_hashes.get(source_name) == expected, "Archived release file is not bound to its canonical source: " + name)
            source = final / source_name
        elif role in CURRENT_ROLES:
            source = project / name
        else:
            require(role in {"technical_readme", "release_tool"}, "Unexpected publication source role: " + str(role))
            continue
        require(source.is_file() and not source.is_symlink() and digest(source) == expected,
                "Original selected source is missing or changed: " + str(source))
        checked += 1
    print("CODE_RELEASE_SOURCE_SNAPSHOT_VERIFIED", json.dumps({"selected_source_files": checked,
          "canonical_final_index_sha256": CANONICAL_SHA256}), flush=True)

def receipt_path(root):
    return root / ".git" / RECEIPT_NAME

def check_repository(root, manifest_hash, branch):
    require((root / ".git").is_dir() and not (root / ".git").is_symlink(),
            "Expected the new publication repository, not a worktree or source checkout.")
    require(git(root, "rev-parse", "--show-toplevel") == str(root), "Git root differs from the release directory.")
    path = receipt_path(root)
    require(path.is_file(), "This repository was not initialized by the publication helper; refusing to modify it.")
    receipt = json.loads(path.read_text())
    require(receipt.get("source_manifest_sha256") == manifest_hash and receipt.get("branch") == branch,
            "Publication receipt differs from the release manifest or branch.")
    require(git(root, "symbolic-ref", "--short", "HEAD") == branch, "Publication branch changed.")
    return receipt

def verify_tree(root, expected, staged=False):
    command = ("ls-files", "--stage", "-z") if staged else ("ls-tree", "-r", "-z", "--full-tree", "HEAD")
    rows = git(root, *command, raw=True).split(b"\x00")
    seen = set()
    blob_hashes = {}
    for row in rows:
        if not row:
            continue
        header, raw_name = row.split(b"\t", 1)
        name = raw_name.decode("utf-8", "strict")
        fields = header.decode("ascii").split()
        mode, object_id = (fields[0], fields[1]) if staged else (fields[0], fields[2])
        require(mode in {"100644", "100755"}, "Nonregular Git tree entry: " + name)
        require((not staged or fields[2] == "0") and name in expected and name not in seen,
                "Unexpected or conflicted Git tree entry: " + name)
        if object_id not in blob_hashes:
            blob_hashes[object_id] = hashlib.sha256(git(root, "cat-file", "blob", object_id, raw=True)).hexdigest()
        require(blob_hashes[object_id] == expected[name],
                "Git blob bytes differ from the verified release: " + name)
        seen.add(name)
    require(seen == set(expected), "Git tree does not exactly match the verified release file set.")

def verify_commit(root, expected):
    require(git(root, "rev-list", "--count", "HEAD") == "1", "Release must contain one root commit and no original project history.")
    verify_tree(root, expected)
    verify_tree(root, expected, staged=True)
    require(not git(root, "status", "--porcelain", "--untracked-files=all"), "Publication working tree is not clean.")
    return git(root, "rev-parse", "HEAD")

def initialize_and_commit(args, root, manifest, expected):
    project, final = source_locations(args)
    verify_sources(root, manifest, project, final)
    manifest_hash = expected[MANIFEST]
    if (root / ".git").exists():
        receipt = check_repository(root, manifest_hash, args.branch)
        require(receipt["source_project_root"] == str(project) and receipt["source_final_root"] == str(final),
                "Source locations differ from the original publication receipt.")
    else:
        parent_probe = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        require(parent_probe.returncode != 0, "Release is inside an existing Git checkout; choose a new directory outside it.")
        git(root, "init", "--initial-branch=" + args.branch)
        receipt = {"schema_version": 1, "branch": args.branch, "source_manifest_sha256": manifest_hash,
                   "source_project_root": str(project), "source_final_root": str(final)}
        receipt_path(root).write_text(json.dumps(receipt, indent=2) + "\n")
    git(root, "config", "--local", "user.name", "Yitong Wu")
    git(root, "config", "--local", "user.email", "200342728+aryawuyitong@users.noreply.github.com")
    git(root, "config", "--local", "core.autocrlf", "false")
    git(root, "config", "--local", "core.filemode", "true")
    names = sorted(expected)
    for start in range(0, len(names), 100):
        git(root, "add", "--force", "--", *names[start:start + 100])
    verify_tree(root, expected, staged=True)
    exists = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False).returncode == 0
    if not exists:
        git(root, "commit", "-m", "Release frozen wheel insertion safety filter code")
    commit = verify_commit(root, expected)
    print("CODE_RELEASE_COMMIT_READY", json.dumps({"directory": str(root), "branch": args.branch,
          "commit": commit, "published_files": len(expected), "remote_push_performed": False}), flush=True)

def remote_tip(root, url, branch):
    rows = git(root, "ls-remote", "--heads", url, "refs/heads/" + branch)
    if not rows:
        return None
    lines = rows.splitlines()
    require(len(lines) == 1, "Unexpected remote branch response.")
    value, ref = lines[0].split()
    require(ref == "refs/heads/" + branch and re.fullmatch("[0-9a-f]{40,64}", value), "Malformed remote branch response.")
    return value

def publish_or_verify(args, root, manifest, expected):
    receipt = check_repository(root, expected[MANIFEST], args.branch)
    project, final = source_locations(args, receipt)
    require(str(project) == receipt["source_project_root"] and str(final) == receipt["source_final_root"],
            "Source locations differ from the publication receipt.")
    verify_sources(root, manifest, project, final)
    commit = verify_commit(root, expected)
    remotes = [("github", args.github_url), ("gitlab", args.gitlab_url)]
    # Check BOTH destinations before the first push. Different histories are never overwritten.
    tips = {}
    for name, url in remotes:
        existing = remote_tip(root, url, args.branch)
        require(existing in {None, commit}, "Remote branch differs on " + name + "; choose a new release branch, never force push.")
        tips[name] = existing
    if args.command == "push":
        for name, url in remotes:
            configured = git(root, "remote")
            if name in configured.splitlines():
                require(git(root, "remote", "get-url", name) == url, "Existing publication remote URL differs: " + name)
            else:
                git(root, "remote", "add", name, url)
            if tips[name] is None:
                output = git(root, "push", name, "HEAD:refs/heads/" + args.branch)
                if output:
                    print(output, flush=True)
            else:
                print("CODE_RELEASE_REMOTE_ALREADY_MATCHES " + name, flush=True)
    for name, url in remotes:
        require(remote_tip(root, url, args.branch) == commit, "Remote release is not yet verified on " + name + "; run the push command or resume the failed destination.")
    verify_commit(root, expected)
    print("CODE_RELEASE_SAME_SHA_VERIFIED", json.dumps({"branch": args.branch, "commit": commit,
          "github": args.github_url, "gitlab": args.gitlab_url,
          "original_project_and_default_branches_unchanged": True}), flush=True)

def main():
    parser = argparse.ArgumentParser(description="Commit, publish, or verify an isolated code-only release. No original repository history is modified.")
    parser.add_argument("command", choices=("commit", "push", "verify"))
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--project-dir", help="Original project; defaults to the verified publication receipt or ~/kinova-work/kinova_wheel_project")
    parser.add_argument("--final-run", help="Original accepted final snapshot; defaults to the receipt or project/runs/diagnostics/classical-first-final.x6taryy_")
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--github-url", default=DEFAULT_GITHUB, help="Default: intended GitHub SSH repository. Override only for an explicit alternate destination or local bare-repository test.")
    parser.add_argument("--gitlab-url", default=DEFAULT_GITLAB, help="Default: existing GitLab SSH repository. Override only for an explicit alternate destination or local bare-repository test.")
    args = parser.parse_args()
    require(re.fullmatch(r"final-code-[A-Za-z0-9][A-Za-z0-9._-]*", args.branch), "Use a dedicated final-code-* release branch.")
    require(args.github_url != args.gitlab_url, "Two distinct publication destinations are required.")
    root_arg = Path(args.release_dir).expanduser().absolute()
    require(not root_arg.is_symlink(), "Release directory must not be a symlink.")
    root = root_arg.resolve()
    manifest, expected = load_release(root)
    if args.command == "commit":
        initialize_and_commit(args, root, manifest, expected)
    else:
        publish_or_verify(args, root, manifest, expected)

if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        print("CODE_RELEASE_PUBLICATION_ERROR: " + str(error), file=sys.stderr, flush=True)
        sys.exit(1)
PY

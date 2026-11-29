#!/usr/bin/env python3
"""Synchronize GitLab main to the verified GitHub tree without rewriting history.

Only GitLab is pushed. The two platforms retain their own commit histories, while
the verified root tree and every file are identical. The synchronization receipt
is saved outside the checkout so a successful run leaves the source tree clean.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys


GITHUB_URL = "git@github.com:aryawuyitong/kinova_wheel_project.git"
GITLAB_URL = "git@gitlab.com:aryawuyitong/kinova_wheel_project.git"
MESSAGE = "Replace main contents with the verified current Kinova project"
IDENTITY_NAME = "Yitong Wu"
IDENTITY_EMAIL = "200342728+aryawuyitong@users.noreply.github.com"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_sha(value):
    return isinstance(value, str) and len(value) in (40, 64) and re.fullmatch(r"[0-9a-f]+", value)


def run(root, *args, extra_env=None, input_text=None, allowed=(0,), timeout=120):
    env = os.environ.copy()
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_LITERAL_PATHSPECS": "1",
                "GIT_SSH_COMMAND": "ssh -o BatchMode=yes -o ConnectTimeout=15"})
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(["git", "-C", str(root), *args], input=input_text,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env, check=False, timeout=timeout)
    require(result.returncode in allowed,
            "Git operation failed (" + args[0] + "): " + result.stderr.strip())
    return result


def git(root, *args, **kwargs):
    return run(root, *args, **kwargs).stdout.strip()


def remote_main(root, url):
    rows = git(root, "ls-remote", "--heads", url, "refs/heads/main").splitlines()
    require(len(rows) == 1, "Remote main is missing or ambiguous: " + url)
    value, ref = rows[0].split()
    require(ref == "refs/heads/main" and valid_sha(value), "Invalid remote main response")
    return value


def remote_default(root, url):
    rows = git(root, "ls-remote", "--symref", url, "HEAD").splitlines()
    refs = [line.split("\t", 1)[0][5:] for line in rows if line.startswith("ref: ")]
    require(len(refs) == 1, "Remote default branch could not be determined: " + url)
    return refs[0]


def fetch_main(root, url):
    run(root, "fetch", "--no-tags", "--no-write-fetch-head", url, "refs/heads/main")


def require_ancestor(root, old, new):
    result = run(root, "merge-base", "--is-ancestor", old, new, allowed=(0, 1))
    require(result.returncode == 0, "GitLab's original main history is not retained; refusing to proceed")


def save_receipt(path, value):
    require(not path.is_symlink(), "Receipt must not be a symlink")
    temporary = path.with_name(path.name + ".tmp")
    require(not temporary.exists(), "Receipt temporary file already exists: " + str(temporary))
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def verification(root):
    result = subprocess.run([sys.executable, "-B", str(root / "tools/verify_repository.py"),
                             "--root", str(root)], capture_output=True, text=True,
                            timeout=120, check=False)
    require(result.returncode == 0, "Current repository verification failed: "
            + (result.stderr.strip() or result.stdout.strip()))
    report = json.loads(result.stdout)
    require(report.get("status") == "CURRENT_CODE_MANIFEST_VERIFIED",
            "Unexpected current repository verification result")
    return report


def synchronize(args):
    raw = args.root.expanduser().absolute()
    require(not raw.is_symlink(), "Checkout root must not be a symlink")
    root = raw.resolve()
    require((root / ".git").is_dir() and not (root / ".git").is_symlink(),
            "Use a separate, ordinary clone of the verified GitHub main branch")
    require(git(root, "rev-parse", "--show-toplevel") == str(root), "Checkout root differs")
    require(git(root, "symbolic-ref", "--short", "HEAD") == "main", "Checkout must be on main")
    require(not git(root, "status", "--porcelain", "--untracked-files=all"),
            "Checkout is not clean; do not run this in the experiment working tree")
    require(git(root, "rev-parse", "HEAD") == args.expected_github_sha,
            "Local main does not match the predeclared GitHub commit")
    require(git(root, "rev-parse", "HEAD^{tree}") == args.expected_tree,
            "Local main tree differs from the predeclared source tree")
    verified = verification(root)

    receipt = (args.receipt or root.parent / ("gitlab-main-sync-" + args.expected_github_sha[:12] + ".json"))
    receipt = receipt.expanduser().absolute()
    require(not receipt.is_symlink(), "Receipt must not be a symlink")
    receipt = receipt.resolve()
    require(receipt != root and root not in receipt.parents, "Receipt must be outside the source checkout")
    binding = {"schema_version": 1, "github_url": args.github_url, "gitlab_url": args.gitlab_url,
               "github_commit": args.expected_github_sha, "content_tree": args.expected_tree,
               "original_gitlab_main": args.expected_gitlab_main}
    plan = dict(binding)
    if receipt.exists():
        plan = json.loads(receipt.read_text(encoding="utf-8"))
        require(all(plan.get(key) == value for key, value in binding.items()),
                "Existing receipt is bound to different synchronization inputs")

    require(remote_default(root, args.github_url) == "refs/heads/main", "GitHub default branch is not main")
    require(remote_default(root, args.gitlab_url) == "refs/heads/main",
            "GitLab default branch is not main; set it to main before running this helper")
    require(remote_main(root, args.github_url) == args.expected_github_sha,
            "GitHub main changed; inspect the current head before rerunning")

    before = remote_main(root, args.gitlab_url)
    fetch_main(root, args.gitlab_url)
    require(remote_main(root, args.gitlab_url) == before,
            "GitLab main changed during the fetch; inspect the current head before rerunning")
    require_ancestor(root, args.expected_gitlab_main, before)
    already_matches = git(root, "rev-parse", before + "^{tree}") == args.expected_tree
    if already_matches:
        target = before
        plan.update({"state": "already_matched", "gitlab_commit": target})
    else:
        require(before == args.expected_gitlab_main,
                "GitLab main differs from the predeclared tip; refusing to replace newer work")
        plan.setdefault("commit_date", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        identity = {"GIT_AUTHOR_NAME": IDENTITY_NAME, "GIT_AUTHOR_EMAIL": IDENTITY_EMAIL,
                    "GIT_COMMITTER_NAME": IDENTITY_NAME, "GIT_COMMITTER_EMAIL": IDENTITY_EMAIL,
                    "GIT_AUTHOR_DATE": plan["commit_date"], "GIT_COMMITTER_DATE": plan["commit_date"]}
        target = git(root, "commit-tree", args.expected_tree, "-p", args.expected_gitlab_main,
                     extra_env=identity, input_text=MESSAGE + "\n")
        require(valid_sha(target), "Invalid synchronization commit")
        if plan.get("gitlab_commit"):
            require(plan["gitlab_commit"] == target, "Resumed synchronization commit differs from the receipt")
        require(git(root, "show", "-s", "--format=%P", target) == args.expected_gitlab_main,
                "Synchronization commit must have GitLab's original main as its only parent")
        require(git(root, "rev-parse", target + "^{tree}") == args.expected_tree,
                "Synchronization commit tree differs")
        require_ancestor(root, before, target)
        plan.update({"state": "prepared", "gitlab_commit": target,
                     "verified_files": verified["files_verified"]})
        save_receipt(receipt, plan)

        # Recheck both exact tips immediately before the ordinary fast-forward push.
        # No force, mirror, default-branch protection change, or GitHub push occurs.
        require(remote_main(root, args.github_url) == args.expected_github_sha,
                "GitHub main changed before publication")
        require(remote_main(root, args.gitlab_url) == before,
                "GitLab main changed before publication")
        run(root, "push", "--porcelain", args.gitlab_url, target + ":refs/heads/main")

    require(remote_main(root, args.github_url) == args.expected_github_sha,
            "GitHub main changed during verification")
    require(remote_main(root, args.gitlab_url) == target,
            "GitLab main changed during verification; inspect the current tip")
    fetch_main(root, args.gitlab_url)
    github_tree = git(root, "rev-parse", args.expected_github_sha + "^{tree}")
    gitlab_tree = git(root, "rev-parse", target + "^{tree}")
    require(github_tree == gitlab_tree == args.expected_tree, "Remote content tree differs")
    readme_github = git(root, "rev-parse", args.expected_github_sha + ":README.md")
    readme_gitlab = git(root, "rev-parse", target + ":README.md")
    require(readme_github == readme_gitlab, "README blob differs")
    require_ancestor(root, args.expected_gitlab_main, target)
    require(remote_default(root, args.github_url) == remote_default(root, args.gitlab_url) == "refs/heads/main",
            "A remote default branch changed")
    require(not git(root, "status", "--porcelain", "--untracked-files=all"), "Source checkout became dirty")
    verified_again = verification(root)
    require(verified_again == verified, "Repository verification changed during synchronization")
    report = {"status": "MAIN_REPOSITORIES_CONTENT_VERIFIED", "github_commit": args.expected_github_sha,
              "gitlab_commit": target, "same_tree": True, "tree_sha": github_tree,
              "same_readme_blob": True, "readme_blob_sha": readme_github,
              "files_verified": verified["files_verified"], "github_default_branch": "main",
              "gitlab_default_branch": "main", "original_gitlab_history_retained": True,
              "github_was_not_pushed": True, "force_push_used": False,
              "original_experiment_checkout_modified": False, "receipt": str(receipt),
              "already_matched_before_this_run": already_matches,
              "scope": "Identical main-branch files with separate platform histories; commit SHAs may differ"}
    plan.update({"state": "verified", "verification": report})
    save_receipt(receipt, plan)
    print("MAIN_REPOSITORIES_CONTENT_VERIFIED", json.dumps(report, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected-github-sha", required=True)
    parser.add_argument("--expected-tree", required=True)
    parser.add_argument("--expected-gitlab-main", required=True)
    parser.add_argument("--github-url", default=GITHUB_URL, help="Defaults to the project's GitHub SSH URL")
    parser.add_argument("--gitlab-url", default=GITLAB_URL, help="Defaults to the project's GitLab SSH URL")
    parser.add_argument("--receipt", type=Path, help="Optional receipt path outside the checkout")
    args = parser.parse_args()
    for value in (args.expected_github_sha, args.expected_tree, args.expected_gitlab_main):
        require(valid_sha(value), "Expected commit/tree identity must be a full lowercase Git SHA")
    require(args.github_url != args.gitlab_url, "The two remote destinations must differ")
    synchronize(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        print("MAIN_REPOSITORY_SYNC_ERROR:", error, file=sys.stderr)
        sys.exit(1)

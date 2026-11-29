#!/usr/bin/env bash
# Run manually on Mac M1 after ACTION_TARGET_TRAINING_COMPLETE.
set -euo pipefail
[[ $(uname -s) == Darwin ]] || { printf 'Run this on the Mac.\n' >&2; exit 2; }
KINOVA_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
KINOVA_HOST=yitongw@172.26.79.185
KINOVA_BASE=/Users/arshwu/Desktop/11785/kinova-final-evidence-2026-11-27/runtime-action-target-training
mkdir -p "$KINOVA_BASE"
KINOVA_COPY=$(mktemp -d "$KINOVA_BASE/evidence-copy.XXXXXX")
remote_anchor() {
  ssh -T "$KINOVA_HOST" /usr/bin/python3 -B - <<'PY'
from pathlib import Path
import hashlib,json,re
base=Path('/home/yitongw/kinova-work/kinova_wheel_project/runs/diagnostics')
job=Path((base/'LATEST_ACTION_TARGET_TRAINING_JOB.txt').read_text().strip())
assert job.parent==base and re.fullmatch(r'action-target-training\.[A-Za-z0-9_]+',job.name)
assert job.resolve()==job and not job.is_symlink()
assert json.loads((job/'job_status.json').read_text())['status']=='complete'
assert json.loads((job/'action_target_training_job_summary.json').read_text())['status']=='offline_action_target_training_complete'
index=job/'action_target_training_job_files.sha256'
print(json.dumps(dict(directory=str(job),snapshot_sha256=hashlib.sha256(index.read_bytes()).hexdigest())))
PY
}
remote_anchor > "$KINOVA_COPY/remote_before.json"
KINOVA_REMOTE=$(python3 -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["directory"])' "$KINOVA_COPY/remote_before.json")
KINOVA_SHA=$(python3 -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["snapshot_sha256"])' "$KINOVA_COPY/remote_before.json")
KINOVA_LOCAL="$KINOVA_COPY/${KINOVA_REMOTE##*/}"
mkdir "$KINOVA_LOCAL"
rsync -rlpt --partial --progress "$KINOVA_HOST:$KINOVA_REMOTE/" "$KINOVA_LOCAL/"
remote_anchor > "$KINOVA_COPY/remote_after.json"
cmp "$KINOVA_COPY/remote_before.json" "$KINOVA_COPY/remote_after.json"
KINOVA_PRESENTATION=$(mktemp -d "$KINOVA_BASE/presentation-copy.XXXXXX")
python3 -u -B "$KINOVA_TOOLS/verify_action_target_training.py" --root "$KINOVA_LOCAL" \
  --expected-manifest-sha256 "$KINOVA_SHA" \
  --presentation-dir "$KINOVA_PRESENTATION/${KINOVA_REMOTE##*/}" | tee "$KINOVA_COPY/verification_console.txt"
printf '%s\n' "$KINOVA_LOCAL" > "$KINOVA_BASE/LATEST_ACTION_TARGET_TRAINING_MAC_BACKUP.txt"
printf '%s\n' "$KINOVA_PRESENTATION/${KINOVA_REMOTE##*/}" > "$KINOVA_BASE/LATEST_ACTION_TARGET_TRAINING_MAC_PRESENTATION.txt"

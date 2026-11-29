#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Darwin ]]; then
  printf '%s\n' 'Run this downloader in Mac Terminal M1, not in the remote VS Code terminal.' >&2
  exit 1
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REMOTE_HOST=${KINOVA_REMOTE_HOST:-yitongw@172.26.79.185}
REMOTE_DIAG=/home/yitongw/kinova-work/kinova_wheel_project/runs/diagnostics
MAC_BASE=${KINOVA_EVIDENCE_BASE:-/Users/arshwu/Desktop/11785/kinova-final-evidence-2026-11-27/runtime-classical-first-final}
NUMERICAL_JOB=${KINOVA_FINAL_NUMERICAL_JOB:-/Users/arshwu/Desktop/11785/kinova-final-evidence-2026-11-27/runtime-action-target-final/evidence-copy.JPKtxI/action-target-final.e4uee511}
REPAIR_JOB=${KINOVA_ACCEPTED_REPAIR_JOB:-/Users/arshwu/Desktop/11785/kinova-final-evidence-2026-11-27/runtime-classical-first-advance/evidence-copy.Ukfmt8/classical-first-advance.q7xg5niq}
mkdir -p "$MAC_BASE"
TRANSFER_DIR=$(mktemp -d "$MAC_BASE/evidence-copy.XXXXXX")

ssh "$REMOTE_HOST" /usr/bin/python3 - "$REMOTE_DIAG" > "$TRANSFER_DIR/remote_receipt.before.json" <<'PY'
import hashlib,json,pathlib,re,sys
root=pathlib.Path(sys.argv[1]).resolve()
pointer=root/'LATEST_CLASSICAL_FIRST_FINAL_JOB.txt'
if not pointer.is_file(): raise SystemExit('No complete frozen final evaluation pointer exists. Finish the remote job first.')
job=pathlib.Path(pointer.read_text().strip()).resolve()
if job.parent!=root or re.fullmatch(r'classical-first-final\.[A-Za-z0-9_]+',job.name) is None:
    raise SystemExit('Unexpected remote frozen final evaluation path')
summary=json.loads((job/'frozen_final_comparison.json').read_text())
if summary.get('status')!='complete' or not summary.get('source_unchanged'):
    raise SystemExit('Remote frozen final evaluation is not complete')
index=job/'classical_first_final_files.sha256'
if not index.is_file(): raise SystemExit('Remote frozen final evaluation index is missing')
print(json.dumps({'job':str(job),'name':job.name,'snapshot_sha256':hashlib.sha256(index.read_bytes()).hexdigest()}))
PY

REMOTE_JOB=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["job"])' "$TRANSFER_DIR/remote_receipt.before.json")
JOB_NAME=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$TRANSFER_DIR/remote_receipt.before.json")
EXPECTED_SHA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_sha256"])' "$TRANSFER_DIR/remote_receipt.before.json")
mkdir -p "$TRANSFER_DIR/$JOB_NAME"
rsync -rlpt --partial --progress "$REMOTE_HOST:$REMOTE_JOB/" "$TRANSFER_DIR/$JOB_NAME/"

ssh "$REMOTE_HOST" /usr/bin/python3 - "$REMOTE_JOB" > "$TRANSFER_DIR/remote_receipt.after.json" <<'PY'
import hashlib,json,pathlib,sys
job=pathlib.Path(sys.argv[1])
index=job/'classical_first_final_files.sha256'
summary=json.loads((job/'frozen_final_comparison.json').read_text())
if summary.get('status')!='complete': raise SystemExit('Remote frozen final evaluation status changed during transfer')
print(json.dumps({'job':str(job),'name':job.name,'snapshot_sha256':hashlib.sha256(index.read_bytes()).hexdigest()}))
PY
cmp "$TRANSFER_DIR/remote_receipt.before.json" "$TRANSFER_DIR/remote_receipt.after.json"
PRESENTATION_PARENT=$(mktemp -d "$MAC_BASE/presentation-copy.XXXXXX")
LOG_FILE=$(mktemp "$MAC_BASE/download-verification.XXXXXX")
python3 -B "$SCRIPT_DIR/verify_frozen_final.py" \
  --root "$TRANSFER_DIR/$JOB_NAME" \
  --expected-manifest-sha256 "$EXPECTED_SHA" \
  --numerical-job "$NUMERICAL_JOB" \
  --repair-job "$REPAIR_JOB" \
  --presentation-dir "$PRESENTATION_PARENT/$JOB_NAME" | tee "$LOG_FILE"
printf '%s\n' "$TRANSFER_DIR/$JOB_NAME" > "$MAC_BASE/LATEST_VERIFIED_FROZEN_FINAL.txt"
printf '%s\n' "$PRESENTATION_PARENT/$JOB_NAME" > "$MAC_BASE/LATEST_PRESENTATION_FROZEN_FINAL.txt"
printf 'VERIFICATION_LOG: %s\n' "$LOG_FILE"

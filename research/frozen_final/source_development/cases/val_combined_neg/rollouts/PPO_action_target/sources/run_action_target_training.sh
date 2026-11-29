#!/usr/bin/env bash
# User-run CPU training only; no policy rollout or new simulator scene.
set -euo pipefail
KINOVA_TARGET_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
/home/yitongw/.venvs/kinova-wheel/bin/python -u -B \
  "$KINOVA_TARGET_TOOLS/start_action_target_job.py" "$@"

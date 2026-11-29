#!/usr/bin/env bash
# User-run saved-state audit followed by four filtered development rollouts.
set -euo pipefail
KINOVA_FAR_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
/home/yitongw/.venvs/kinova-wheel/bin/python -u -B \
  "$KINOVA_FAR_TOOLS/run_far_guard_job.py" "$@"

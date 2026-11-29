#!/usr/bin/env bash
# User-run four-rollout CFM development comparison; no fitting or held-out tests.
set -euo pipefail
KINOVA_CFM_LOOP_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
/home/yitongw/.venvs/kinova-wheel/bin/python -u -B \
  "$KINOVA_CFM_LOOP_TOOLS/run_cfm_closed_loop_job.py" "$@"

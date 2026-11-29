#!/usr/bin/env bash
# User-run CFM startup only; no physics/ROS rollout or existing-model retraining.
set -euo pipefail
KINOVA_CFM_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
/home/yitongw/.venvs/kinova-wheel/bin/python -u -B \
  "$KINOVA_CFM_TOOLS/start_cfm_job.py" "$@"

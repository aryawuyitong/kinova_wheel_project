#!/usr/bin/env bash
# Literature-reviewed empirical development trial; starts simulation only when run manually.
set -euo pipefail
KINOVA_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
/home/yitongw/.venvs/kinova-wheel/bin/python -u -B \
  "$KINOVA_TOOLS/run_terminal_hold_job.py" "$@"

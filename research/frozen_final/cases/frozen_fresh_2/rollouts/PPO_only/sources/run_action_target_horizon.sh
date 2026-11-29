#!/usr/bin/env bash
# Run on the remote machine in VS Code Terminal 1.
set -euo pipefail
KINOVA_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /home/yitongw/.venvs/kinova-wheel/bin/python -u -B "$KINOVA_TOOLS/run_horizon_job.py" "$@"

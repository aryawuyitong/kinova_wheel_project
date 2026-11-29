#!/usr/bin/env bash
# Run manually on the remote GPU host in VS Code Terminal1.
set -euo pipefail
KINOVA_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
KINOVA_MPL_CACHE=$(mktemp -d /tmp/kinova-advance-repair-mpl.XXXXXX)
export MPLCONFIGDIR="$KINOVA_MPL_CACHE"
trap 'rm -rf -- "$KINOVA_MPL_CACHE"' EXIT
/home/yitongw/.venvs/kinova-wheel/bin/python -u -B \
  "$KINOVA_TOOLS/run_advance_repair_job.py" "$@"

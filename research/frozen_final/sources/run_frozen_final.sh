#!/usr/bin/env bash
# Execute manually in VS Code Terminal1 on the remote GPU machine.
set -euo pipefail
KINOVA_TOOLS=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
KINOVA_MPL_CACHE=$(mktemp -d /tmp/kinova-frozen-final-mpl.XXXXXX)
export MPLCONFIGDIR="$KINOVA_MPL_CACHE"
trap 'rm -rf -- "$KINOVA_MPL_CACHE"' EXIT
/home/yitongw/.venvs/kinova-wheel/bin/python -u -B \
  "$KINOVA_TOOLS/run_frozen_final_job.py" "$@"

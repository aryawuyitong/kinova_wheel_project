# Source this file from any working directory in Bash or Zsh.
# For ROS terminals, also run: source /opt/ros/humble/setup.bash
# Run every ROS node and RViz on the same server and ROS domain.
if [ -n "${BASH_VERSION:-}" ]; then
    _kinova_diag_source="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
    _kinova_diag_source="${(%):-%N}"
else
    printf '%s\n' 'Source env_setup.sh using Bash or Zsh.' >&2
    return 1
fi

_kinova_diag_tools="$(cd -- "$(dirname -- "$_kinova_diag_source")" && pwd -P)"
export KINOVA_PROJECT="$(cd -- "$_kinova_diag_tools/../.." && pwd -P)"
export KINOVA_TOOLS="$KINOVA_PROJECT/scripts/diagnostics"
export KINOVA_SIM_PY="${KINOVA_SIM_PY:-$HOME/.venvs/kinova-wheel/bin/python}"
export KINOVA_EVIDENCE="$KINOVA_PROJECT/runs/diagnostics"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-87}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
unset _kinova_diag_source _kinova_diag_tools

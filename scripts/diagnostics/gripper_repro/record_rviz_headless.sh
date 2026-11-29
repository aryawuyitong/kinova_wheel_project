#!/usr/bin/env bash
# Record the gripper-held-wheel ROS scene on an Xvfb display.
# The ROS bridge must already be publishing /kinova_gripper/scene and /joint_states.

set -eo pipefail
source /opt/ros/humble/setup.bash
set -u

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 SCENE_DIR OUTPUT_MP4 [DURATION_SECONDS]" >&2
  exit 2
fi

scene_dir=$(realpath "$1")
output_mp4=$(realpath -m "$2")
duration=${3:-30}
display=${KINOVA_RVIZ_DISPLAY:-:88}

if [[ ! $duration =~ ^[1-9][0-9]*$ ]]; then
  echo "DURATION_SECONDS must be a positive integer" >&2
  exit 2
fi
if [[ ! $display =~ ^:[0-9]+$ ]]; then
  echo "KINOVA_RVIZ_DISPLAY must look like :88" >&2
  exit 2
fi
if [[ ! -f $scene_dir/kinova_gripper.rviz || ! -f $scene_dir/robot_state.yaml ]]; then
  echo "Scene files are missing; run prepare_gripper_scene.py first" >&2
  exit 2
fi
for executable in Xvfb xdpyinfo rviz2 ros2 ffmpeg; do
  if ! command -v "$executable" >/dev/null 2>&1; then
    echo "Required executable is missing: $executable" >&2
    exit 2
  fi
done
if xdpyinfo -display "$display" >/dev/null 2>&1; then
  echo "Display $display is already in use; set a different KINOVA_RVIZ_DISPLAY" >&2
  exit 2
fi

mkdir -p "$(dirname "$output_mp4")"
xvfb_pid=
robot_state_pid=
rviz_pid=
cleanup() {
  for process_id in "$rviz_pid" "$robot_state_pid" "$xvfb_pid"; do
    if [[ -n $process_id ]]; then
      kill "$process_id" 2>/dev/null || true
    fi
  done
  for process_id in "$rviz_pid" "$robot_state_pid" "$xvfb_pid"; do
    if [[ -n $process_id ]]; then
      wait "$process_id" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

Xvfb "$display" -screen 0 1600x1000x24 -nolisten tcp \
  >"$output_mp4.xvfb.log" 2>&1 &
xvfb_pid=$!
ready=false
for ((attempt = 0; attempt < 50; attempt++)); do
  if xdpyinfo -display "$display" >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 0.2
done
if [[ $ready != true ]]; then
  echo "Xvfb did not become ready; inspect $output_mp4.xvfb.log" >&2
  exit 1
fi

DISPLAY="$display" ros2 run robot_state_publisher robot_state_publisher \
  --ros-args --params-file "$scene_dir/robot_state.yaml" \
  >"$output_mp4.robot_state.log" 2>&1 &
robot_state_pid=$!

DISPLAY="$display" LIBGL_ALWAYS_SOFTWARE=true QT_X11_NO_MITSHM=1 \
  rviz2 -d "$scene_dir/kinova_gripper.rviz" \
  >"$output_mp4.rviz.log" 2>&1 &
rviz_pid=$!
sleep 4
if ! kill -0 "$rviz_pid" 2>/dev/null; then
  echo "RViz exited early; inspect $output_mp4.rviz.log" >&2
  exit 1
fi

echo "Starting RViz video capture. Resume a paused live loop from another ROS terminal."
ffmpeg -nostdin -hide_banner -loglevel warning -y \
  -f x11grab -framerate 10 -video_size 1600x1000 \
  -i "${display}.0+0,0" -t "$duration" \
  -c:v mpeg4 -q:v 3 -pix_fmt yuv420p "$output_mp4"

if [[ ! -s $output_mp4 ]]; then
  echo "No video was recorded; inspect the FFmpeg and RViz logs" >&2
  exit 1
fi
echo "Recorded $output_mp4"
echo "Inspect the video: it must show moving gripper, wheel, hub, and leg."

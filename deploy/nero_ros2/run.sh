#!/usr/bin/env bash
set -euo pipefail
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-86}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
source "$(dirname "${BASH_SOURCE[0]}")/middleware.sh"
source "$(dirname "${BASH_SOURCE[0]}")/runtime_python.sh"
nero_use_runtime_python
export ROS_LOG_DIR="${ROS_LOG_DIR:-$runtime/logs}"
mkdir -p "$ROS_LOG_DIR"
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
source "$runtime/ws/install/setup.bash"
set -u
source "$(dirname "${BASH_SOURCE[0]}")/moveit_overlay.sh"
exec ros2 launch nero_loom bringup.launch.py "$@"

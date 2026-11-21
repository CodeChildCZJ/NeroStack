#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-86}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
source "$(dirname "${BASH_SOURCE[0]}")/middleware.sh"
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
source "$runtime/ws/install/setup.bash"
set -u
exec "$runtime/venv/bin/python" -m nero_runtime.scene_clouds "$@"

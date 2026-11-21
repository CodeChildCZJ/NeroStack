#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-86}"
export ROS_LOCALHOST_ONLY=1
source "$(dirname "${BASH_SOURCE[0]}")/middleware.sh"
source "$(dirname "${BASH_SOURCE[0]}")/runtime_python.sh"
nero_use_runtime_python
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
source "$runtime/ws/install/setup.bash"
set -u
config="${1:-$repo_root/deploy/nero_ros2/perception.example.yaml}"
exec ros2 launch nero_loom perception.launch.py "config:=$config"

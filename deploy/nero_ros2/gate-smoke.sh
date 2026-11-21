#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
export ROS_DOMAIN_ID="${NERO_SMOKE_ROS_DOMAIN_ID:-$((100 + $$ % 100))}"
export ROS_LOCALHOST_ONLY=1
source "$(dirname "${BASH_SOURCE[0]}")/middleware.sh"
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
source "$runtime/ws/install/setup.bash"
set -u
source "$repo_root/deploy/nero_ros2/moveit_overlay.sh"
exec "$runtime/venv/bin/python" "$repo_root/deploy/nero_ros2/gate_smoke.py" "$@"

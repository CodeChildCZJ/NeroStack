#!/usr/bin/env bash
set -euo pipefail
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-86}"
export ROS_LOCALHOST_ONLY=1
source "$(dirname "${BASH_SOURCE[0]}")/middleware.sh"
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
source "$runtime/ws/install/setup.bash"
source "$runtime/camera_ws/install/setup.bash"
set -u
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
sdk_site="$("$runtime/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export PYTHONPATH="$sdk_site:${PYTHONPATH:-}"
exec ros2 launch nero_loom cameras.launch.py "$@"

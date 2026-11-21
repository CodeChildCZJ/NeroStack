#!/usr/bin/env bash
set -euo pipefail
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-87}"
export ROS_LOCALHOST_ONLY=1
source "$(dirname "${BASH_SOURCE[0]}")/middleware.sh"
set +u
source /opt/ros/humble/setup.bash
set -u
exec ros2 bag play "$@"

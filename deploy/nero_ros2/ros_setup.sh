#!/usr/bin/env bash
# Keep the supported Humble default while allowing another installation prefix.
nero_source_ros_base() {
  local setup="${NERO_ROS_SETUP:-${NERO_ROS_PREFIX:-/opt/ros/humble}/setup.bash}"
  if [ ! -f "$setup" ]; then
    echo "ROS setup is missing: $setup. Set NERO_ROS_SETUP or NERO_ROS_PREFIX." >&2
    return 1
  fi
  setup="$(cd "$(dirname "$setup")" && pwd)/$(basename "$setup")" || return
  local prefix
  prefix="$(cd "${NERO_ROS_PREFIX:-$(dirname "$setup")}" && pwd)" || return
  export NERO_ROS_SETUP="$setup"
  export NERO_ROS_PREFIX="$prefix"
  source "$setup"
}

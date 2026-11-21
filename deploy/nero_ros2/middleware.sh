#!/usr/bin/env bash
# Keep WSL image transport and discovery on the tested local DDS profile.
# Callers can select another RMW or explicit Cyclone configuration.
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
if [ "$RMW_IMPLEMENTATION" = rmw_cyclonedds_cpp ] && [ "${ROS_LOCALHOST_ONLY:-1}" = 1 ]; then
  middleware_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file://$middleware_root/cyclonedds.xml}"
fi

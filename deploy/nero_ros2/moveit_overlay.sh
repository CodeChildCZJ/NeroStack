#!/usr/bin/env bash
# Source after the ROS/workspace setup files; keep /opt/ros untouched.
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
fix_install="$runtime/moveit_tem_fix/install"
case "${NERO_USE_MOVEIT_FIX:-1}" in
  0)
    unset NERO_MOVEIT_FIX_LIBRARY
    return 0
    ;;
  1) ;;
  *) echo "NERO_USE_MOVEIT_FIX must be 0 or 1." >&2; return 1 ;;
esac
fix_library="$fix_install/lib/libmoveit_trajectory_execution_manager.so.2.5.10"
if [ ! -f "$fix_library" ] || [ ! -f "$fix_install/package-version.txt" ]; then
  echo "MoveIt shutdown fix is missing; run build_moveit_fix.sh first." >&2
  return 1
fi
if [ "$(cat "$fix_install/package-version.txt")" != \
     "$(dpkg-query -W -f='${Version}' ros-humble-moveit-ros-planning)" ]; then
  echo "MoveIt package changed; rebuild and validate the shutdown fix." >&2
  return 1
fi
export LD_LIBRARY_PATH="$fix_install/lib:${LD_LIBRARY_PATH:-}"
export NERO_MOVEIT_FIX_LIBRARY="$fix_library"

#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
set -u
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
fix="$runtime/moveit_tem_fix"
mkdir -p "$fix"
version="$(dpkg-query -W -f='${Version}' ros-humble-moveit-ros-planning)"
if [[ "$version" != 2.5.10-* ]]; then
  echo "This backport requires exactly MoveIt 2.5.10; installed: $version" >&2
  exit 1
fi
printf '%s  %s\n' \
  4c6216ad81112855eb467ef5d83e3210f43c8317d382e922f9045dabd19d7d1c \
  "$NERO_ROS_PREFIX/include/moveit/trajectory_execution_manager/trajectory_execution_manager.h" \
  | sha256sum --check --status
original="$fix/trajectory_execution_manager.original.cpp"
if [ ! -s "$original" ]; then
  curl -fL --connect-timeout 10 --max-time 120 --retry 2 \
    https://raw.githubusercontent.com/moveit/moveit2/2.5.10/moveit_ros/planning/trajectory_execution_manager/src/trajectory_execution_manager.cpp \
    -o "$original"
fi
python3 "$repo_root/deploy/nero_ros2/moveit_tem_fix/prepare.py" \
  "$original" "$fix/trajectory_execution_manager.cpp"
cmake -S "$repo_root/deploy/nero_ros2/moveit_tem_fix" -B "$fix/build" \
  -DLOOM_TEM_SOURCE="$fix/trajectory_execution_manager.cpp" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' \
  -DCMAKE_INSTALL_PREFIX="$fix/install" -DBUILD_TESTING=OFF
cmake --build "$fix/build" --parallel 1
cmake --install "$fix/build"
printf '%s\n' "$version" > "$fix/install/package-version.txt"

#!/usr/bin/env bash
set -euo pipefail
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
vendor="$runtime/camera_ws/src/OrbbecSDK_ROS2"
revision=0ea4ab68f5b8ddf22998b7c45d251dc58ea2779e
mkdir -p "$runtime/camera_ws/src"
if [ ! -d "$vendor/.git" ]; then
  git clone --depth 1 --branch main https://github.com/orbbec/OrbbecSDK_ROS2.git "$vendor"
fi
if [ -n "$(git -C "$vendor" status --porcelain)" ]; then
  echo 'Camera driver source is modified; choose another runtime.' >&2
  exit 1
fi
if [ "$(git -C "$vendor" rev-parse HEAD)" != "$revision" ]; then
  git -C "$vendor" fetch origin "$revision"
  git -C "$vendor" checkout --detach "$revision"
fi
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
set -u
cd "$runtime/camera_ws"
colcon build --symlink-install --parallel-workers 1 \
  --packages-up-to orbbec_camera --cmake-args -DBUILD_TESTING=OFF -DINSTALL_UDEV_RULES=OFF \
  -DCMAKE_CXX_FLAGS=-Wno-error=unused-variable
# Parse the launch description without starting the driver or opening a camera.
set +u
source install/setup.bash
set -u
ros2 launch orbbec_camera dabai_dcw.launch.py --show-args

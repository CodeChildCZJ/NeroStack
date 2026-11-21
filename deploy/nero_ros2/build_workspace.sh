#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
vendor="$runtime/ws/src/agx_arm_ros"
vendor_commit=dee6f1fd7bf789a404e3be38250bb6bd2d6a1478
mkdir -p "$runtime/ws/src"
if [ ! -d "$vendor/.git" ]; then
  git clone --branch ros2 https://github.com/agilexrobotics/agx_arm_ros.git "$vendor"
fi
if [ -n "$(git -C "$vendor" status --porcelain)" ]; then
  echo "Vendor source is modified; refusing to build it as the pinned version." >&2
  exit 1
fi
if [ "$(git -C "$vendor" rev-parse HEAD)" != "$vendor_commit" ]; then
  git -C "$vendor" fetch origin "$vendor_commit"
  git -C "$vendor" checkout --detach "$vendor_commit"
fi
git -C "$vendor" submodule update --init --recursive
for package in nero_loom nero_image_proc; do
adapter="$runtime/ws/src/$package"
if [ -e "$adapter" ] || [ -L "$adapter" ]; then
  if [ "$(readlink -f "$adapter")" != "$(readlink -f "$repo_root/ros2/$package")" ]; then
    echo "Runtime workspace belongs to another checkout; choose NERO_ROS_RUNTIME." >&2
    exit 1
  fi
else
  ln -s "$repo_root/ros2/$package" "$adapter"
fi
done
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
set -u
cd "$runtime/ws"
colcon build --symlink-install --parallel-workers 1 \
  --packages-select agx_arm_description agx_arm_msgs agx_arm_ctrl agx_arm_moveit nero_image_proc nero_loom \
  --cmake-args -DBUILD_TESTING=OFF
python3 -m venv --system-site-packages "$runtime/venv"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-20}"
export PIP_RETRIES="${PIP_RETRIES:-2}"
"$runtime/venv/bin/python" -m pip install --upgrade pip 'setuptools>=68,<80' wheel
# Humble's cv_bridge uses the Ubuntu NumPy 1.x ABI.
"$runtime/venv/bin/python" -m pip install --no-build-isolation -e "$repo_root[test,nero-policy]" 'numpy>=1.23,<1.25' 'ruckig==0.19.4'
bash "$repo_root/deploy/nero_ros2/build_moveit_fix.sh"

#!/usr/bin/env bash
set -euo pipefail

# Run with sudo on Ubuntu 22.04, including Ubuntu under WSL2.
if [ "$(id -u)" != 0 ]; then
  echo "Run this installer with sudo." >&2
  exit 1
fi
. /etc/os-release
if [ "$ID" != ubuntu ] || [ "$VERSION_CODENAME" != jammy ]; then
  echo "This profile requires Ubuntu 22.04 / ROS 2 Humble." >&2
  exit 1
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg git build-essential cmake pkg-config
if [ ! -s /usr/share/keyrings/nero-ros-archive-keyring.gpg ]; then
  curl -fsSL --connect-timeout 10 --max-time 60 --retry 2 \
    https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/nero-ros-archive-keyring.gpg
fi
mirror="${NERO_ROS_APT_URL:-https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu}"
printf 'deb [arch=%s signed-by=/usr/share/keyrings/nero-ros-archive-keyring.gpg] %s jammy main\n' \
  "$(dpkg --print-architecture)" "$mirror" \
  > /etc/apt/sources.list.d/nero-ros2.list
apt-get update -qq
apt-get install -y --no-install-recommends \
  ros-humble-ros-base ros-humble-moveit ros-humble-moveit-servo ros-humble-moveit-ros-perception \
  ros-humble-ros2-control ros-humble-ros2-controllers \
  ros-humble-topic-tools ros-humble-xacro ros-humble-cv-bridge ros-humble-message-filters \
  ros-humble-topic-based-ros2-control \
  ros-humble-rmw-cyclonedds-cpp \
  ros-humble-image-proc ros-humble-depth-image-proc ros-humble-image-geometry \
  ros-humble-image-transport ros-humble-rosbag2 \
  ros-humble-camera-info-manager ros-humble-image-publisher \
  ros-humble-diagnostic-updater ros-humble-statistics-msgs ros-humble-backward-ros \
  ros-humble-tf2-sensor-msgs libusb-1.0-0-dev libeigen3-dev libdw-dev nlohmann-json3-dev \
  python3-colcon-common-extensions python3-venv python3-pip \
  python3-numpy python3-scipy python3-yaml python3-pil python3-pytest

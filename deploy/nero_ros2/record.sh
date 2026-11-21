#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 1 ]; then
  echo 'Usage: record.sh OUTPUT_BAG [additional ros2 bag record options]' >&2
  exit 2
fi
bag_path="$1"
shift
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-86}"
export ROS_LOCALHOST_ONLY=1
source "$(dirname "${BASH_SOURCE[0]}")/middleware.sh"
set +u
source "$(dirname "${BASH_SOURCE[0]}")/ros_setup.sh"
nero_source_ros_base
set -u
topics=(/tf /tf_static /joint_states /feedback/joint_states /feedback/motor_status /nero/runtime /nero/feedback_evidence /nero/command_gate/state /nero/camera_calibration/state /nero/scene_clouds/state)
for camera in cam_high cam_wrist; do
  topics+=("/$camera/color/image_raw" "/$camera/color/camera_info"
           "/$camera/depth/image_raw" "/$camera/depth/camera_info")
done
for camera in cam_high cam_wrist; do
  topics+=("/nero/$camera/image_raw" "/nero/$camera/depth_registered" "/nero/$camera/camera_info" "/nero/$camera/points" "/nero/$camera/scene_points")
done
exec ros2 bag record -o "$bag_path" "$@" "${topics[@]}"

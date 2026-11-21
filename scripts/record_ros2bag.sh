#!/usr/bin/env bash
# 录制一段 VLA 训练 episode（ros2 bag 版）
# usage: bash scripts/record_ros2bag.sh ep_001

set -e
NAME="${1:-ep_$(date +%Y%m%d_%H%M%S)}"
OUTDIR="data/raw/$NAME"

mkdir -p data/raw

echo "录制到 $OUTDIR ..."
echo "按 Ctrl+C 停止"

ros2 bag record -o "$OUTDIR" \
  /camera/color/image_raw \
  /camera/color/camera_info \
  /camera/depth/image_raw \
  /camera/depth/camera_info \
  /feedback/joint_states \
  /feedback/tcp_pose \
  /feedback/arm_status \
  /feedback/gripper_status \
  /control/joint_states \
  /control/move_j \
  /control/move_p

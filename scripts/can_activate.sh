#!/usr/bin/env bash
# 激活 CAN 模块，1Mbps（NERO/Piper 的标准波特率）
# usage: sudo bash scripts/can_activate.sh [can0]

set -e
PORT="${1:-can0}"

if ! ip link show "$PORT" >/dev/null 2>&1; then
  echo "[!] 找不到 $PORT，先确认 USB-CAN 模块插上了。"
  echo "    可用接口："
  ip link show | grep -E 'can[0-9]'
  exit 1
fi

# 如果已经 up，先 down
sudo ip link set "$PORT" down 2>/dev/null || true

# 启用，1Mbps
sudo ip link set "$PORT" up type can bitrate 1000000

ip -details link show "$PORT"
echo ""
echo "✓ $PORT 已激活 @ 1Mbps"
echo "  跑 'candump $PORT' 查看数据流"

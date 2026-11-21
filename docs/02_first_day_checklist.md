# 第一天调试 Checklist

> NERO 机械臂 + Orbbec 相机 (实际是 2 台 DaBai DCW, 见 docs/orbbec_depth_design.md)，从拆箱到 ROS2 联调
> 配套代码：`scripts/test_can.py`, `scripts/test_nero_minimal.py`

---

## 0. 准备物料

- [ ] NERO 机械臂 + 适配器 + XT30 航插线
- [ ] USB ↔ CAN 模块（Type-C 转 USB-A）
- [ ] 网线（如果想走以太网/连 web UI）
- [ ] Orbbec DaBai DCW 相机 ×2 (实测走 USB2.0 也够两路彩色+深度 30 fps)
- [ ] PC：Ubuntu 20.04 / 22.04（推荐）/ 24.04
- [ ] Python ≥ 3.8

---

## 1. 装环境

```bash
# pip 包
pip3 install python-can
git clone https://github.com/agilexrobotics/pyAgxArm.git
cd pyAgxArm && pip3 install .
# 或直接用本地 refs/ 里的：
pip3 install -e refs/repos/pyAgxArm

# 系统包
sudo apt update && sudo apt install can-utils ethtool
```

---

## 2. 硬件接线（CAN）

- [ ] CAN 模块的 **H 接 NERO 黄线**，**L 接 NERO 蓝线**
- [ ] 必须剥皮露铜，螺丝拧紧
- [ ] CAN 模块插到 PC

---

## 3. 上电 + 看指示灯

- [ ] XT30 接好，开电
- [ ] 等待 NERO 指示灯变绿（红→绿，约 20-60s）
- [ ] 灯不变绿 → 检查 24V 适配器有没有输出

---

## 4. 激活 CAN

```bash
sudo ip link set can0 up type can bitrate 1000000
ip -details link show can0     # 检查 state 是不是 UP
```

或者用 `refs/repos/agx_arm_ros_ros2/scripts/can_activate.sh`。

---

## 5. 验证有数据（先别写代码）

```bash
candump can0
```

如果**没数据**：
- 方法 A：登 web UI（连热点 `agx-7ax-XXX` 或 `192.168.31.1`）→ 打开 CAN 推送
- 方法 B：跑一段 pyAgxArm 调 `set_normal_mode()`：见 `scripts/test_nero_minimal.py`

---

## 6. 🔴 查固件版本（**先做这一步再做后面**）

```bash
python3 scripts/check_firmware.py
```

- 看到 `2.0.5` / `2.0.6` → **立即升级**，转 `docs/01_firmware_upgrade.md`
- 看到 `1.10` / `1.11` / `1.12+` → 决定 `NeroFW.{DEFAULT|V111|V112}`

---

## 7. 试一个安全动作

```bash
python3 scripts/test_nero_minimal.py
```

> ⚠️ 周围清空，准备好按急停

---

## 8. 装 Orbbec 相机 (Linux; Windows 下 DCW 深度要 OrbbecSDK v1 驱动, 见 docs/orbbec_depth_design.md)

```bash
sudo bash refs/repos/OrbbecSDK_ROS2/orbbec_camera/scripts/install_udev_rules.sh
sudo udevadm control --reload-rules && sudo udevadm trigger
# 拔插相机
```

---

## 9. 用 OrbbecViewer 验证相机出图

```bash
cd refs/tools/OrbbecViewer_app
./OrbbecViewer
```

看深度图 + RGB 图，确认硬件 OK。

---

## 10. 启动 ROS2 相机节点

```bash
source /opt/ros/humble/setup.bash
cd refs/repos/OrbbecSDK_ROS2 && colcon build
source install/setup.bash
ros2 launch orbbec_camera gemini_330_series.launch.py
```

另一个终端：
```bash
rviz2
# 看 /camera/color/image_raw 和 /camera/depth/image_raw
```

---

## 11. 启动 NERO ROS2 控制节点

```bash
cd refs/repos/agx_arm_ros_ros2 && colcon build
source install/setup.bash
ros2 launch agx_arm_ctrl start_single_agx_arm.launch.py \
     can_port:=can0 arm_type:=nero effector_type:=none \
     tcp_offset:='[0.0,0.0,0.0,0.0,0.0,0.0]'
```

另一个终端：
```bash
ros2 topic echo /feedback/joint_states
```

---

## 12. 联调

```bash
ros2 topic list | grep -E "(camera|feedback|control)"
```

应看到：
- `/camera/color/image_raw`
- `/camera/depth/image_raw`
- `/camera/color/camera_info`
- `/feedback/joint_states`
- `/feedback/tcp_pose`
- `/feedback/arm_status`
- `/control/move_j`、`/control/move_p` 等

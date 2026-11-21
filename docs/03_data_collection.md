# 数据采集架构（VLA 训练数据）

> 配套：`scripts/record_ros2bag.sh`, `scripts/teleop_*.py`, `configs/recording.yaml`

---

## 一、要录什么（5 元组）

| 维度 | 话题 | 频率 | 备注 |
|---|---|---|---|
| RGB 图像 | `/camera/color/image_raw` | 30 Hz | 主输入 |
| Depth | `/camera/depth/image_raw` | 30 Hz (DCW 实测 29.7) | 可选，看模型是否用; 原始深度, 不对齐 |
| 相机内参 | `/camera/color/camera_info` | 1 帧即可 | 后期投影用 |
| 机器人本体 | `/feedback/joint_states` | 200 Hz | 7 关节角+速度+力矩 |
| TCP 位姿 | `/feedback/tcp_pose` | 200 Hz | 笛卡尔空间 action |
| 夹爪 | `/feedback/gripper_status` | 100 Hz | 开合状态 |
| **action 标签** | `/control/move_j` 或 `/control/move_p` | 10-30 Hz | **teleop 输入**（动捕/主从臂/键盘） |
| 任务标签 | 自定义 `/episode/info` | 离散 | 描述这段录制的 task prompt |

---

## 二、典型架构（teleop 采集）

```
[主从臂 / VR / 键盘] ──→ /control/joint_states  ↓
                                                NERO 控制节点 ──→ /feedback/*  ┐
                                                                              │
[DCW 相机]   ──→ /camera/color/image_raw ──────────────────────────────┐    │
                  /camera/depth/image_raw                                │    │
                                                                        ▼    ▼
                                                              ros2 bag record  (或 LeRobot recorder)
                                                                        │
                                                                        ▼
                                                                .bag → .hdf5 / .parquet
```

---

## 三、关键决策

### 1. 录制框架选哪个？

| 框架 | 优点 | 缺点 | 推荐场景 |
|---|---|---|---|
| `ros2 bag` | 最简单，原生支持 | 后处理要自己 sync 多源时间戳 | 早期验证 |
| **LeRobot recorder** | 原生 HuggingFace 格式，对齐+压缩+episode 切分一体 | 学习成本 | **VLA 训练，强烈推荐** |
| rerun.io + 自写 hook | 可视化最爽 | 不是录制框架 | 调试期 |

### 2. 时间对齐

- 不同话题频率不一样，常用做法：以**图像帧时间戳**为基准，对每张图找最近的 joint_states/tcp_pose 插值
- ROS2 用 `message_filters.ApproximateTimeSynchronizer`
- LeRobot 内部已处理

### 3. action 录什么

| 表征 | 简单性 | 适用模型 |
|---|---|---|
| 绝对关节角 | ★ | 自训轻量模型、SAC/PPO |
| **绝对 TCP 位姿** | ★★ | **OpenVLA / pi0 / RDT 主流** |
| delta 位姿 | 复杂 | 双手/高频/精细操作 |

**新人建议：先录绝对，训练时再决定要不要转 delta。**

### 4. 存储估算

| 数据 | 配置 | 1 小时大小 |
|---|---|---|
| RGB | 640×480 @ 30fps，H.264 压缩 | 200-500 MB |
| RGB | 同上，无压缩 | 22 GB |
| Depth | 640×480 16bit @ 30fps，raw | 20 GB |
| Depth | uint16 PNG 压缩 | 2-5 GB (DCW 实测 ~40-55 KB/帧 ≈ 1.6 MB/s/相机) |
| joint_states | 200 Hz × 7 关节 × 8 字节 | 几 MB |

### 5. 数据集体量参考

| 项目 | episodes 数量 |
|---|---|
| OpenVLA | 1M（多任务全 OXE） |
| 单任务从头训 | 50-200 |
| **新任务 fine-tune** | **20-100 起步** |

---

## 四、采集前必做的标定

| 项 | 怎么做 | 输出 |
|---|---|---|
| **相机内参** | DCW 出厂标定列表 | `device.get_calibration_camera_param_list()`, 经 cam-service 写进 `camera/<color|depth>/<cam>/config.json`; 640x480 彩色 K 用实测映射 |
| **相机外参（手眼标定）** | 用 `easy_handeye` ROS 包，或 `cv2.calibrateHandEye` | `T_camera_base`（眼到手）或 `T_camera_ee`（眼在手） |
| **gripper 开合阈值** | 手动测 | gripper position 0/1 对应的米数 |

---

## 五、最简录制脚本

见 `scripts/record_ros2bag.sh`。

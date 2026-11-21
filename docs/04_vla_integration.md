# VLA 推理 → 机械臂控制 集成路径

> 配套：`scripts/vla_inference_python.py`, `scripts/vla_inference_ros2_node.py`

---

## 两条主流路径

### 路径 A：纯 Python（pyAgxArm 直连，推荐）

```
┌──────────────┐    ┌──────────────────────┐    ┌─────────────┐
│ DCW 相机 ×2  │    │ VLA 推理（PyTorch）  │    │ pyAgxArm    │
│ cam-service  │ ─→ │ pi0 / OpenVLA / RDT  │ ─→ │ move_p/_j   │
│ 30Hz RGB+D   │    │ 50-200 ms/frame      │    │             │
└──────────────┘    └──────────────────────┘    └─────────────┘
                                                       ↓
                                                  CAN 1Mbps
                                                       ↓
                                                    NERO
```

**优点**：延迟最低、依赖少、调试快
**缺点**：图像同步要自写、无现成可视化

### 路径 B：ROS2 解耦

```
[相机节点] /camera/color/image_raw ──┐
                                     ↓
                       [VLA 推理节点] /control/move_p
                                     ↓
                              [arm 节点] → CAN → NERO
```

**优点**：可视化方便、复用现成话题、多 VLA 对比方便
**缺点**：消息序列化延迟 5-20 ms

---

## 关键工程细节

### 1. 控制频率 vs 模型频率

| 模型 | 模型频率 | 接入策略 |
|---|---|---|
| OpenVLA / RDT-1B | 3-5 Hz | 一帧出一个 action，直接 `move_p` |
| pi0 / pi0.5 | 50 Hz action chunk | 用 `move_js`（无插值）配合 chunk |
| 自训轻量模型 | 20-30 Hz | 普通 `move_p` / `move_j` |

### 2. action 表征

| 模型输出 | 下发方式 |
|---|---|
| 绝对位姿 `[x,y,z,qx,qy,qz,qw]` | `move_p(PoseStamped)` |
| 绝对关节角 `[q1..q7]` | `move_j(JointState)` |
| delta 位姿 `[dx,dy,dz,drx,dry,drz]` | 自己累加到当前位姿后 `move_p` |

### 3. 安全护栏（必加）

```python
def safety_check(target_pose):
    # 工作空间限制
    if not (X_MIN < target_pose[0] < X_MAX): return False
    # 相邻帧 delta 阈值（避免模型"抽风"输出大跳变）
    if np.linalg.norm(target_pose[:3] - prev_pose[:3]) > 0.05:
        return False
    return True
```

急停回调：调用 `/emergency_stop` 服务或 SDK `robot.emergency_stop()`。

### 4. 高频场景 → 双进程

- 推理在 GPU 主进程，控制循环在子进程
- `multiprocessing.Queue` 传 action
- 控制循环固定 50-100 Hz 跑

---

## 三种代表性 VLA 对接要点

| 模型 | 输入 | 输出 | 难点 |
|---|---|---|---|
| **OpenVLA** | RGB + lang | 7-DoF delta EE + gripper | 单步出，直接 `move_p(current + delta)` |
| **pi0 / pi0.5** | 多 view + lang + state | 50-step action chunk | 必须 receding horizon |
| **RDT-1B** | RGB + state + lang | 64-step trajectory | 同 pi0 |

**新人建议从 OpenVLA 起步** —— 单步输出最简单。

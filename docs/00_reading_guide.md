# 阅读路线图

> 目标：调通 NERO + DaBai DCW (文中 G330 资料是早期规划, 型号以 docs/orbbec_depth_design.md 为准) → 采数据 → 部署 VLA 模型。
> 排序原则：**先看带图的原网页**，本地 md 只在没网时用（playwright 渲染丢图）。

---

## 🌐 在线文档（推荐，有图有排版）

### 安装 / 第一次通电

| 看什么 | 网址 |
|---|---|
| 🔴 **NERO 用户手册**（安全规范、机械参数、接线图） | https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/air57k7k3nhgeuxb |
| NERO 主从遥操作配置（电气接线图） | https://agilexsupport.yuque.com/staff-hso6mo/ihw47g/ipd8lc3gqxbxk814 |

### 固件升级（web UI 截图为主）

| 看什么 | 网址 |
|---|---|
| 🔴 **NERO 升级 V1.121 教程（中文）** ⭐含 3 个附件下载 | https://agilexsupport.yuque.com/staff-hso6mo/ihw47g/ggux8t4cbypvhgcl |
| Upgrade NERO to V1.121（英文） | https://agilexsupport.yuque.com/staff-hso6mo/ihw47g/qcmvg4z3dz3zuxeg |
| NERO 夹爪 ID7 改为 ID10 | https://agilexsupport.yuque.com/staff-hso6mo/ihw47g/qkdvhl720ygqi4yh |

### web 上位机使用 / 排错

| 看什么 | 网址 |
|---|---|
| NERO 上位机 Q&A | https://agilexsupport.yuque.com/staff-hso6mo/ihw47g/qvlhfsb4hp3hs7m5 |

### CAN 通信

| 看什么 | 网址 |
|---|---|
| Windows 用 CAN 数据分析仪查数据 | https://agilexsupport.yuque.com/staff-hso6mo/ihw47g/do6z0vc7r34po9ed |
| Linux 读底盘 CAN 数据 | https://agilexsupport.yuque.com/staff-hso6mo/ihw47g/nyo7p6zngtqow9a8 |
| 机械臂对外通信协议 2025010 | https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/qii9wce225nvworv |
| NERO CAN 协议（附件下载） | https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/lgof47yv5b4y77bq |

### 模型文件下载入口

| 看什么 | 网址 |
|---|---|
| NERO 模型文件（zip 附件下载） | https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/alsnhlaawartt3k8 |

### 相机

| 看什么 | 网址 / 本地 |
|---|---|
| 🔴 **OrbbecViewer 使用手册（52 页图文 PDF）** | 本地 `refs/pdfs/g330_explore_camera_functions_in_orbbec_viewer.pdf` |
| OrbbecViewer 功能介绍页（原网页） | https://www.orbbec.com/docs/g330-explore-camera-functions-in-orbbec-viewer/ |
| OrbbecSDK Release 下载页 | https://github.com/orbbec/OrbbecSDK/releases |

### GitHub README（GitHub 排版正常）

| 看什么 | 网址 |
|---|---|
| 🔴 **pyAgxArm（Python SDK）** | https://github.com/agilexrobotics/pyAgxArm |
| 🔴 **NERO 首次 CAN 使用指南** | https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/nero/first_time_user_guide_can.md |
| NERO 固件版本对照 | https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/nero/firmware_reference.md |
| NERO API 文档 | https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/nero/nero_api.md |
| 🔴 **agx_arm_ros（ROS2 驱动）** | https://github.com/agilexrobotics/agx_arm_ros/tree/ros2 |
| OrbbecSDK_ROS2 | https://github.com/orbbec/OrbbecSDK_ROS2/tree/v2-main |

### 视频教程（B 站 / YouTube）

| 渠道 | 网址 |
|---|---|
| AgileX Bilibili | https://space.bilibili.com/588141694 |
| AgileX YouTube | https://www.youtube.com/@AgileXRobotics |

---

## 📁 本地离线副本（无网时用）

`refs/web_docs/` 下是上面 yuque 页面的纯文本副本。**图都没下来，排版会乱**，仅做关键字搜索 / 离线对照用：

| 本地文件 | 对应在线 |
|---|---|
| `refs/web_docs/nero_user_manual.md` | yuque NERO 用户手册 |
| `refs/web_docs/nero_upgrade_v1.121_cn.md` | yuque 升级中文 |
| `refs/web_docs/nero_upgrade_v1.121_en.md` | yuque 升级英文 |
| `refs/web_docs/nero_teleop_setup.md` | yuque 遥操作 |
| `refs/web_docs/nero_web_qa.md` | yuque 上位机 Q&A |
| `refs/web_docs/nero_gripper_id7_to_id10.md` | yuque 夹爪改 ID |
| `refs/web_docs/windows_can_analyzer.md` | yuque Windows CAN |
| `refs/web_docs/linux_can_chassis.md` | yuque Linux CAN |
| `refs/web_docs/arm_general_can_protocol_202501.md` | yuque 通用 CAN 协议 |
| `refs/web_docs/nero_can_protocol.md` | yuque NERO CAN（正文短，主要是附件链接）|
| `refs/web_docs/nero_model_files.md` | yuque NERO 模型（同上）|
| `refs/web_docs/orbbec_forum_13476.md` | Orbbec 论坛某帖 |

**`refs/repos/` 下的 GitHub README 反而排版正常**（GitHub 用的就是标准 markdown，本地直接读不丢东西）。

---

## 📝 SDK / 代码参考（按需查）

写代码时关键字搜：

| 文件 | 何时打开 |
|---|---|
| [`refs/repos/pyAgxArm/docs/nero/nero_api.md`](../refs/repos/pyAgxArm/docs/nero/nero_api.md) | 想用 `move_j`/`move_p`/`move_l`/`move_c`/`move_mit`/`calibrate_joint` |
| [`refs/repos/pyAgxArm/docs/can_user.md`](../refs/repos/pyAgxArm/docs/can_user.md) | CAN 通信出问题、单/多 CAN 配置 |
| [`refs/repos/pyAgxArm/pyAgxArm/demos/`](../refs/repos/pyAgxArm/pyAgxArm/demos/) | 最小可运行 Python 示例 |
| [`refs/repos/pyAgxArm/docs/effector/agx_gripper/agx_gripper_api.md`](../refs/repos/pyAgxArm/docs/effector/agx_gripper/agx_gripper_api.md) | 写夹爪控制 |
| [`refs/repos/pyAgxArm/docs/effector/revo2/revo2_api.md`](../refs/repos/pyAgxArm/docs/effector/revo2/revo2_api.md) | 接灵巧手 Revo2 |
| [`refs/repos/OrbbecSDK_ROS2_docs_main/start_camera_node_CN.MD`](../refs/repos/OrbbecSDK_ROS2_docs_main/start_camera_node_CN.MD) | 动态调相机参数（曝光/增益/IR） |
| [`refs/repos/OrbbecSDK_ROS2_docs_main/multi_camera_CN.MD`](../refs/repos/OrbbecSDK_ROS2_docs_main/multi_camera_CN.MD) | 多相机硬件同步 + serial number 区分 |
| [`refs/repos/OrbbecSDK_ROS2_docs_main/point_cloud_CN.MD`](../refs/repos/OrbbecSDK_ROS2_docs_main/point_cloud_CN.MD) | 直接订阅点云话题 |
| [`refs/repos/OrbbecSDK_ROS2_docs_main/align_depth_color_CN.MD`](../refs/repos/OrbbecSDK_ROS2_docs_main/align_depth_color_CN.MD) | 深度对齐到彩色帧（D2C） |
| [`refs/repos/OrbbecSDK_ROS2_docs_main/fastdds_tuning.md`](../refs/repos/OrbbecSDK_ROS2_docs_main/fastdds_tuning.md) | DDS 性能调优 |
| [`refs/repos/pyorbbecsdk/examples/depth_viewer.py`](../refs/repos/pyorbbecsdk/examples/depth_viewer.py) | Python 直连相机 boilerplate |
| [`refs/repos/pyorbbecsdk/README.md`](../refs/repos/pyorbbecsdk/README.md) | pyorbbecsdk 安装 + 例子 |
| [`refs/repos/agx_arm_ros_ros2/docs/CAN_USER.md`](../refs/repos/agx_arm_ros_ros2/docs/CAN_USER.md) | ROS 端 CAN 激活 |
| [`refs/repos/agx_arm_ros_ros2/docs/tcp_offset/TCP_OFFSET.md`](../refs/repos/agx_arm_ros_ros2/docs/tcp_offset/TCP_OFFSET.md) | TCP 偏移配置 |
| [`refs/repos/agx_arm_ros_ros2/docs/Q&A.md`](../refs/repos/agx_arm_ros_ros2/docs/Q&A.md) | 常见问题 |

---

## 🟢 几乎不用看

| 文件 | 原因 |
|---|---|
| `refs/pdfs/OrbbecSDK_C++_API_user_guide-v1.0.pdf` | C++ API，跑 Python/ROS 用不到 |
| `refs/repos/OrbbecSDK/` 整个 | C++ SDK 源码，pyorbbecsdk 已包好 |
| `refs/repos/OrbbecSDK_ROS1/` | 我们用 ROS2 |
| `refs/repos/piper_ros_*` | Piper 是六轴，不是 NERO；只有 `piper_ros_humble_beta1/src/robot_description/nero_description/` URDF 有用 |
| `refs/tools/OrbbecViewer_app/` | 工具不是文档，要用时打开 |

---

## 📖 我们自己写的文档（`docs/`）

| 文件 | 何时读 |
|---|---|
| `docs/00_reading_guide.md` | **就是这个文件**，元文档 |
| `docs/01_firmware_upgrade.md` | 决定要不要升固件后 |
| `docs/02_first_day_checklist.md` | 第一次上手时**逐项 check** |
| `docs/03_data_collection.md` | 准备录数据前 |
| `docs/04_vla_integration.md` | 准备部署 VLA 模型前 |

# NeroStack 新机安装、配置与上机自检指南

本仓库是 NERO 七自由度机械臂的独立公开底层（`realstack` + `nero_runtime` + `ros2` + `nero_data_ui`）。换一台新电脑（Windows 或 Linux）后，按以下步骤即可从零配齐并验收。

---

## 1. 环境准备（Python 3.10–3.12）

建议为真机端创建独立的 Conda 或 venv 环境：

```sh
conda create -n nero python=3.10 -y
conda activate nero
```

克隆并安装 `NeroStack`（如需 RLT 在线强化学习 / DAgger+RLT 合一采集，一并安装 `nero-rlt`）：

```sh
git clone https://github.com/CodeChildCZJ/NeroStack.git
git clone https://github.com/CodeChildCZJ/nero-rlt.git

# 1) 基础核心 + 测试依赖（任何机器离线即可跑通）
python -m pip install --no-build-isolation -e "./NeroStack[test,camera,smoothing]"

# 2) 按需加装：
#    - 图形采集界面 + 数据导出：
python -m pip install --no-build-isolation -e "./NeroStack[ui,data]"
#    - OpenPI 在线推理客户端：
python -m pip install --no-build-isolation -e "./NeroStack[nero-policy]"
#    - 可选 RLT 扩展（安装后 python -m realstack rlt-collect / rlt 自动生效）：
python -m pip install --no-build-isolation -e "./nero-rlt"
```

### 离线安装自检（不连任何硬件）

```sh
python -m realstack --help
python -m realstack rlt --help            # 仅安装了 nero-rlt 时
python -m pytest NeroStack/tests/test_repository_boundary.py -q
```

---

## 2. 真机硬件驱动与厂家 SDK

上真机前，按当前系统安装机械臂与相机驱动：

1. **松灵机械臂 SDK（`pyAgxArm`）与 USB-CAN**：
   - Windows：安装 `python-can` 与 candleLight/agx-cando USB-CAN 驱动；安装松灵 `pyAgxArm`（验证固定提交 `d90e234ba8e408cfa964b38aa9120b3131fc9f85`，见 `docs/vendor-references.md`）。
   - Linux：配置 SocketCAN（`can0`/`can1` 1 Mbps）并安装同一版本 `pyAgxArm`。
2. **Orbbec 深度/彩色相机**：
   - 安装 `opencv-python`（彩色直连必需）及 `pyorbbecsdk`（深度/序列号检测必需）。
   - Windows 建议关闭 USB 选择性暂停（`realstack doctor` 会自动检查）。

---

## 3. 新机首次配置入口（无需改代码）

所有与“具体哪台机器 / 哪个服务器 / 哪个相机编号”相关的配置，均支持**命令行入口 + 环境变量**，不修改仓库源码：

### 3.1 绑定摄像头编号（`cam-map`）

```sh
# 第一步：只读扫描本机所有可用摄像头编号与分辨率（含 Orbbec 序列号）
python -m realstack cam-map --scan

# 第二步：写入本机相机映射文件（默认写入 nero_data/cam_mapping.json）
python -m realstack cam-map --set high=0 wrist=1
```

### 3.2 常用环境变量（跨机器 / 换服务器零改文件）

| 环境变量 | 作用 | 示例 |
| --- | --- | --- |
| `NERO_POLICY_HOST` | 覆盖推理服务端地址（优先级低于 `--set policy.host=...`） | `10.x.x.x` 或 `127.0.0.1` |
| `NERO_POLICY_PORT` | 覆盖推理服务端端口（仅作用于推理 profile，不影响采集） | `9246` |
| `NERO_CAM_MAPPING_FILE` | 指定自定义 `cam_mapping.json` 路径 | `/path/to/cam_mapping.json` |
| `NERO_RUNS_ROOT` | 指定运行记录 `runs/` 根目录 | `/path/to/runs` |
| `NERO_RLT_RUNS_ROOT` | 指定 RLT 运行记录根目录 | `/path/to/runs/rlt` |
| `NERO_CALIBRATION_ROOT` | 指定手眼/内参标定产物目录（供 `hover-check` 等使用） | `/path/to/calib` |
| `NO_PROXY` | 若本机开了 HTTP 代理，务必把推理机 IP 放进 `NO_PROXY` | `127.0.0.1,localhost,<server-ip>` |

也可以直接传任意外部 profile YAML 文件：`python -m realstack run --profile /path/to/my_profile.yaml`。

---

## 4. 真机上机前只读体检（不动臂）

插好主从臂 USB-CAN 与两台相机后，按顺序跑只读检查：

```sh
python -m realstack can-enum               # 1) 确认主臂 / 从臂分别在哪根 CAN 通道
python -m realstack doctor                 # 2) 全项体检：CAN / 夹爪过热状态 / 相机枚举 / USB 暂停
python -m realstack probe --no-cameras     # 3) 只读查看 7 关节角、错误码与使能状态（不动臂）
python -m realstack probe                  # 4) 含两路相机开帧的完整只读体检
python -m realstack fw-limits              # 5) 只读核对从臂固件关节限位与最大速度表
```

> 说明：`cam-service` 为可选常驻预览服务（多进程共享画面或省开相机耗时时按需开启：`python -m realstack cam-service --profile collect_software`；采集示教建议关闭它、直连相机以获得更高新帧率）。未启动 `cam-service` 时，`doctor` 仅打印 `[WARN]` 提示，不影响直连模式通过体检。

`doctor` 无 `[FAIL]` 项后，即可开展日常工作：

- **示教采数**：`python -m nero_data_ui` 或 `python -m realstack collect`
- **纯 VLA 推理**：`python -m realstack run --tag my_run --set policy.host=<ip> policy.port=<port>`
- **DAgger 采集与导出**：`python -m realstack dagger s1 --host <ip> --port <port>` → `python -m realstack dagger-export s1`
- **DAgger + RLT 合一采集**（装了 `nero-rlt`）：`python -m realstack rlt-collect g1 --host <ip> --port <port>`
- **运行分析**：`python -m realstack analyze latest`

---

## 5. 新设备相机与手眼标定入口

仓库自带的参考标定只用于基准设备与格式说明。**换新机械臂或重新架设相机后，必须用以下入口重做标定**：

```sh
python -m realstack calib-preview --help   # 1) 棋盘格实时视野与角点检测预览
python -m realstack calib-auto --help      # 2) 自动采集标定序列（支持 --plan-only 离线预览）
python -m realstack calib-chain --help     # 3) 离线闭链解算手眼外参与相机内参
python -m realstack hover-check --help     # 4) 悬停验证（通过 --calibration-root 或 NERO_CALIBRATION_ROOT 传入）
```

---

## 6. Linux / WSL2 ROS 2 Agent 后端（配合私有 Loom 使用）

如果需要在 Linux 或 WSL2 Ubuntu 22.04 上启用 **ROS 2 Humble + MoveIt 2 + Loom Agent**：

```sh
# 1) 构建 ROS 工作区与固定版本厂家 SDK（源码与路径均可带空格）
bash deploy/nero_ros2/build_workspace.sh
bash deploy/nero_ros2/build_sdk.sh

# 可选覆盖变量：
#   NERO_ROS_RUNTIME  专用运行目录（默认 ~/nero_ros2_runtime）
#   NERO_ROS_SETUP    自定义 ROS setup.bash 路径
#   NERO_ROS_PREFIX   自定义 ROS 安装前缀（默认 /opt/ros/humble）

# 2) 安装私有 Loom 并核对跨仓连接（在 Loom 仓库目录下运行）
python deploy/nero/install_local.py --stack-root ../NeroStack
python deploy/nero/verify_connection.py
```

详细目录结构、分层契约与分批离线测试见 `docs/repository-layout.md`，第三方开源来源见 `docs/vendor-references.md`。

# 安装与运行环境

源码安装采用根目录 `pyproject.toml`。Windows 原生机器人程序、WSL2/Linux ROS 和模型服务分别使用自己的环境。

## 基础安装

需要 Python 3.10 至 3.12。在选定环境中运行：

```sh
python -m pip install --no-build-isolation -e '.[test]'
python -m realstack --help
python -m pytest tests/test_repository_boundary.py -q
```

这些命令检查安装和离线接口，不连接设备。实际运行前准备对应的 SDK、设备映射、标定和 profile。

## Windows 原生执行与采集

纯 VLA 推理、RTC、遥操作和 DAgger 使用 `realstack`。采集界面使用 `nero_data_ui`，可安装 `.[ui,data,lerobot]` 附加依赖；`environment.yml` 保留已有采集环境的完整依赖版本。

厂家机械臂 SDK 和 USB-CAN 驱动按设备平台安装。ROS 构建脚本的 SDK 固定提交为 `d90e234ba8e408cfa964b38aa9120b3131fc9f85`；接口检查需要该版本提供的 `resolve_firmware_profile`。相机依赖按采集方式和设备型号选择。

安装界面依赖后，用户可手动执行 `python -m nero_data_ui`。`start.ps1` 和 `start.bat` 保留为兼容入口，默认使用已有 `new_machine` 环境。

## Linux / WSL2 ROS

ROS 2 Humble、MoveIt 与厂家驱动使用 `deploy/nero_ros2/` 下的脚本。

```sh
bash deploy/nero_ros2/build_workspace.sh
bash deploy/nero_ros2/build_sdk.sh
```

构建脚本固定厂家依赖版本，在 `NERO_ROS_RUNTIME` 指定的目录准备专用环境；默认是用户主目录下的 `nero_ros2_runtime`。SDK 和相机驱动准备好后，再按部署需求启动服务；启动会连接配置指定的设备。

ROS 安装位置也可配置：`NERO_ROS_SETUP` 指定要加载的 `setup.bash`，或用 `NERO_ROS_PREFIX` 指定其所在目录。未设置时使用标准 Humble 安装目录。构建、启动、录制和回放共用 `ros_setup.sh`；显式指定的文件不存在就报错，不回退到其他安装。MoveIt 补丁的头文件检查同样使用解析后的目录。

这些配置允许移动同一套受支持的 Humble 环境；现有 MoveIt 补丁仍要求 2.5.10，并不因此支持其他 ROS/MoveIt 版本。源码、运行目录和 ROS 安装目录均可包含空格。

Python wheel 提供 `realstack` 与 `nero_runtime`，ROS 包仍从 `ros2/` 源码通过 `colcon` 构建。

## 标定和配置

仓库内参考 profiles 和标定用于说明格式与基准设备设置。部署时显式选择自己的配置，参考标定不代表本机已完成标定。

悬停验证工具接受 `--calibration-root` 或 `NERO_CALIBRATION_ROOT`，也可分别指定 `--T-high`、`--K-high`、`--seeds`。工具先检查输入文件，再加载设备运行环境。

## 外部 Agent

外部 Agent 安装本包后调用 `nero_runtime` 或机器人服务；Agent 的规划、提示词、记忆、进化和实际任务配置由 Agent 仓库管理。

目录和分批测试见 `docs/repository-layout.md`，厂商代码来源见 `docs/vendor-references.md`。

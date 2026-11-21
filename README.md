# NeroStack

NERO 机器人底层：硬件、视觉、运动执行、纯 VLA / RTC、人工接管、采集与数据工具。

本仓库可以独立使用。外部 Agent 通过 `nero_runtime` 或机器人服务调用能力；底层不导入私有 Agent 框架。

## 主要入口

- `realstack/`：纯 VLA、RTC、遥操作、录制、回放与诊断。
- `nero_runtime/`：ROS 运动、感知、动作块和场景接口。
- `ros2/`：ROS 2 / MoveIt / ros2_control 接入包。
- `nero_data_ui/`：采集界面。
- `deploy/nero_ros2/`：机器人服务的构建与启动。
- `experiments/agilex_route/`：已有数据转换和训练适配入口。

完整职责、兼容目录和验证方法见 [仓库结构](docs/repository-layout.md)。
安装入口见 [安装说明](INSTALL.md)，与私有 Agent 的职责划分见 [项目说明](项目说明.md)。

## 安装

```sh
python -m pip install --no-build-isolation -e '.[test]'
python -m realstack --help
```

基础安装不包含 ROS、厂家 SDK、相机 SDK、GPU 模型或图形界面。按运行环境选择 `nero-policy`、`smoothing`、`camera`、`ui`、`data` 或 `lerobot` 附加依赖。ROS 环境通过 `deploy/nero_ros2/build_workspace.sh` 构建；厂家 SDK 使用对应固定版本的构建脚本。

Windows 原生 realstack 与 WSL2/Linux ROS 使用各自环境。原采集环境的完整依赖仍可参考 `environment.yml`，无需把训练和 Agent 的所有依赖装入同一个环境。

## 配置

公开 profiles 使用示例服务地址。实际模型地址、设备映射、标定、起始位和任务配置由部署方提供；运行时显式选择 profile 或覆盖参数。

当前纯 VLA 的 RTC 配置与 Agent 的同步短块接口分别保留。整理仓库不自动改变动作单位、动作块长度或控制模式。

## 验证

```sh
python -m pytest tests/test_repository_boundary.py -q
```

边界测试确认公共包不依赖私有 Agent，并且导入时不会连接 ROS、CAN 或相机。更完整的离线回归见 [验证说明](docs/repository-layout.md#离线检查)。真机效果仍由部署环境的实测记录确认。

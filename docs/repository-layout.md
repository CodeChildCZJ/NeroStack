# 机器人底层仓库结构

本仓库提供可独立使用的 NERO 机器人能力。安装、运行和 ROS 节点均不依赖私有 Agent 仓库。

| 目录 | 职责 |
| --- | --- |
| `realstack/` | 设备、控制、观测、纯 VLA、RTC、接管、采集、记录与回放 |
| `nero_runtime/` | ROS 运动客户端、相机与标定桥接、动作块规划、场景与传感结果判定 |
| `ros2/` | ros2_control、MoveIt、厂家驱动和标准图像处理的接入包 |
| `deploy/nero_ros2/` | 通用安装、构建、启动、回放和诊断脚本 |
| `nero_data_ui/` | 采集界面，与 realstack 共享采集基础设施 |
| `data_pipeline/` | 旧界面仍使用的兼容模块，暂时保留原导入路径 |
| `experiments/agilex_route/` | 已有数据转换与训练适配工具，保留原入口 |
| `tests/`、`realstack/tests/` | 仓库边界检查与机器人离线回归 |

## 两种执行方式与单向分层

- 纯 VLA、RTC、DAgger：由 `realstack` 直接复用厂家 SDK 执行；支持可选扩展包 `nero_rlt`（通过 `realstack rlt-collect` / `realstack rlt` 标准导入或 `NERO_RLT_ROOT` 接入，不写死相邻目录）。
- Agent：外部 Agent 调用本仓库的 `nero_runtime` 客户端，由 `ros2`（MoveIt/JTC + 厂家驱动）执行。

仓库内部严格保持单向依赖：`ros2/nero_loom` → `nero_runtime` → `realstack`。固件限位常量与校验器位于 `nero_runtime.vendor_limits`，由 `nero_runtime` 与 `ros2/nero_loom` 共用，避免纯 Python 运行时反向依赖 ROS 包。

两种方式共用必要的类型、视觉和数据工具，但不合并各自的模型约定。Agent 的同步短块与纯 VLA 的 RTC 长块继续使用各自明确的配置。

## 环境和依赖

仓库边界与运行环境分开管理。Windows 原生执行、Linux/WSL2 ROS、GPU 训练服务使用独立环境。基础 Python 安装不自动导入 ROS、相机 SDK 或机械臂 SDK。

ROS 构建仍使用 `colcon`，Python 包使用 `pip`。通用启动脚本从 ROS 专用环境中读取已安装的 `nero_runtime` 和 `realstack`，不寻找某个临时 worktree 名称。

源码位置由脚本自身确定；`NERO_ROS_RUNTIME`、`NERO_ROS_SETUP` 和 `NERO_ROS_PREFIX` 分别覆盖运行目录、ROS 环境脚本和 ROS 安装前缀。手眼与视觉契约测试直接使用当前安装的 `realstack.rpent`，不再查找另一台机器或另一个工作区。

第三方版本以构建脚本中的固定提交为准，包括 pyAgxArm、agx_arm_ros 和相机驱动；厂商来源与许可证随相关资源保留。

源码安装和系统环境见 `INSTALL.md`，上游来源见 `docs/vendor-references.md`，复用代码的许可说明见 `THIRD_PARTY_NOTICES.md`。

## 配置与数据

现有参考 profiles、基准设备的标定和起始位保留以维持兼容，服务地址改为回环示例。参考标定不等于新设备已经完成标定。实际模型服务地址、设备标定、任务配置和多仓库版本组合由部署方保存，并通过参数或配置路径传入；Loom 中同时保留了迁移前的配置副本。

新增模型权重、原始数据、运行视频、密钥和本机配置不进入公开源码。标定工具和配置格式属于本仓库，部署设备的后续标定结果由部署方管理。历史提交中的材料需要在实际发布前单独核查。

## 离线检查

先安装本仓库，再运行测试。测试使用 fake 设备和回放，不启动真机。

```sh
python -m pip install --no-build-isolation -e '.[test]'
python -m pytest tests/test_repository_boundary.py -q
python -m pytest realstack/tests -q --ignore=realstack/tests/test_collect_app.py --ignore=realstack/tests/test_collect_writers.py
python -m pytest realstack/tests/test_collect_app.py realstack/tests/test_collect_writers.py -q
```

数据写入测试单独运行，避免 Windows 上既有原生视频编码组件在长测试进程中的生命周期冲突。依赖未安装的真实数据集或可选组件会明确跳过，跳过不表示已经验证。

可选的上游投影兼容测试通过 `NERO_UPSTREAM_RPENT_ROOT` 接收 RPent 源码根目录；没有设置时明确跳过，不查找本机临时目录。

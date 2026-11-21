# 厂商代码来源

本仓库复用以下上游项目，构建时以本仓库脚本中的固定提交为准。

| 用途 | 来源 | 本仓库入口 |
| --- | --- | --- |
| NERO Python SDK | https://github.com/agilexrobotics/pyAgxArm | `deploy/nero_ros2/build_sdk.sh` |
| ROS 2 驱动、模型和 MoveIt | https://github.com/agilexrobotics/agx_arm_ros/tree/ros2 | `deploy/nero_ros2/build_workspace.sh` |
| Orbbec 相机 ROS 驱动 | https://github.com/orbbec/OrbbecSDK_ROS2 | `deploy/nero_ros2/build_camera.sh` |
| Orbbec Python SDK | https://github.com/orbbec/pyorbbecsdk | 按设备选择相机运行环境 |
| LeRobot 数据集 | https://github.com/huggingface/lerobot | `pyproject.toml` 的 `lerobot` 附加依赖 |

第三方代码和模型文件遵循其原许可证；URDF 来源与许可证保留在 `realstack/calib/nero_urdf/`。厂商固件、接线和型号支持以设备手册为准。

"""realstack 异常层级。

对标: LeRobot errors (DeviceNotConnectedError / DeviceAlreadyConnectedError) 与 ros2_control 的错误态分类。
差异: 按故障域分 Config/Contract/Hardware/Safety/Policy, 便于运行期按类处理 (瞬时故障 vs 启动期失败)。
"""


class RealstackError(Exception):
    pass


class ConfigError(RealstackError):
    pass


class ContractError(RealstackError):
    """数据契约 (shape/dtype/有限性) 被违反。"""


class HardwareError(RealstackError):
    pass


class HardwareReadError(HardwareError):
    pass


class CameraError(HardwareError):
    pass


class SafetyFault(RealstackError):
    pass


class PolicyError(RealstackError):
    pass

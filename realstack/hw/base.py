"""硬件驱动接口 (Protocol) + arm/camera/gripper 注册表。

对标: ros2_control hardware_interface::SystemInterface (读状态/写命令分离, connect/release 生命周期)
     + LeRobot Robot (connect/disconnect/get_observation/send_action) + LeRobot cameras/opencv (async_read)。
差异: release() 不断开 CAN (NERO disconnect 会红灯, 释放 = 丢句柄);
     按运动接口分方法 (move_j/move_js/move_mit/move_cpv) 而非单一 send_action, 因 L2 要选模式;
     相机 read() 返回带 t_capture 的 Stamped[Image], 陈旧判断交调用方。全 SI 单位 (rad, m, N·m)。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from realstack.core.registry import Registry
from realstack.core.types import ArmState, Image, Stamped

arm_registry = Registry("arm")
camera_registry = Registry("camera")
gripper_registry = Registry("gripper")
leader_registry = Registry("leader")


@runtime_checkable
class ArmDriver(Protocol):
    def connect(self) -> None: ...

    def release(self) -> None: ...  # 不 disconnect

    def read(self) -> ArmState: ...  # 失败抛 HardwareReadError

    def move_j(self, q: np.ndarray) -> None: ...

    def move_js(self, q: np.ndarray) -> None: ...

    def move_mit(self, joint: int, p: float, v: float, kp: float, kd: float, t_ff: float) -> None: ...

    def move_cpv(self, joint: int, pos: float) -> None: ...

    def read_motor_torques(self) -> np.ndarray: ...  # (7,) N·m

    def clear_errors(self) -> None: ...

    def set_speed_percent(self, p: int) -> None: ...


@runtime_checkable
class GripperDriver(Protocol):
    def read(self) -> float: ...  # m, 失败抛 HardwareReadError

    def write(self, width_m: float, force_n: float) -> None: ...


@runtime_checkable
class Camera(Protocol):
    name: str

    def open(self) -> None: ...

    def read(self) -> Stamped[Image]: ...  # 从未有帧 -> CameraError; 有旧帧返回最新帧

    def close(self) -> None: ...


@runtime_checkable
class LeaderArm(Protocol):
    def read(self) -> Stamped[ArmState]: ...  # 陈旧/从未有 -> HardwareReadError (实现: hw/nero/can_sniffer.py)

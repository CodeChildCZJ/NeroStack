"""运控后端接口 (Protocol) + 注册表。

对标: ros2_control controller_interface::ControllerInterface (可切换控制器, 默认 forward_command_controller)。
差异: 只有 start/set_target/stop/status 四个方法, 无 update() 周期回调 (伺服环在电机驱动器内, 我们只送目标);
      write 故障计数器用本地鸭子类型 Protocol (control 层不得 import safety)。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from realstack.core.registry import Registry
from realstack.core.types import JointTarget

motion_registry = Registry("motion_backend")


class FaultSink(Protocol):
    """任何有 ok()/fail(detail) 的对象 (safety.FaultCounter 满足)。"""

    def ok(self) -> None: ...

    def fail(self, detail: str = "") -> int: ...


@runtime_checkable
class MotionBackend(Protocol):
    def start(self) -> None: ...

    def set_target(self, t: JointTarget) -> bool | None:
        """返回 False = 后端没收下 (loop 记 rejected: 不 note_sent / 不 on_sent / 不喂 watchdog);
        True / None (旧实现) = 收下了 (accepted)。收下 != 已写到硬件: written 由回执事件表达 (control/receipts.py)。
        实现了 bind_receipts(log) 的后端, loop 会以 set_target(t, ref=<submit seq>) 调用。"""
        ...

    def stop(self) -> None: ...

    def status(self) -> dict: ...

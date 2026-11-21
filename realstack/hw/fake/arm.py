"""假臂 / 假夹爪 / 空臂 (dry-run)。

对标: ros2_control mock_components GenericSystem (指令回环成状态) + 旧 client dry_run 的零 state。
差异: FakeArm 用一阶滞后跟踪 (tau) 并由注入 Clock 驱动, 可确定性测试; 带 commands 记录与 fail_reads 故障注入。
      可选 (默认关, 不改旧行为): cpv_tracks=True 时 move_cpv 也改该关节目标 (回 home / gravity-check 用);
      torque_fn(q)->(7,) 时 read_motor_torques 返回 torque_fn(当前 q) + torques (模拟静态重力力矩)。
"""
from __future__ import annotations

import math

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import HardwareReadError
from realstack.core.types import ArmState
from realstack.hw.base import arm_registry, gripper_registry


FACTORY_MAX_SPD = (3.14, 3.14, 3.14, 3.14, 3.92, 3.92, 3.92)  # rad/s, = calib/fw_limits_factory_backup.json


class _Recorder:
    def __init__(self):
        self.commands: list[tuple] = []
        self.fail_reads: int = 0

    def _maybe_fail(self, what: str):
        if self.fail_reads > 0:
            self.fail_reads -= 1
            raise HardwareReadError(f"fake {what} read failure")


@arm_registry.register("fake")
class FakeArm(_Recorder):
    def __init__(self, q0: np.ndarray | None = None, tau: float = 0.05,
                 clock: Clock | None = None, cfg=None, cpv_tracks: bool = False, torque_fn=None, **_):
        super().__init__()
        self.cpv_tracks = bool(cpv_tracks)
        self.torque_fn = torque_fn
        self.clock = clock or MonotonicClock()
        self.tau = tau
        self._q = np.zeros(7) if q0 is None else np.array(q0, dtype=np.float64)
        self._target = self._q.copy()
        self._t = self.clock.now()
        self.connected = False
        self.torques = np.zeros(7)
        self.torque_reads = 0  # read_motor_torques 调用次数 (测试断言默认关时为 0)
        self.fail_torque_reads = 0  # >0: 接下来这么多次力矩读抛 HardwareReadError
        self.max_spd = FACTORY_MAX_SPD  # joint_speed_limits() 返回值 (None = 读不到)

    def _step(self):
        now = self.clock.now()
        dt = max(0.0, now - self._t)
        self._t = now
        a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
        self._q = self._q + (self._target - self._q) * a

    def connect(self) -> None:
        self.connected = True

    def release(self) -> None:
        self.connected = False

    def read(self) -> ArmState:
        self._maybe_fail("arm")
        self._step()
        return ArmState(q=self._q.copy(), gripper=None, status={"fake": True})

    def move_j(self, q) -> None:
        self._step()
        self._target = np.array(q, dtype=np.float64)
        self.commands.append(("move_j", self._target.copy()))

    def move_js(self, q) -> None:
        self._step()
        self._target = np.array(q, dtype=np.float64)
        self.commands.append(("move_js", self._target.copy()))

    def move_mit(self, joint, p, v, kp, kd, t_ff) -> None:
        self.commands.append(("move_mit", joint, p, v, kp, kd, t_ff))

    def move_cpv(self, joint, pos) -> None:
        if self.cpv_tracks:
            self._step()
            self._target[int(joint) - 1] = float(pos)
        self.commands.append(("move_cpv", joint, pos))

    def read_motor_torques(self) -> np.ndarray:
        self.torque_reads += 1
        if self.fail_torque_reads > 0:
            self.fail_torque_reads -= 1
            raise HardwareReadError("fake torque read failure")
        if self.torque_fn is not None:
            self._step()
            return np.asarray(self.torque_fn(self._q.copy()), dtype=np.float64) + self.torques
        return self.torques.copy()

    def clear_errors(self) -> None:
        self.commands.append(("clear_errors",))

    def set_speed_percent(self, p) -> None:
        self.commands.append(("set_speed_percent", p))

    def joint_speed_limits(self) -> np.ndarray:
        """固件 max_spd (rad/s) = 出厂表 (calib/fw_limits_factory_backup.json)。
        测试可改 self.max_spd, 或置 None 模拟读不到。"""
        self._maybe_fail("speed limits")
        if self.max_spd is None:
            raise HardwareReadError("fake: max_spd 读不到")
        return np.asarray(self.max_spd, dtype=np.float64).copy()


@arm_registry.register("null")
class NullArm(_Recorder):
    """dry-run: 读数全零, 写调用只记录。"""

    def __init__(self, *_, **__):
        super().__init__()

    def connect(self) -> None:
        pass

    def release(self) -> None:
        pass

    def read(self) -> ArmState:
        return ArmState(q=np.zeros(7), gripper=0.0, status={"null": True})

    def move_j(self, q) -> None:
        self.commands.append(("move_j", np.array(q, dtype=np.float64)))

    def move_js(self, q) -> None:
        self.commands.append(("move_js", np.array(q, dtype=np.float64)))

    def move_mit(self, joint, p, v, kp, kd, t_ff) -> None:
        self.commands.append(("move_mit", joint, p, v, kp, kd, t_ff))

    def move_cpv(self, joint, pos) -> None:
        self.commands.append(("move_cpv", joint, pos))

    def read_motor_torques(self) -> np.ndarray:
        return np.zeros(7)

    def clear_errors(self) -> None:
        self.commands.append(("clear_errors",))

    def set_speed_percent(self, p) -> None:
        self.commands.append(("set_speed_percent", p))

    def joint_speed_limits(self) -> np.ndarray:
        return np.asarray(FACTORY_MAX_SPD, dtype=np.float64)


@gripper_registry.register("fake")
class FakeGripper(_Recorder):
    def __init__(self, width0: float = 0.0, tau: float = 0.05,
                 clock: Clock | None = None, cfg=None, **_):
        super().__init__()
        self.clock = clock or MonotonicClock()
        self.tau = tau
        self._w = float(width0)
        self._target = self._w
        self._t = self.clock.now()

    def _step(self):
        now = self.clock.now()
        dt = max(0.0, now - self._t)
        self._t = now
        a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
        self._w += (self._target - self._w) * a

    def read(self) -> float:
        self._maybe_fail("gripper")
        self._step()
        return self._w

    def write(self, width_m: float, force_n: float) -> None:
        self._step()
        self._target = float(width_m)
        self.commands.append(("write", float(width_m), float(force_n)))


@gripper_registry.register("null")
class NullGripper(_Recorder):
    def __init__(self, *_, **__):
        super().__init__()

    def read(self) -> float:
        return 0.0

    def write(self, width_m: float, force_n: float) -> None:
        self.commands.append(("write", float(width_m), float(force_n)))

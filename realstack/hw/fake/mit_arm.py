"""带 MIT 动力学的假臂: move_mit 后按 I*qdd = kp(p-q) + kd(v_des - s_v*qd) + s_ff*t_ff - g(q) - b*qd 积分。

对标: mujoco / gazebo 关节 PD+前馈仿真 (ros2_control mock 只回环指令, 不够测阻抗)。
差异: 每关节独立的二阶系统 (无耦合惯量), 1 ms 半隐式 Euler 子步, 由注入 Clock 驱动 (确定性测试);
      故障注入: ff_sign=-1 (固件前馈方向反) / v_sign=-1 (固件阻尼方向反) / gravity_fn 与模型不符。
      位置类指令 (move_cpv / move_j / move_js) = 切回位置模式, 沿用 FakeArm 一阶滞后跟踪, 速度清零。
      read_motor_torques: MIT 下 = 电机输出力矩, 位置模式下 = gravity_fn(q) (静态保持力矩)。
"""
from __future__ import annotations

import math

import numpy as np

from realstack.hw.fake.arm import FakeArm

SUBSTEP_S = 1e-3
DEFAULT_INERTIA = (0.4, 0.6, 0.15, 0.2, 0.02, 0.02, 0.01)   # kg m^2 (含减速器折算, 仅仿真量级)
DEFAULT_VISCOUS = (0.8, 0.8, 0.4, 0.4, 0.05, 0.05, 0.05)    # N m s/rad


class FakeMitArm(FakeArm):
    def __init__(self, q0=None, gravity_fn=None, clock=None, tau: float = 0.3, inertia=DEFAULT_INERTIA,
                 viscous=DEFAULT_VISCOUS, ff_sign: float = 1.0, v_sign: float = 1.0, kp_gain: float = 1.0,
                 kd_gain: float = 1.0, **kw):
        g = gravity_fn or (lambda q: np.zeros(7))
        super().__init__(q0=q0, tau=tau, clock=clock, cpv_tracks=True, torque_fn=g, **kw)
        self.gravity_fn = g
        self.I = np.asarray(inertia, dtype=np.float64)
        self.b = np.asarray(viscous, dtype=np.float64)
        self.ff_sign = float(ff_sign)
        self.v_sign = float(v_sign)
        self.kp_gain, self.kd_gain = float(kp_gain), float(kd_gain)   # 固件把名义 kp/kd 放大的倍数 (上机 ~25x)
        self.mode = "pos"
        self._v = np.zeros(7)
        self._p = self._q.copy()
        self._vd = np.zeros(7)
        self._kp = np.zeros(7)
        self._kd = np.zeros(7)
        self._tff = np.zeros(7)
        self.push = np.zeros(7)          # 测试注入的外力矩 (人手推)

    def _motor_torque(self, q, v) -> np.ndarray:
        return (self.kp_gain * self._kp * (self._p - q) + self.kd_gain * self._kd * (self._vd - self.v_sign * v)
                + self.ff_sign * self._tff)

    def _step(self):
        now = self.clock.now()
        dt = max(0.0, now - self._t)
        self._t = now
        if self.mode != "mit":
            a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
            self._q = self._q + (self._target - self._q) * a
            self._v[:] = 0.0
            return
        n = max(1, int(math.ceil(dt / SUBSTEP_S))) if dt > 0 else 0
        h = dt / n if n else 0.0
        for _ in range(n):
            tau = self._motor_torque(self._q, self._v) - np.asarray(self.gravity_fn(self._q)) - self.b * self._v + self.push
            self._v = self._v + h * tau / self.I
            self._q = self._q + h * self._v

    def _to_pos(self):
        if self.mode != "pos":
            self.mode = "pos"
            self._target = self._q.copy()
            self._v[:] = 0.0

    def move_mit(self, joint, p, v, kp, kd, t_ff) -> None:
        self._step()
        if self.mode != "mit":
            self.mode = "mit"
            self._p, self._vd = self._q.copy(), np.zeros(7)
            self._kp, self._kd, self._tff = np.zeros(7), np.zeros(7), np.zeros(7)
        j = int(joint) - 1
        self._p[j], self._vd[j], self._kp[j], self._kd[j], self._tff[j] = p, v, kp, kd, t_ff
        self.commands.append(("move_mit", joint, p, v, kp, kd, t_ff))

    def move_cpv(self, joint, pos) -> None:
        self._step()
        self._to_pos()
        super().move_cpv(joint, pos)

    def move_j(self, q) -> None:
        self._step()
        self._to_pos()
        super().move_j(q)

    def move_js(self, q) -> None:
        self._step()
        self._to_pos()
        super().move_js(q)

    def read_motor_torques(self) -> np.ndarray:
        self.torque_reads += 1
        if self.fail_torque_reads > 0:
            self.fail_torque_reads -= 1
            from realstack.core.errors import HardwareReadError
            raise HardwareReadError("fake torque read failure")
        self._step()
        if self.mode == "mit":
            return self._motor_torque(self._q, self._v) + self.torques
        return np.asarray(self.gravity_fn(self._q.copy()), dtype=np.float64) + self.torques

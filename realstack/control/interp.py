"""控制目标之间的线性插值器 (只内插, 永不外推)。

对标: ros2_control JointTrajectoryController 的段插值 (linear) / libfranka 例程里 "上层 30 Hz 目标 -> 1 kHz 内插"。
差异: 只做一段线性 (起点 -> 最新目标, 用时 = 一个控制周期 dt_control), 不做样条; 新目标推入时起点 = 该时刻插值值
      (连续, 不跳变), 也可显式给起点 (流式后端用 "最后实际发出的 q" 防恢复跳变); 越过最新目标的到达时刻就
      保持最新目标且 dq=0 —— 目标停更时绝不沿斜率外推 (外推 = 往没人命令过的方向走)。纯数值, 无线程无时钟。
"""
from __future__ import annotations

import numpy as np

from realstack.core.types import JointTarget


class Interpolator:
    def __init__(self, dt_control: float):
        dt = float(dt_control)
        if not dt > 0:
            raise ValueError(f"dt_control 必须 > 0, 得到 {dt_control}")
        self.dt = dt
        self._q0: np.ndarray | None = None  # 段起点
        self._q1: np.ndarray | None = None  # 段终点 = 最新目标
        self._t0 = 0.0                      # 段开始时刻 = 最新目标推入时刻
        self.latest: JointTarget | None = None

    @property
    def empty(self) -> bool:
        return self._q1 is None

    @property
    def latest_t(self) -> float | None:
        return None if self._q1 is None else self._t0

    def push(self, target: JointTarget, t: float, start=None) -> None:
        """新段: 从 start (缺省 = t 时刻的插值值; 空插值器 = 目标本身) 在 [t, t+dt] 线性走到 target.q。"""
        q1 = np.asarray(target.q, dtype=np.float64).copy()
        if start is not None:
            q0 = np.asarray(start, dtype=np.float64).copy()
            if q0.shape != q1.shape or not np.all(np.isfinite(q0)):
                raise ValueError(f"interp start 非法: {start!r}")
        elif self._q1 is None:
            q0 = q1.copy()
        else:
            q0 = self.sample(t)[0]
        self._q0, self._q1, self._t0 = q0, q1, float(t)
        self.latest = target

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """返回 (q, dq)。t 在段内 -> 线性内插, dq = 段斜率; t >= 到达时刻 -> (最新目标, 0)。"""
        if self._q1 is None:
            raise LookupError("Interpolator 还没有任何目标")
        a = (float(t) - self._t0) / self.dt
        if a >= 1.0:
            return self._q1.copy(), np.zeros_like(self._q1)
        a = max(0.0, a)  # t 早于段起点 (时钟抖动) -> 段起点, 不往回外推
        return self._q0 + (self._q1 - self._q0) * a, (self._q1 - self._q0) / self.dt

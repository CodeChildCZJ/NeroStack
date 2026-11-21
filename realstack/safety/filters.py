"""安全过滤器: 非有限值保持 / 关节限位 / 夹爪限位 / 关节速率限制。

对标: ros2_control joint_limits (位置/速度限位) + libfranka 速率限制器 + 旧 vla/safety.SafetyFilter 步骤 1-3。
差异: (1) 拆成可组合的小过滤器, 每个返回改动记录; (2) NonFiniteHold 在无 prev 时用 measured 构造目标
(旧代码给全零, 属故障路径, spec §9.1 允许), 两者都无则抛 SafetyFault; (3) 夹爪不限速 (旧 gripper bypass);
(4) SI 单位 (rad / m)。注意 JointTarget 构造时拒绝非有限值, 非有限输入只可能来自绕过校验的对象。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from realstack.core.errors import SafetyFault
from realstack.core.types import ArmState, JointTarget


@dataclass(frozen=True)
class SafetyContext:
    prev: JointTarget | None
    measured: ArmState | None
    dt_nominal: float
    dt_measured: float


def _finite(t: JointTarget) -> bool:
    q = np.asarray(t.q)
    return bool(np.all(np.isfinite(q))) and (t.gripper is None or bool(np.isfinite(t.gripper)))


class NonFiniteHold:
    name = "nonfinite_hold"

    def apply(self, target: JointTarget, ctx: SafetyContext) -> tuple[JointTarget, list[str]]:
        if _finite(target):
            return target, []
        if ctx.prev is not None:
            return ctx.prev, ["nonfinite_hold:prev"]
        if ctx.measured is not None:
            return JointTarget(q=ctx.measured.q, gripper=ctx.measured.gripper), ["nonfinite_hold:measured"]
        raise SafetyFault("非有限目标且无 prev / measured 可退回")


class JointLimitClip:
    name = "joint_limit"

    def __init__(self, limits_rad: np.ndarray):
        lim = np.asarray(limits_rad, dtype=np.float64)
        if lim.shape != (7, 2):
            raise ValueError(f"limits_rad 应为 (7,2), 得到 {lim.shape}")
        self.limits = lim

    def apply(self, target: JointTarget, ctx: SafetyContext) -> tuple[JointTarget, list[str]]:
        q = np.clip(target.q, self.limits[:, 0], self.limits[:, 1])
        ch = [f"joint_limit:j{i + 1}" for i in np.flatnonzero(q != target.q)]
        if not ch:
            return target, []
        return JointTarget(q=q, gripper=target.gripper), ch


class GripperClip:
    name = "gripper_limit"

    def __init__(self, lo_m: float = 0.0, hi_m: float = 0.1):
        self.lo, self.hi = float(lo_m), float(hi_m)

    def apply(self, target: JointTarget, ctx: SafetyContext) -> tuple[JointTarget, list[str]]:
        if target.gripper is None:
            return target, []
        g = float(np.clip(target.gripper, self.lo, self.hi))
        if g == target.gripper:
            return target, []
        return JointTarget(q=target.q, gripper=g), ["gripper_limit"]


class RateLimit:
    """只限关节; 夹爪直通 (二指夹爪开/合两态, 限速会让它爬不到目标)。无 prev 不限。"""

    name = "rate_limit"

    def __init__(self, max_speed_rad_s: float, dt_mode: Literal["nominal", "measured"] = "nominal"):
        self.max_speed = float(max_speed_rad_s)
        self.dt_mode = dt_mode

    def apply(self, target: JointTarget, ctx: SafetyContext) -> tuple[JointTarget, list[str]]:
        if ctx.prev is None:
            return target, []
        dt = ctx.dt_nominal if self.dt_mode == "nominal" else ctx.dt_measured
        m = self.max_speed * dt
        d = target.q - ctx.prev.q
        # 容忍浮点 ulp: 恰 8 deg 不算超限 (不截); 超限则截到精确 m
        dc = np.where(np.abs(d) <= m * (1 + 1e-9), d, np.clip(d, -m, m))
        ch = [f"rate_limit:j{i + 1}" for i in np.flatnonzero(dc != d)]
        if not ch:
            return target, []
        return JointTarget(q=ctx.prev.q + dc, gripper=target.gripper), ch

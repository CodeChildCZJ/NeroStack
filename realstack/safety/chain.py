"""SafetyChain: 按序应用过滤器, 维护 prev 基线。

对标: ros2_control joint_limits 链式限位 + 旧 vla/safety.SafetyFilter.filter 的 1→2→3 顺序。
差异: 过滤器可组合/可单测; 返回改动记录供事件日志; 非有限保持命中 prev 时短路 (等价旧代码直接 return prev); measured 兜底目标继续经过限位/限速;
无 ruckig / EMA / latch (latch 对齐在 Plan 2 shaper)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from realstack.config.calib import load_joint_limits
from realstack.config.schema import Profile
from realstack.core.types import ArmState, JointTarget

from .filters import GripperClip, JointLimitClip, NonFiniteHold, RateLimit, SafetyContext


@dataclass(frozen=True)
class SafetyResult:
    target: JointTarget
    changes: list[str] = field(default_factory=list)


class SafetyChain:
    def __init__(self, filters: list, dt_nominal: float = 1 / 30.0):
        self.filters = list(filters)
        self.dt_nominal = float(dt_nominal)
        self.prev: JointTarget | None = None

    def reset(self, baseline: JointTarget | None) -> None:
        self.prev = baseline

    def apply(self, target: JointTarget, measured: ArmState | None = None,
              dt_measured: float | None = None) -> SafetyResult:
        ctx = SafetyContext(prev=self.prev, measured=measured, dt_nominal=self.dt_nominal,
                            dt_measured=self.dt_nominal if dt_measured is None else float(dt_measured))
        changes: list[str] = []
        for f in self.filters:
            target, ch = f.apply(target, ctx)
            changes += ch
            if "nonfinite_hold:prev" in ch:  # 仅 prev 保持短路 (旧行为); measured 兜底继续过后续限位/限速
                break
        self.prev = target
        return SafetyResult(target=target, changes=changes)

    @classmethod
    def default(cls, p: Profile) -> "SafetyChain":
        s = p.safety
        lim = load_joint_limits(s.joint_limits_file)
        return cls([NonFiniteHold(), JointLimitClip(lim), GripperClip(*s.gripper_limits_m),
                    RateLimit(s.max_joint_speed_rad_s, s.rate_dt)], dt_nominal=1.0 / p.control.hz)

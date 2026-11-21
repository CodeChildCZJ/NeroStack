"""力矩监测: 每个关节 |tau| 超过上机标定阈值 -> 上报事件 (默认只记录), 可选进 HOLD。

对标: franka_ros 的 collision_behavior 阈值 (按关节力矩阈值判接触/碰撞) + ros2_control effort state_interface 只读监测。
差异: 只做阈值比较, 不做动力学模型/外力估计 (NERO 无官方重力补偿模型, 读数含重力与摩擦); 默认关, mode="log" 只
      记事件, mode="hold" 另调 state.hold("torque jN"); 阈值从不猜默认值, 启用而缺阈值 -> ConfigError
      (需上机标定, 见 realstack/docs/TUNING_ON_ROBOT.md)。关节编号 1-based (j1..j7, 与 SDK joint_index 一致)。
      事件按关节边沿触发 (避免持续超限刷屏): 关节新进入超限 -> torque_exceed; 回落 -> torque_clear (带超限期间峰值);
      hold 模式进 HOLD 后不再发事件, resume 时 reset() 清空状态 (仍超限则重新触发 HOLD)。
      NaN 视为超限 (fail-safe, 绝不当 "正常"); 事件里 NaN 值写成 None (JSON 安全)。
      单位 N·m (SI), pyAgxArm get_motor_states().msg.torque 本身即 N·m, 无换算。
      力矩读失败计入独立的 "torque" FaultCounter (build_torque_faults): hold 模式连续 N 次 -> HOLD; log 模式只记事件不升级。
"""
from __future__ import annotations

import math
import sys
from typing import Literal

import numpy as np

from realstack.core.errors import ConfigError
from realstack.core.events import EventSink, LoopEvent
from realstack.core.types import Stamped
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyMode, SafetyState

TUNING_DOC = "realstack/docs/TUNING_ON_ROBOT.md"


def _js(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


class TorqueMonitor:
    def __init__(self, thresholds_nm: np.ndarray, mode: Literal["log", "hold"], state: SafetyState,
                 sink: EventSink):
        th = np.asarray(thresholds_nm, dtype=np.float64)
        if th.shape != (7,) or not np.all(np.isfinite(th)) or np.any(th <= 0):
            raise ConfigError(f"力矩阈值必须是 7 个正有限值 (N·m), 得到 {thresholds_nm!r}; 上机标定见 {TUNING_DOC}")
        if mode not in ("log", "hold"):
            raise ConfigError(f"力矩监测 mode 必须是 log/hold, 得到 {mode!r}")
        self.thresholds_nm = th
        self.mode = mode
        self.state = state
        self.sink = sink
        self._over: set[int] = set()       # 当前处于超限的关节 (1-based)
        self._peak: dict[int, float] = {}  # 超限期间 |tau| 最大的那个带符号值 (NaN 优先保留)

    def reset(self) -> None:
        """清空边沿状态 (resume 时由控制循环经 parts.faults 调用)。"""
        self._over.clear()
        self._peak.clear()

    def _emit(self, kind: str, data: dict) -> None:
        st = self.state
        self.sink.emit(LoopEvent(tick=st.tick, t=st.now(), kind=kind, data=data))

    def check(self, torques: Stamped[np.ndarray]) -> list[int]:
        """返回当前超限关节号 (1-based, NaN 算超限)。边沿触发事件, 见模块 docstring。"""
        tau = np.asarray(torques.value, dtype=np.float64)
        bad = np.isnan(tau) | (np.abs(tau) > self.thresholds_nm)
        over = [int(i) + 1 for i in np.flatnonzero(bad)]
        if self.mode == "hold" and self.state.mode is not SafetyMode.RUNNING:
            return over  # 已 HOLD/FAULT: 不再发事件, 不更新边沿状态 (resume 后 reset 再判)
        now = set(over)
        new = sorted(now - self._over)
        cleared = sorted(self._over - now)
        for j in over:
            v = float(tau[j - 1])
            p = self._peak.get(j)
            if p is None or (not math.isnan(p) and (math.isnan(v) or abs(v) > abs(p))):
                self._peak[j] = v
        if cleared:
            self._emit("torque_clear", {"joints": cleared,
                                        "peaks": [_js(self._peak.pop(j)) for j in cleared]})
        self._over = now
        if new:
            self._emit("torque_exceed", {
                "joints": new, "values": [_js(float(tau[j - 1])) for j in new],
                "thresholds": [float(self.thresholds_nm[j - 1]) for j in new],
                "over": sorted(now), "mode": self.mode})
            if self.mode == "hold":
                self.state.hold("torque " + ",".join(f"j{j}" for j in new))
        return over


def build_torque_monitor(cfg, state: SafetyState, sink: EventSink) -> TorqueMonitor | None:
    """cfg = TorqueCfg; 未启用 -> None (循环不监测, hub 不读)。"""
    if not cfg.enabled:
        return None
    if cfg.thresholds_nm is None:  # schema 已校验; 直接构造 cfg 时兜底
        raise ConfigError(f"safety.torque.enabled=true 但未给 thresholds_nm (需上机标定, 见 {TUNING_DOC})")
    return TorqueMonitor(np.asarray(cfg.thresholds_nm, dtype=np.float64), cfg.mode, state, sink)


def build_torque_faults(cfg, hold_after: int, state: SafetyState) -> FaultCounter | None:
    """力矩读失败的独立计数器 (不与 arm 共用)。hold 模式连续 hold_after 次 -> HOLD; log 模式只 emit fault 不升级。"""
    if not cfg.enabled:
        return None
    return FaultCounter("torque", hold_after if cfg.mode == "hold" else sys.maxsize, state)

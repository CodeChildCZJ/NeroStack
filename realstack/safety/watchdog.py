"""控制循环看门狗: 超时未 feed -> HOLD。

对标: libfranka control-loop 的通信超时看门狗 (超时即停) / ros2_control 的 cycle 超时检测。
差异: 不开线程, 由控制循环每拍 check(); 超时只 hold (可人工 resume), 不直接 FAULT。
"""
from __future__ import annotations

from realstack.safety.state import SafetyState


class Watchdog:
    def __init__(self, timeout_s: float, clock, state: SafetyState):
        self.timeout_s = timeout_s
        self.clock = clock
        self.state = state
        self._last = clock.now()

    def feed(self) -> None:
        self._last = self.clock.now()

    def reset(self) -> None:
        """= feed(); resume 时由控制循环调用, 避免 HOLD 期间累积的静默时间立刻再次超时。"""
        self.feed()

    def check(self) -> bool:
        """返回 True 表示超时 (并已 hold)。"""
        if self.clock.now() - self._last > self.timeout_s:
            self.state.hold("watchdog")
            return True
        return False

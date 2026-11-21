"""连续瞬时故障计数: 沿用上一值 + 计数 + 事件, 连续 N 次 -> HOLD。

对标: ros2_control 硬件接口 read()/write() 返回 ERROR 的连续失败处理 (控制器管理器据此转错误态)。
差异: 阈值可配 (默认由 profile 给 3); 达阈值触发 state.hold。fault 事件: 前 EMIT_ALL 次每次都 emit, 之后只在
      计数为 2 的幂时 emit (2026-11-10 上机: 拔 hub 后 CAN 写失败 50 s 刷了 1 万条事件)。
      stop_after (默认 None = 旧行为): 连续这么多次 -> state.fault + on_stop() (如 loop.request_stop; 用于"总线丢失"
      这类不会自愈的故障, 对标 ros2_control 硬件接口返回 ERROR 后控制器管理器停控制器)。
"""
from __future__ import annotations

from realstack.core.events import LoopEvent
from realstack.safety.state import SafetyState


EMIT_ALL = 10


class FaultCounter:
    def __init__(self, name: str, hold_after: int, state: SafetyState, stop_after: int | None = None,
                 on_stop=None):
        self.name = name
        self.hold_after = hold_after
        self.state = state
        self.stop_after = stop_after
        self.on_stop = on_stop
        self.count = 0

    def ok(self) -> None:
        self.count = 0

    def reset(self) -> None:
        """计数清零, 不 emit (HOLD 后 resume 时由控制循环调用)。"""
        self.count = 0

    def fail(self, detail: str = "") -> int:
        self.count += 1
        st = self.state
        c = self.count
        if c <= max(EMIT_ALL, self.hold_after) or (c & (c - 1)) == 0 or c == self.stop_after:
            st.sink.emit(LoopEvent(tick=st.tick, t=st.now(), kind="fault",
                                   data={"name": self.name, "count": c, "detail": detail}))
        if c >= self.hold_after:
            st.hold(f"{self.name} x{c}")
        if self.stop_after is not None and c == self.stop_after:
            st.fault(f"{self.name} 连续失败 x{c}, 停止控制循环 (总线丢失?)")
            if self.on_stop is not None:
                self.on_stop()
        return c

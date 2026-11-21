"""安全状态机 RUNNING / HOLD / FAULT。

对标: ros2_control lifecycle 错误态 (active -> error -> 需人工 clean-up 才能重新 configure)。
差异: 自研三态; HOLD 可由人/上层 resume() 回 RUNNING, FAULT 只能 clear() -> HOLD 再 resume(), 不能直回 RUNNING;
      每次迁移都 emit LoopEvent(kind="safety_mode"), 便于事后复盘; 迁移在一把锁内 (检查+设置原子, 可跨线程调用)。
"""
from __future__ import annotations

import threading
from enum import Enum

from realstack.core.errors import SafetyFault
from realstack.core.events import EventSink, LoopEvent


class SafetyMode(Enum):
    RUNNING = "RUNNING"
    HOLD = "HOLD"
    FAULT = "FAULT"


class SafetyState:
    def __init__(self, sink: EventSink, clock=None):
        self.sink = sink
        self.clock = clock
        self.mode = SafetyMode.RUNNING
        self.reason = ""  # 最近一次迁移的原因 (11-19: 主臂镜像只 resume 自己 / 接管对齐被拒造成的 HOLD)
        self.tick = -1  # 控制循环可每拍更新, 仅用于事件标注
        # 模式迁移的 "检查 + 设置" 必须原子: 流式运动后端的线程也会调 hold() (经 FaultCounter),
        # 无锁时可能与主线程的 fault() 交错, 把 FAULT 降级成 HOLD。RLock: sink.emit 万一回调本对象也不死锁。
        self._lock = threading.RLock()

    def now(self) -> float:
        return self.clock.now() if self.clock is not None else 0.0

    def _go(self, to: SafetyMode, reason: str) -> None:
        """调用方须已持 self._lock。"""
        frm = self.mode
        self.mode = to
        self.reason = reason
        self.sink.emit(LoopEvent(tick=self.tick, t=self.now(), kind="safety_mode",
                                 data={"from": frm.value, "to": to.value, "reason": reason}))

    def hold(self, reason: str) -> None:
        """RUNNING -> HOLD; 已在 HOLD/FAULT 时忽略 (不降级 FAULT)。"""
        with self._lock:
            if self.mode is SafetyMode.RUNNING:
                self._go(SafetyMode.HOLD, reason)

    def fault(self, reason: str) -> None:
        """任意 -> FAULT (已是 FAULT 则忽略)。"""
        with self._lock:
            if self.mode is not SafetyMode.FAULT:
                self._go(SafetyMode.FAULT, reason)

    def resume(self) -> None:
        """HOLD -> RUNNING (人/上层调用)。FAULT 抛 SafetyFault; RUNNING 无操作。

        注意: 控制循环在 resume 后必须调用各 FaultCounter.reset() 与 Watchdog.reset(),
        否则残留的连续失败计数 / 静默时间会让下一次瞬时故障或 check() 立刻再次 HOLD。
        """
        with self._lock:
            if self.mode is SafetyMode.FAULT:
                raise SafetyFault("FAULT 不能直接 resume, 需先人工 clear()")
            if self.mode is SafetyMode.HOLD:
                self._go(SafetyMode.RUNNING, "resume")

    def clear(self) -> None:
        """FAULT -> HOLD (只能人工)。非 FAULT 无操作。"""
        with self._lock:
            if self.mode is SafetyMode.FAULT:
                self._go(SafetyMode.HOLD, "clear")

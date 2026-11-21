"""IsolatedSource: 给外部 (RPent 等) 目标源套一层异常隔离 (D30/D34 集成点 P1, 2026-11-12)。

对标: ros2_control controller 的 update() 返回 ERROR -> controller_manager 停掉该控制器, 而不是让整个进程崩。
差异: 只包 next_target。SafetyFault 原样抛 (Arbiter 会转 FAULT); 其他 Exception -> 发 source_error 事件 + 返回 None
      (Arbiter 计 fault, 连续 N 次进 HOLD; 见 policy/arbiter.py select)。BaseException (KeyboardInterrupt /
      SystemExit) 不拦, 照常停。
      **不限时**: 控制线程里没法中断一个阻塞调用, 记录耗时也不等于能中断 —— 所以 next_target 必须自己非阻塞
      (只读本地缓存 / 队列, 推理和 RPC 放自己的 worker 线程, 同 policy/executors/prefetch.py)。这里只记最慢一次耗时,
      超过 warn_ms 发 source_slow 事件, 供排查, 不做任何控制动作。
      其余属性 (close / tick_extra / ...) 原样透传给被包的源; 现有源不包, 不改旧行为。
"""
from __future__ import annotations

import time

from realstack.core.errors import SafetyFault
from realstack.core.events import LoopEvent


class IsolatedSource:
    def __init__(self, inner, sink=None, clock=None, name: str = "policy", warn_ms: float = 5.0):
        self._inner = inner
        self._sink = sink
        self._clock = clock
        self._name = name
        self._warn_ms = float(warn_ms)
        self.errors = 0
        self.last_error: str | None = None
        self.max_ms = 0.0

    def _emit(self, tick: int, kind: str, data: dict) -> None:
        if self._sink is None:
            return
        try:
            t = self._clock.now() if self._clock is not None else time.monotonic()
            self._sink.emit(LoopEvent(tick=tick, t=t, kind=kind, data={"source": self._name, **data}))
        except Exception:
            pass

    def next_target(self, tick, snap):
        t0 = time.perf_counter()
        try:
            return self._inner.next_target(tick, snap)
        except SafetyFault:
            raise
        except Exception as e:  # noqa: BLE001 — 外部源的任何异常都不许结束控制环
            self.errors += 1
            self.last_error = repr(e)
            self._emit(tick, "source_error", {"error": repr(e), "errors": self.errors})
            return None
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            if ms > self.max_ms:
                self.max_ms = ms
            if ms > self._warn_ms:
                self._emit(tick, "source_slow", {"ms": round(ms, 3), "warn_ms": self._warn_ms})

    def __getattr__(self, name):  # 只在本对象找不到时调用 -> 透传
        return getattr(self._inner, name)

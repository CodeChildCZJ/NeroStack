"""推理请求分发器: 同步 (Plan 1 行为) / 单 worker 后台线程 (预取 / 混合 / RTC 执行器用)。

对标: vla/async_prefetch_broker.py (ThreadPoolExecutor(max_workers=1) + Future, 冻结于 tests/legacy_ref/) +
      LeRobot async_inference 的 policy server 调用线程 (单在途请求, 结果回主循环消费)。
差异: 结果只在循环线程的 poll() 交付 —— worker 线程只调 client.infer 并把 (rid, 结果|异常) 放进一个槽, 绝不碰
      SafetyState / FaultCounter / 事件 sink; 在途超时 (按注入 clock, 在 poll 时判定; 每个请求可单独给超时, 如首推
      30 s JIT) 抛 InferTimeout, 迟到结果按 request id 丢弃 (旧 broker 没有超时, 在边界 fut.result() 无限阻塞);
      worker 卡在已超时请求期间 busy 仍为真, 不并发第二个请求 (openpi websocket 客户端不支持并发); 卡满 2×超时
      仍未返回 -> poll 抛一次 WorkerStuck, 分发器**永久失效** (dead): 此后 submit 一律拒绝、卡住请求的迟到回复
      即使最终返回也丢弃, 来源无目标 -> 现有故障计数 -> HOLD, 需重启 run (再犯则重启 server)。不换 worker 线程
      重试: openpi WebsocketClientPolicy.infer 在同一 socket 上 send 后 recv, 第二个线程的 recv 会抛
      ConcurrencyError 但它的 send 已发出 -> server 排队的回复错位, 之后每个请求都读到上一个请求的回复 (基于
      越来越旧 obs 的块) —— 安全问题, 所以只能整条连接作废。close() 有界 join (卡死的 worker 为 daemon, 不阻塞退出)。
"""
from __future__ import annotations

import queue
import threading
from typing import Protocol

import numpy as np

from realstack.core.clock import Clock
from realstack.core.errors import PolicyError
from realstack.core.types import InferRequest


class InferTimeout(PolicyError):
    """在途请求超过其超时仍未返回 (PolicySource 记 policy_error{stage:"timeout"})。"""


class WorkerStuck(PolicyError):
    """已超时的请求卡满 2×超时仍未返回; 分发器已永久失效, 须重启 run
    (PolicySource 记 policy_error{stage:"worker_stuck", action:"dispatcher_dead_restart_run"})。"""


class RequestDispatcher(Protocol):
    synchronous: bool  # True: submit 返回时结果已就绪 (同拍 poll 必得结果)

    def submit(self, req: InferRequest, timeout_s: float | None = None) -> None: ...

    def poll(self) -> tuple[InferRequest, np.ndarray] | None: ...

    @property
    def busy(self) -> bool: ...  # 不能再提交 (有在途请求, 或 worker 卡在已超时请求上)

    @property
    def in_flight(self) -> bool: ...  # 有未超时的在途请求 (结果仍可能按时到达)

    def wait(self, timeout_s: float) -> bool: ...

    def close(self) -> None: ...


class SyncDispatcher:
    """submit 内同步调用 client.infer; 下一次 poll() 立刻返回结果或抛 PolicyError (= Plan 1)。"""

    synchronous = True

    def __init__(self, client, clock: Clock | None = None):
        self.client = client
        self.clock = clock
        self._done: tuple[InferRequest, np.ndarray | None, BaseException | None] | None = None

    @property
    def busy(self) -> bool:
        return False

    @property
    def in_flight(self) -> bool:
        return False

    def submit(self, req: InferRequest, timeout_s: float | None = None) -> None:  # timeout_s: 同步无超时, 忽略
        try:
            self._done = (req, self.client.infer(req), None)
        except Exception as e:
            self._done = (req, None, e)

    def poll(self) -> tuple[InferRequest, np.ndarray] | None:
        d, self._done = self._done, None
        if d is None:
            return None
        req, out, err = d
        if err is not None:
            raise PolicyError(f"infer failed: {err!r}") from err
        return req, out

    def wait(self, timeout_s: float) -> bool:
        return True

    def close(self) -> None:
        pass


_STOP = object()


class ThreadDispatcher:
    """单 worker 线程, 同一时刻至多 1 个在途请求。"""

    synchronous = False

    def __init__(self, client, clock: Clock, timeout_s: float = 2.0, join_timeout_s: float = 1.0):
        if timeout_s <= 0:
            raise PolicyError(f"timeout_s must be > 0, got {timeout_s}")
        self.client = client
        self.clock = clock
        self.timeout_s = float(timeout_s)
        self.join_timeout_s = float(join_timeout_s)
        self.dropped = 0         # 超时后迟到被丢弃的结果数
        self.dead = False        # worker 卡死后永久失效 (见模块 docstring)
        self._lock = threading.Lock()
        self._finished = threading.Event()  # 当前代 worker 已放入结果 (尚未被 poll 取走)
        self._slot: tuple | None = None     # (rid, out, err), 由 worker 写, 由 poll 取
        self._rid = 0
        # (rid, req, t_submit, timeout) 仍有效的在途请求
        self._inflight: tuple[int, InferRequest, float, float] | None = None
        self._abandoned: tuple[int, float, float] | None = None  # 已超时、worker 仍在跑: (rid, t_submit, timeout)
        self._closed = False
        self._start_worker()

    def _start_worker(self) -> None:
        self._jobs: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="realstack-infer", daemon=True)
        self._thread.start()

    # --- worker 线程: 只调 infer, 不碰任何循环侧对象 ---
    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is _STOP:
                return
            rid, req = job
            try:
                res = (rid, self.client.infer(req), None)
            except Exception as e:
                res = (rid, None, e)
            with self._lock:  # 槽与事件同锁更新, poll 的取走+清事件不会与之交错
                self._slot = res
                self._finished.set()

    # --- 循环线程 ---
    @property
    def busy(self) -> bool:
        return self.dead or self._inflight is not None or self._abandoned is not None

    @property
    def in_flight(self) -> bool:
        return self._inflight is not None

    def submit(self, req: InferRequest, timeout_s: float | None = None) -> None:
        if self._closed:
            raise PolicyError("dispatcher closed")
        if self.dead:
            raise PolicyError("dispatcher dead (worker stuck): restart the run")
        if self.busy:
            raise PolicyError("dispatcher busy: 已有在途请求")
        self._rid += 1
        to = self.timeout_s if timeout_s is None else float(timeout_s)
        self._inflight = (self._rid, req, self.clock.now(), to)
        self._jobs.put((self._rid, req))

    def poll(self) -> tuple[InferRequest, np.ndarray] | None:
        with self._lock:
            res, self._slot = self._slot, None
            if res is not None:
                self._finished.clear()
        if self.dead:  # 卡住请求的迟到回复 (或任何回复) 一律丢弃, 永不执行
            if res is not None:
                self.dropped += 1
            return None
        now = self.clock.now()
        if res is not None:
            rid, out, err = res
            if self._abandoned is not None and self._abandoned[0] == rid:  # 超时后迟到: 丢弃
                self._abandoned = None
                self.dropped += 1
                return None
            if self._inflight is not None and self._inflight[0] == rid:
                req = self._inflight[1]
                self._inflight = None
                if err is not None:
                    raise PolicyError(f"infer failed: {err!r}") from err
                return req, out
            return None  # 不应发生 (单 worker 串行): 防御性丢弃
        ab = self._abandoned
        if ab is not None and now - ab[1] >= 2.0 * ab[2]:
            self._abandoned = None
            self.dead = True
            raise WorkerStuck(f"worker stuck {now - ab[1]:.3f}s on timed-out request (timeout {ab[2]:.3f}s); "
                              f"dispatcher dead, restart the run")
        inf = self._inflight
        if inf is not None and now - inf[2] >= inf[3]:
            self._inflight = None
            self._abandoned = (inf[0], inf[2], inf[3])
            raise InferTimeout(f"infer timeout after {inf[3]:.3f}s (request tick {inf[1].tick})")
        return None

    def wait(self, timeout_s: float) -> bool:
        """真实时间阻塞至在途请求的 worker 交付 (或超时); 无在途 -> 立即 True。仅测试 / 离线工具用, 控制循环不调用。"""
        if not self.busy:
            return True
        return self._finished.wait(timeout_s)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._jobs.put(_STOP)
        self._thread.join(self.join_timeout_s)

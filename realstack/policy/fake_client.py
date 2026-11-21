"""测试用假策略客户端。

对标: openpi_client BasePolicy 的测试替身 (无专门成熟实现)。
差异: 记录请求; chunks 可为列表(用尽后重复最后一块)或回调; latency_s 通过注入 clock.sleep_until 模拟;
      wire_units = 发出的 chunk 的线上单位 (D27 严格: 契约声明了单位时, 探针要求 server metadata 声明且一致;
      replay / scripted_motion 这类自己生成 deg_mm 轨迹的工具必须如实填 "deg_mm")。
"""
from typing import Callable

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.types import InferRequest


class FakePolicyClient:
    def __init__(self, chunks: "list[np.ndarray] | Callable[[InferRequest], np.ndarray]",
                 latency_s: float = 0.0, clock: Clock | None = None, wire_units: str | None = None):
        self._chunks = chunks
        self._latency = latency_s
        self._clock = clock or MonotonicClock()
        self.requests: list[InferRequest] = []
        self._wire_units = wire_units

    def infer(self, req: InferRequest) -> np.ndarray:
        n = len(self.requests)
        self.requests.append(req)
        if self._latency > 0:
            self._clock.sleep_until(self._clock.now() + self._latency)
        if callable(self._chunks):
            out = self._chunks(req)
        else:
            out = self._chunks[min(n, len(self._chunks) - 1)]
        return np.asarray(out, dtype=np.float32)

    def metadata(self) -> dict:
        return {} if self._wire_units is None else {"wire_units": self._wire_units}

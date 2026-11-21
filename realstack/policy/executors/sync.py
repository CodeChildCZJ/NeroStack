"""同步执行器: 一块用满 horizon 步再请求下一块。

对标: openpi_client ActionChunkBroker (已写逐步对齐测试 test_parity_executor)。
差异: 动作绑全局 tick; 短于 horizon 的 chunk 直接 PolicyError (broker 会越界 IndexError)。
"""
from realstack.core.errors import PolicyError
from realstack.core.types import ActionChunk, ExecutedStep

from .base import executor_registry


@executor_registry.register("sync")
class SyncExecutor:
    def __init__(self, horizon: int):
        self.horizon = horizon
        self._chunk: ActionChunk | None = None

    def reset(self) -> None:
        self._chunk = None

    def wants_request(self, tick: int) -> bool:
        return self._chunk is None or tick >= self._chunk.start_tick + self.horizon

    def submit(self, chunk: ActionChunk) -> None:
        if chunk.actions.shape[0] < self.horizon:
            raise PolicyError(f"chunk length {chunk.actions.shape[0]} < horizon {self.horizon}")
        self._chunk = chunk

    def step_for(self, tick: int) -> ExecutedStep | None:
        c = self._chunk
        if c is None:
            return None
        i = tick - c.start_tick
        if i < 0 or i >= self.horizon:
            return None
        return ExecutedStep(c.chunk_id, i, tick, c.actions[i])

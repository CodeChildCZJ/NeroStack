"""动作块执行器协议。

对标: openpi_client ActionChunkBroker (sync); LeRobot async_inference 动作队列 (后续 async)。
差异: 动作绑全局 tick (为 RTC delay 计算), 请求/提交/取步三段式而非单个 infer。
"""
from typing import Protocol

from realstack.core.registry import Registry
from realstack.core.types import ActionChunk, ExecutedStep

executor_registry = Registry("executor")


class ChunkExecutor(Protocol):
    def reset(self) -> None: ...

    def wants_request(self, tick: int) -> bool: ...

    def submit(self, chunk: ActionChunk) -> None: ...

    def step_for(self, tick: int) -> ExecutedStep | None: ...

    # 可选 (Plan 2a T3): 本拍是否应提前请求下一块 (dispatcher 空闲才真正提交); 未实现 = 恒 False (如 SyncExecutor)。
    # def wants_prefetch(self, tick: int) -> bool: ...

"""预取执行器: 整块用满 horizon 步, 块尾前 lead 步提前请求下一块, 到边界整段硬切。

对标: vla/async_prefetch_broker.py AsyncPrefetchBroker (冻结于 tests/legacy_ref/, test_dispatch_prefetch 逐拍对齐:
      同一串 chunk 下动作序列与请求 tick 完全一致)。
差异: 动作绑全局 tick, 请求由 PolicySource 经 RequestDispatcher 发出 (执行器只回答 wants_request / wants_prefetch);
      预取触发点 = 旧 broker 的 `_cur >= H - lead` (_cur 为本拍执行后已执行步数, 即本拍执行 index == H-lead-1 时提交,
      用本拍 obs); 预取结果排队, 只在当前块用完那一拍 (index == horizon) 切换, 新块重定 start_tick 从 index 0 开始;
      预取未到而当前块已用完: 旧 broker 同步阻塞等 Future, 本执行器 step_for 返回 None —— 请求仍在超时内时
      PolicySource 报 STARVED (饥饿拍: HOLD 冻结目标, 不计故障, ruling P2-R3), 已超时才是故障; 新块到达那一拍
      立即接上。时间轴: 冷启动饥饿 max(1, ceil(首推延迟/dt)) 拍 (旧 broker 同步阻塞, 墙钟停住, 不占拍), 之后每次
      迟到 N 拍的预取再把整条序列后移 N 拍 (旧版同样是停住墙钟) —— 动作序列逐块一致, 只是拍号平移。迟到 N 拍的块,
      其第 0 步基于 lead+N 拍前的 obs (旧 broker 阻塞时也是 lead 拍前的 obs, 只是墙钟停住); 切换那一拍从冻结目标跳到新块第 0 步的幅度由安全链 RateLimit 逐拍限幅。预取失败: 旧 broker 在
      边界同步重推, 本执行器退避 1 拍后再次 wants_prefetch。短于 horizon 的块 -> PolicyError (同 SyncExecutor)。
"""
from __future__ import annotations

import dataclasses

from realstack.core.errors import PolicyError
from realstack.core.types import ActionChunk, ExecutedStep

from .base import executor_registry


@executor_registry.register("prefetch")
class PrefetchExecutor:
    def __init__(self, horizon: int, lead: int = 6):
        self.horizon = int(horizon)
        if self.horizon < 2:
            raise PolicyError(f"prefetch executor needs horizon >= 2, got {horizon}")
        # = 旧 broker: clamp 到 [1, H-1]
        self.lead = max(1, min(int(lead), self.horizon - 1))
        self._cur: ActionChunk | None = None
        self._next: ActionChunk | None = None

    def reset(self) -> None:
        self._cur = None
        self._next = None

    def _exhausted(self, tick: int) -> bool:
        return self._cur is None or tick - self._cur.start_tick >= self.horizon

    def wants_request(self, tick: int) -> bool:
        """必须有块才能动: 冷启动, 或当前块已用完且没有排队块。"""
        return self._exhausted(tick) and self._next is None

    def wants_prefetch(self, tick: int) -> bool:
        c = self._cur
        if c is None or self._next is not None:
            return False
        i = tick - c.start_tick
        return 0 <= i < self.horizon and i + 1 >= self.horizon - self.lead

    def submit(self, chunk: ActionChunk) -> None:
        if chunk.actions.shape[0] < self.horizon:
            raise PolicyError(f"chunk length {chunk.actions.shape[0]} < horizon {self.horizon}")
        if self._cur is None:
            self._cur = chunk
        else:
            self._next = chunk  # 排队, 当前块用完那一拍切换

    def step_for(self, tick: int) -> ExecutedStep | None:
        if self._exhausted(tick) and self._next is not None:
            self._cur = dataclasses.replace(self._next, start_tick=tick)  # 硬切: 新块从 index 0 开始
            self._next = None
        c = self._cur
        if c is None:
            return None
        i = tick - c.start_tick
        if i < 0 or i >= self.horizon:
            return None
        return ExecutedStep(c.chunk_id, i, tick, c.actions[i])

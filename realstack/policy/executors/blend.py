"""融合执行器: 新块延迟对齐 (丢推理期间已执行的过期步) + 交接后 blend_steps 拍内与旧块线性加权。

对标: LeRobot async_inference 动作队列聚合 (按 timestep 跳过已执行步, 重叠 timestep 用 aggregate_fn 加权合并);
      VLA-RAIL 的延迟补偿索引 + 块间平滑过渡; ACT temporal ensembling 的"重叠步加权"思想 (只取交接窗口, 非全程)。
差异: 预取触发同 PrefetchExecutor (`i+1 >= H-lead`, 由 PolicySource 经 RequestDispatcher 发出); 新块**到达即接管**
      (不等旧块用完): 按 timeline.align_chunk 对齐到 start = request_tick (+ 期间没执行步的饥饿拍), 到达那一拍从
      index = 已执行过期步数 开始用; 接管后第 k 拍 (k=0..n-1, n=blend_steps) 输出 = w·new + (1-w)·old,
      w = (k+1)/(n+1) (从 1/(n+1) 升到 n/(n+1)), old = "没有这块新块时执行器本来的输出" (含进行中的上一次交接,
      递归, 窗口重叠也连续), 旧侧那一拍已无步 (用完) 则直接用新; 只混合关节维 (及 a32 的补零维), 夹爪维
      (模型空间第 gripper_dim=7 列) 默认直接取新块 —— 二指夹爪开/合两态, 线性混合会出"半开"这种训练里没有的指令;
      blend_gripper=True 才混合。blend_steps=0 精确退化为"对齐 + 硬切"。不外推: 最新块用完而下一块未到 ->
      step_for 返回 None, 由 PolicySource 按 P2-R3 判饥饿 (在途未超时, HOLD 冻结目标不计故障) 或故障 (同 prefetch)。
      执行窗口只到 index < horizon (同 sync/prefetch), 块里 horizon 之后的步不用。短于 horizon 的块 -> PolicyError。
      submit 依赖 PolicySource 的约定: chunk.start_tick = 到达那一拍 (= 本拍 step_for 的 tick)。
      默认关: profile 仍是 executor="sync"; 打开用 `--set policy.executor=blend` (可加
      `policy.executor_params.blend_steps=4 policy.executor_params.prefetch_lead=6 policy.executor_params.blend_gripper=false`),
      非 sync 执行器自动配 ThreadDispatcher (apps/run.build_dispatcher)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from realstack.core.errors import PolicyError
from realstack.core.types import ActionChunk, ExecutedStep

from .base import executor_registry
from .timeline import align_chunk


@dataclass(frozen=True)
class _Layer:
    chunk: ActionChunk  # 已对齐: tick t -> index t - chunk.start_tick
    switch_tick: int    # 接管 (到达) 的那一拍


@executor_registry.register("blend")
class BlendExecutor:
    def __init__(self, horizon: int, lead: int = 6, blend_steps: int = 4, blend_gripper: bool = False,
                 gripper_dim: int = 7):
        self.horizon = int(horizon)
        if self.horizon < 2:
            raise PolicyError(f"blend executor needs horizon >= 2, got {horizon}")
        self.lead = max(1, min(int(lead), self.horizon - 1))  # 同 PrefetchExecutor / 旧 broker
        self.blend_steps = int(blend_steps)
        if self.blend_steps < 0:
            raise PolicyError(f"blend_steps must be >= 0, got {blend_steps}")
        self.blend_gripper = bool(blend_gripper)
        self.gripper_dim = int(gripper_dim)
        self._layers: list[_Layer] = []  # 从旧到新; 最后一个 = 最新块

    def reset(self) -> None:
        self._layers = []

    def _index(self, layer: _Layer, tick: int) -> int | None:
        i = tick - layer.chunk.start_tick
        return i if 0 <= i < self.horizon else None

    def _exhausted(self, tick: int) -> bool:
        return not self._layers or tick - self._layers[-1].chunk.start_tick >= self.horizon

    def wants_request(self, tick: int) -> bool:
        """必须有块才能动: 冷启动, 或最新块已用完 (到达即接管, 没有排队块)。"""
        return self._exhausted(tick)

    def wants_prefetch(self, tick: int) -> bool:
        if not self._layers:
            return False
        i = tick - self._layers[-1].chunk.start_tick
        return 0 <= i < self.horizon and i + 1 >= self.horizon - self.lead

    def submit(self, chunk: ActionChunk) -> None:
        if chunk.actions.shape[0] < self.horizon:
            raise PolicyError(f"chunk length {chunk.actions.shape[0]} < horizon {self.horizon}")
        now, r = chunk.start_tick, chunk.request_tick  # PolicySource: start_tick = 到达拍
        # 推理期间真正执行到哪一拍为止: 最新块的用完拍; 冷启动 / reset 后没有块 = 一步没执行
        executed_until = self._layers[-1].chunk.start_tick + self.horizon if self._layers else r
        held = now - min(now, max(executed_until, r))
        aligned, _ = align_chunk(chunk, anchor_tick=r, now_tick=now, held_ticks=held)
        self._layers.append(_Layer(aligned, now))

    def step_for(self, tick: int) -> ExecutedStep | None:
        if not self._layers:
            return None
        n, g = self.blend_steps, self.gripper_dim
        # 交接窗口已结束的最新层之前的层不再影响输出: 剪掉
        keep = 0
        for k, L in enumerate(self._layers):
            if tick - L.switch_tick >= n:
                keep = k
        del self._layers[:keep]
        top = self._layers[-1]
        i_top = self._index(top, tick)
        if i_top is None:
            return None  # 最新块用完 / 未开始: 不外推
        out: np.ndarray | None = None
        for L in self._layers:
            i = self._index(L, tick)
            m = tick - L.switch_tick
            if i is None or m < 0:
                continue  # 该层本拍无步 (旧块已用完): 不参与, 上一层输出原样传下 (或由新层直接接管)
            v = L.chunk.actions[i].astype(np.float64)
            if out is None or m >= n:
                out = v
                continue
            w = (m + 1) / (n + 1)
            mixed = w * v + (1.0 - w) * out
            if not self.blend_gripper and g < v.shape[0]:
                mixed[g] = v[g]  # 夹爪取新块
            out = mixed
        return ExecutedStep(top.chunk.chunk_id, i_top, tick, out.astype(np.float32))

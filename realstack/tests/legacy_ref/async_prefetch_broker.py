# 冻结参照: 旧预取 broker (整段硬切 + 后台预取下一块)。
# 来源: vla/async_prefetch_broker.py, 最后修改 commit 3387cdc (feat(client_b): 加 --prefetch 用 AsyncPrefetchBroker ...);
#       与主 checkout 工作区版本逐字一致 (仅行尾差异)。复制时 realstack 分支 HEAD = 0aa802a22df4b05c6646f773bc4e10b8aa025864。
# 原样复制 (仅加本头注), 只作测试参照, 永不修改。
"""AsyncPrefetchBroker — 消除 chunk 边界的 ~99ms 推理 stall, 不改动作语义。

== 为什么要它 (②30Hz Phase 2, 2026-06-15) ==
裸 ActionChunkBroker (openpi 默认) 同步: 消费完整 H=16 帧 chunk → 耗尽那一步【同步阻塞】
调 policy.infer() 等 server 推理 (实测 v7/3000 infer_ms median 99ms / p90 125 / p99 154)。
@30Hz 单步预算 33ms, 这一步要 ~99ms ≈ 3 个控制步 → 每个 chunk(533ms)边界顿一下:
  15 帧跑满 30Hz + 1 帧顿 132ms → 平均 ~25Hz 且臂在每个 chunk 边界物理停顿。
这正是 ②(a) 部署 timing 病灶的一部分 (chunk 慢放 + 边界 hitch → 闭爪命令执行时机错位 →
真机浅抓/早闭)。Phase 1 (异步相机, nero_env CamStreamer) 已让【非重推步】不占预算,
但【重推那一步】的 99ms 还在 → 本 broker 把它藏到后台。

== 机制 ==
跟同步 broker 动作序列【完全一致】(整 H 帧 chunk + 边界硬切, 零 receding/零 blending),
唯一区别: chunk 耗尽前 prefetch_lead 帧, 用后台线程提前 infer 下一个 chunk →
到边界时新 chunk 已就绪, 直接换, 控制环【不阻塞】。
  - lead 帧的提前量要能藏住推理: lead*33ms ≥ p99 infer。lead=6 → 200ms > 154ms(p99) 安全。
  - 代价: 新 chunk 基于"耗尽前 lead 帧"那一刻的 obs (比同步版的 obs 旧 ~200ms)。
    远小于一个 chunk 本身 533ms 的开环跨度, 且远胜每 chunk 顿 99ms。要更强闭环反应性
    再上 RTCBroker (receding, 需 server 缝合)。

== drop-in ==
跟 ActionChunkBroker 同接口 (BasePolicy.infer(obs)->Dict 每次返回一帧 + reset()),
可直接塞进 PolicyAgent(policy=broker)。client.py 默认走它, --sync-broker 退回同步。
"""
from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, Optional

import numpy as np
import tree
from openpi_client import base_policy as _base_policy


class AsyncPrefetchBroker(_base_policy.BasePolicy):
    """整 chunk 消费 + 后台预取下一 chunk (行为同 ActionChunkBroker, 去掉边界 stall)。

    Args:
        policy: 内层真 policy (WebsocketClientPolicy)。
        action_horizon: chunk 长度 H (= server 输出 chunk size, 16)。
        prefetch_lead: 剩这么多帧时在后台启动下一发 infer (默认 6)。
            需 prefetch_lead*控制周期 ≥ p99 推理耗时, 否则边界 prefetch 没就绪会退化同步阻塞。
            @30Hz(33ms) + infer p99 154ms → lead≥5; 取 6 留余量。
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        action_horizon: int,
        prefetch_lead: int = 6,
    ):
        self._policy = policy
        self.H = int(action_horizon)
        # clamp 到 [1, H-1]: <1 没意义; >=H 永远不触发预取 (退化纯同步, 但安全)
        self.lead = max(1, min(int(prefetch_lead), self.H - 1))

        self._chunk: Optional[Dict[str, np.ndarray]] = None  # 当前 chunk (server 返回, 机器人空间)
        self._cur: int = 0                                   # chunk 内执行到的索引
        self._fired_this_chunk: bool = False                 # 本 chunk 是否已起过预取 (防重复 fire)

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch-infer")
        self._inflight: Optional[Future] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 主入口 — 每个 control tick 调一次, 立即返回一帧 (除冷启动首帧)
    # ------------------------------------------------------------------
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        # 冷启动: 还没 chunk → 同步等第一个 (一次性 ~99ms, server 已 warmup)
        if self._chunk is None:
            self._chunk = self._policy.infer(obs)
            self._cur = 0
            self._fired_this_chunk = False

        # chunk 耗尽 → 换下一个 chunk
        if self._cur >= self.H:
            self._chunk = self._take_next_chunk(obs)
            self._cur = 0
            self._fired_this_chunk = False

        # 取当前帧 (立即, 不阻塞)
        frame = self._slice_current()
        self._cur += 1

        # 剩 lead 帧时, 后台起下一发 infer (用当前 obs); 每 chunk 只 fire 一次
        if (not self._fired_this_chunk) and self._inflight is None and self._cur >= (self.H - self.lead):
            self._inflight = self._executor.submit(self._policy.infer, obs)
            self._fired_this_chunk = True

        return frame

    # ------------------------------------------------------------------
    def _take_next_chunk(self, obs: Dict) -> Dict:
        """取下一 chunk: 优先用后台预取结果 (就绪则零阻塞); 没预取/未就绪/异常 → 同步兜底。"""
        fut = self._inflight
        self._inflight = None
        if fut is not None:
            try:
                # 正常情况预取早已就绪 (lead*33ms=200ms > p99 154ms), result() 立即返回。
                # 极端慢推理 (>lead 帧) 才会在这短暂阻塞 — 优雅降级, 仍拿到正确新 chunk。
                return fut.result()
            except Exception as e:
                print(f"[AsyncPrefetchBroker] 后台预取推理异常 {e!r}, 退回同步 infer")
        # 没 fire 过预取 (理论上不会, lead<H 保证会 fire) 或预取失败 → 同步推一发
        return self._policy.infer(obs)

    def _slice_current(self) -> Dict:
        """取 _chunk[_cur] 单帧。"""
        idx = self._cur
        if idx >= self.H:        # 防御: 正常不会 (infer 里已换 chunk)
            idx = self.H - 1

        def slicer(x):
            return x[idx, ...] if isinstance(x, np.ndarray) else x

        return tree.map_structure(slicer, self._chunk)

    # ------------------------------------------------------------------
    def reset(self) -> None:
        # 等在途预取结束再清, 避免线程悬空持有旧 obs
        if self._inflight is not None:
            try:
                self._inflight.result(timeout=2.0)
            except Exception:
                pass
        self._policy.reset()
        self._chunk = None
        self._cur = 0
        self._fired_this_chunk = False
        self._inflight = None

    def shutdown(self) -> None:
        """退出时关线程池 (client finally 里调)。"""
        self._executor.shutdown(wait=False, cancel_futures=True)

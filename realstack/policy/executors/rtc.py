"""RTC 执行器桩: 预取请求带"已承诺前缀" (推理在途期间一定会执行的 d 步), 新块到达后校验前缀一致性再接管。

对标: Black et al. 2025 "Real-Time Execution of Action Chunking Flow Policies" (RTC, 推理时 inpainting): d = 推理延迟
      (控制拍数), 推理期间执行的 d 步冻结为前缀, server 生成新块时前 d 步硬约束为前缀 (guidance inpainting), 客户端从
      新块 index d 接着执行; LeRobot async_inference 的 timestep 对齐 (队列空时最近已执行 timestep 不前进)。
差异: 只做客户端协议与时间轴 (真正的 inpainting 在 server, Plan 外; czj: 暂不改 Linux server)。
      **锚点约定**: 新块锚在**请求拍** r (index i <-> 请求后执行的第 i 步; 无饥饿时 = tick r+i), 与 Task 4 blend 相同,
      复用 timeline.align_chunk(anchor_tick=r, held_ticks=饥饿拍)。理由: ① 请求在第 r 拍 step_for 之前发出, 第 r 拍那
      一步本身就在推理期间执行, 所以前缀 = 当前块从 r 起的 d 步 = "从请求拍到预计到达拍 r+d 之间执行的步" (Black et al.
      的 A_cur[s:s+d]); ② server 输出的第 0 步就是前缀第 0 步, 前缀与新块共用同一索引, 不需要另传偏移; ③ 与 blend 同一
      时间轴, 日志对齐/对照不用换算。**stale 与 d 的关系**: align_chunk 的 stale = 请求到到达之间**真正执行过**的步数
      (饥饿拍不算, LeRobot 约定)。预测准 (到达拍 = r+d) 时 stale = d, 从 index d 接着执行 = RTC 原文; 早到 (stale < d) 时
      index stale..d-1 仍在承诺区, 照执行承诺值 (承诺 = 一定执行, 坏 server 的值不发出); 晚到 (stale > k) 时 index k..
      stale-1 是 server 自由生成、旧块已按自己的值执行过的步, 一并丢弃 (= Task 4 丢过期步), 从 stale 接着走 —— 交接处
      可能跳变 (延迟低估的固有代价, 由安全链 RateLimit 限幅), emit 一次 rtc_late{stale, k, jump} (jump = |new[stale] -
      最后执行的旧块行| 最大分量, 模型/线上单位)。
      **前缀 / delay_steps (线上格式)**: committed_prefix 为 float32 ndarray, 形状 (k, D_wire); D_wire = server 返回的动作
      维度; **单位 = server 输出空间 (其 shim 之后, 即客户端收到的 actions 的空间; b2_ref = deg/mm), 不是训练/归一化空间**
      —— server 做 inpainting 前必须先逆 shim (deg->rad, mm->[0,1]) 再按 norm_stats 归一化。k == delay_steps: 前缀只含
      真正会执行的步 k = min(d, 当前块剩余步数含本拍); 块先用完 -> 之后的拍臂停着 (饥饿, 不推进步号) -> 新块步号也只前进
      k。冷启动 / 无当前块: k = 0, 前缀形状 (0, D_last) (从未收到块时 (0, 0)), delay_steps = 0 (server 应当不做 inpainting)。
      execution_horizon 目前发的是**控制 horizon H** (每块执行的步数), 不是 server 的完整预测长度 —— 含义须与 server 约定。
      **延迟估计 d (控制拍数)**: 配置 delay_steps 给定则用它; 否则 = 最近 5 块 (到达拍 - 请求拍) 的中位数 (向上取整),
      冷启动块 (执行器无块时到达, 含 server 首推 JIT) 不计入; 未实测前用 lead。按拍数而不是 往返/名义 dt 估计: 实测控制环
      拍长中位 33.6 ms 但均值 58 ms (每 8 拍一次 200+ ms 停顿), 往返/名义 dt 会把 3 拍到达估成 6 拍; 往返 rtt_ms 只留在
      遥测 ("chunk" 事件)。reset (HOLD 恢复) 不清历史 (延迟属于 server)。下限 min_delay_steps (默认 1: 非同步分发器结果
      最早下一拍才到); 上限 H//2 (可行性: RTC 要求 d <= s <= H-d, 即 2d <= H), 实测/配置值超过上限 -> 截到 H//2, emit
      一次 rtc_delay_clamped 并打印警告 (建议用更长的预测 horizon); 未实测前的 lead 回落值静默截到 H//2。
      **长期**: RTC 前缀/延迟的可行区间应基于 server 的完整预测 horizon (如 pi05 的 50 步), 而不是控制 horizon H (=8,
      客户端只执行前 H 步); 本任务不改块截断, 留给后续。
      **一致性校验** (Review Focus 5): 新块到达时比较其已执行区 index [0, min(stale, k)) 与承诺前缀, 最大绝对差 >
      prefix_atol (线上单位 deg/mm, 默认 1e-3) -> emit 一次 rtc_prefix_mismatch{max_err, d, checked, stale, chunk_id,
      request_tick}; 不论是否一致, 新块 index < k 的步一律用承诺值覆盖 (承诺区的步永不取 server 值), 再按对齐 index 接管
      —— 不一致的步一步都不会发出。注意 1e-3 deg/mm 对软 guidance inpainting 大概率太紧, 上机须调 (T8 TUNING)。
      **触发**: 同 prefetch/blend (`i+1 >= H-lead`, rtc_lead 默认 6): H=8 下几乎块一到就发下一请求 = 连续重规划
      (s ≈ d), 这正是 RTC 的设计工况 (单请求在途, 无并发)。到达即接管 / 不外推 / 短块报错 同 blend (无加权: RTC 的平滑来自
      server inpainting)。承诺前缀只在请求真正提交成功后记下 (PolicySource 调 on_submitted)。
      契约: required_conditioning = {committed_prefix, delay_steps, execution_horizon}, PolicySource 启动时检查契约
      supported_conditioning 是否覆盖, 否则 ContractError (契约默认不声明 -> 默认 profile 不受影响)。
      默认关: 打开用 `--set policy.executor=rtc
      policy.allowed_conditioning=[committed_prefix,delay_steps,execution_horizon]` (可加
      `policy.executor_params.rtc_delay_steps=3 policy.executor_params.rtc_lead=6 policy.executor_params.rtc_prefix_atol=1e-3`)。
      **server 未实现 inpainting 前不要上 executor=rtc**: 不回声前缀的 server 下每次到达都是硬切 + rtc_prefix_mismatch。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from realstack.core.errors import PolicyError
from realstack.core.events import LoopEvent
from realstack.core.types import ActionChunk, ExecutedStep, InferRequest

from .base import executor_registry
from .timeline import align_chunk

RTC_CONDITIONING = ("committed_prefix", "delay_steps", "execution_horizon")


@dataclass(frozen=True)
class _Commit:
    request_tick: int
    prefix: np.ndarray  # (k, D_wire) float32


@executor_registry.register("rtc")
class RtcExecutor:
    required_conditioning = frozenset(RTC_CONDITIONING)

    def __init__(self, horizon: int, lead: int = 6, delay_steps: int | None = None, prefix_atol: float = 1e-3,
                 sink=None, delay_window: int = 5, min_delay_steps: int = 1):
        self.horizon = int(horizon)
        if self.horizon < 2:
            raise PolicyError(f"rtc executor needs horizon >= 2, got {horizon}")
        self.lead = max(1, min(int(lead), self.horizon - 1))  # 同 prefetch / blend
        if delay_steps is not None and int(delay_steps) < 0:
            raise PolicyError(f"rtc delay_steps must be >= 0, got {delay_steps}")
        self.delay_steps = None if delay_steps is None else int(delay_steps)
        self.max_delay_steps = self.horizon // 2  # 可行性: 2d <= H
        self.min_delay_steps = max(0, min(int(min_delay_steps), self.max_delay_steps))
        self.prefix_atol = float(prefix_atol)
        self.sink = sink  # 事件 sink (rtc_prefix_mismatch / rtc_late / rtc_delay_clamped); None = 不上报
        self._delays: deque[int] = deque(maxlen=int(delay_window))  # 实测 (到达拍 - 请求拍)
        self._chunk: ActionChunk | None = None  # 已对齐: tick t -> index t - start_tick
        self._commit: _Commit | None = None     # 最近一次成功提交的请求承诺的前缀
        self._dim = 0
        self._last_t = 0.0
        self._clamp_reported = False

    def reset(self) -> None:
        self._chunk = None
        self._commit = None

    # ------------------------------------------------------------ 触发 (同 blend)
    def _exhausted(self, tick: int) -> bool:
        return self._chunk is None or tick - self._chunk.start_tick >= self.horizon

    def wants_request(self, tick: int) -> bool:
        return self._exhausted(tick)

    def wants_prefetch(self, tick: int) -> bool:
        if self._chunk is None:
            return False
        i = tick - self._chunk.start_tick
        return 0 <= i < self.horizon and i + 1 >= self.horizon - self.lead

    # ------------------------------------------------------------ 延迟估计
    def _raw_delay(self) -> tuple[int, bool]:
        """-> (未截断的 d, 是否来自配置/实测 (False = 未实测前的 lead 回落值))。"""
        if self.delay_steps is not None:
            return self.delay_steps, True
        if self._delays:
            return int(math.ceil(float(np.median(self._delays)))), True
        return self.lead, False

    def estimate_delay(self) -> int:
        raw, _ = self._raw_delay()
        return max(self.min_delay_steps, min(raw, self.max_delay_steps))

    def _check_clamp(self, tick: int) -> None:
        raw, measured = self._raw_delay()
        if not measured or raw <= self.max_delay_steps or self._clamp_reported:
            return
        self._clamp_reported = True
        src = "configured" if self.delay_steps is not None else "measured"
        print(f"[rtc] !!! 推理延迟 {raw} 拍 ({src}) 超过 RTC 可行上限 H//2 = {self.max_delay_steps} (2d <= H), "
              f"截到 {self.max_delay_steps}; 建议用更长的预测 horizon (server 完整预测长度) 或降低延迟。", flush=True)
        if self.sink is not None:
            self.sink.emit(LoopEvent(tick=int(tick), t=self._last_t, kind="rtc_delay_clamped", data={
                "raw": int(raw), "d": self.max_delay_steps, "max": self.max_delay_steps, "source": src}))

    # ------------------------------------------------------------ 请求
    def conditioning_for(self, tick: int) -> dict:
        """PolicySource 提交请求前调用 (本拍 step_for 之前): 承诺当前块从本拍起的 k 步。无副作用 (除一次性截断告警);
        承诺在 on_submitted (提交成功) 才记下。"""
        self._check_clamp(tick)
        d = self.estimate_delay()
        rows = np.zeros((0, self._dim), np.float32)
        if self._chunk is not None:
            i = tick - self._chunk.start_tick
            if 0 <= i < self.horizon:
                rows = self._chunk.actions[i:min(i + d, self.horizon)]
        prefix = np.array(rows, dtype=np.float32, copy=True)
        return {"committed_prefix": prefix, "delay_steps": int(prefix.shape[0]), "execution_horizon": self.horizon}

    def on_submitted(self, req: InferRequest) -> None:
        """PolicySource: 请求已成功交给分发器。记下承诺 (拷贝, 不受调用方改动影响)。"""
        p = req.conditioning.get("committed_prefix")
        if p is None:
            self._commit = None
            return
        self._commit = _Commit(int(req.tick), np.array(p, dtype=np.float32, copy=True))

    # ------------------------------------------------------------ 收块
    def submit(self, chunk: ActionChunk) -> None:
        if chunk.actions.shape[0] < self.horizon:
            raise PolicyError(f"chunk length {chunk.actions.shape[0]} < horizon {self.horizon}")
        now, r = chunk.start_tick, chunk.request_tick  # PolicySource: start_tick = 到达拍
        self._last_t = float(chunk.t_response)
        old = self._chunk
        if old is not None:  # 冷启动块 (含 JIT) 不计入延迟估计
            self._delays.append(int(now - r))
        executed_until = old.start_tick + self.horizon if old is not None else r
        held = now - min(now, max(executed_until, r))
        aligned, stale = align_chunk(chunk, anchor_tick=r, now_tick=now, held_ticks=held)
        commit = self._commit if self._commit is not None and self._commit.request_tick == r else None
        self._commit = None
        if commit is not None and commit.prefix.shape[0] > 0:
            aligned = self._enforce(aligned, commit, stale)
        if commit is not None and old is not None and stale > commit.prefix.shape[0]:
            self._late(aligned, old, r, stale, commit.prefix.shape[0])
        self._dim = int(aligned.actions.shape[1])
        self._chunk = aligned

    def _enforce(self, aligned: ActionChunk, commit: _Commit, stale: int) -> ActionChunk:
        """校验已执行区与承诺前缀; 承诺区一律用承诺值 (不一致的步永不发出)。"""
        p, a = commit.prefix, aligned.actions
        k = p.shape[0]
        m = min(stale, k)
        if p.shape[1] != a.shape[1]:
            self._mismatch(aligned, commit, stale, m, float("inf"))
            return aligned  # 维度都不对: 无从覆盖 (decode 会按契约拒)
        if m > 0:
            err = float(np.max(np.abs(a[:m].astype(np.float64) - p[:m].astype(np.float64))))
            if err > self.prefix_atol:
                self._mismatch(aligned, commit, stale, m, err)
        fixed = np.array(a, dtype=np.float32, copy=True)
        fixed[:k] = p
        return replace(aligned, actions=fixed)

    def _late(self, aligned: ActionChunk, old: ActionChunk, r: int, stale: int, k: int) -> None:
        """延迟低估 (stale > k): 交接处 new[stale] 与最后执行的旧块行之间可能跳变。"""
        if self.sink is None:
            return
        last_i = (r - old.start_tick) + stale - 1  # 旧块里最后真正执行的那一行
        jump = None
        if stale < self.horizon and 0 <= last_i < old.actions.shape[0] \
                and old.actions.shape[1] == aligned.actions.shape[1]:
            jump = float(np.max(np.abs(aligned.actions[stale].astype(np.float64)
                                       - old.actions[last_i].astype(np.float64))))
        self.sink.emit(LoopEvent(tick=aligned.start_tick + stale, t=aligned.t_response, kind="rtc_late", data={
            "stale": int(stale), "k": int(k), "jump": jump, "chunk_id": aligned.chunk_id,
            "request_tick": aligned.request_tick}))

    def _mismatch(self, aligned: ActionChunk, commit: _Commit, stale: int, checked: int, err: float) -> None:
        if self.sink is None:
            return
        self.sink.emit(LoopEvent(tick=aligned.start_tick + stale, t=aligned.t_response, kind="rtc_prefix_mismatch",
                                 data={"max_err": err, "d": int(commit.prefix.shape[0]), "checked": int(checked),
                                       "stale": int(stale), "chunk_id": aligned.chunk_id,
                                       "request_tick": aligned.request_tick}))

    # ------------------------------------------------------------ 取步
    def step_for(self, tick: int) -> ExecutedStep | None:
        c = self._chunk
        if c is None:
            return None
        i = tick - c.start_tick
        if not 0 <= i < self.horizon:
            return None  # 用完 / 未开始: 不外推
        return ExecutedStep(c.chunk_id, i, tick, np.asarray(c.actions[i], dtype=np.float32))

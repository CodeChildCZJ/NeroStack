"""目标来源 (TargetSource): 策略来源 PolicySource + 保持来源 HoldSource。

对标: HG-DAgger (Kelly et al. 2019) 的 robot policy / human expert 两路动作来源; openpi runtime 的 agent.get_action
      (PolicySource 内部 = ActionChunkBroker 语义: 执行器决定何时请求, 一块按 tick 逐步取用)。
差异: 每拍返回 TargetSample (带来源 + 执行步 + 模型原始动作), 而非裸 action; 推理/解码失败不抛, emit
      kind="policy_error" 并返回 None (仲裁器转 HOLD 来源并计数, ruling R8); 模型 NaN 实际先在 ActionChunk 构造处
      被拒 (core 契约), 同样按 policy_error 处理并丢弃整块, 下一拍重新请求 (旧代码: 只把 NaN 那一帧保持上一命令); chunk 违约 (短于 horizon) 属契约错,
      抛 SafetyFault 由仲裁器转 FAULT。HoldSource 目标在进入 HOLD 时冻结 (ruling R17) = 最后一次真正下发给运动后端的
      安全目标 (关节) + 最后一次下发的夹爪命令; 从未下发过才冻结首个实测位姿; HOLD 期间每拍重发同一冻结目标, 不跟随实测
      (跟随实测会让臂慢慢蠕动、夹爪松开掉海绵); 离开 HOLD (release/reset) 后下次进入重新冻结。= 旧代码故障路径"保持上一命令"。
      Plan 2a T3: 推理经 RequestDispatcher (policy/dispatch.py); 每拍 ① poll 取回结果建块 ② 必须有块且分发器空闲 ->
      提交 (Sync 同拍出结果 = Plan 1; Thread 不阻塞) ③ 执行器 wants_prefetch 且空闲 -> 提交; 出错后退避 1 拍再提交;
      超时 emit policy_error{stage:"timeout"}; reset 后在途旧请求的结果丢弃。ruling P2-R3: 无步可执行但有未超时的
      在途请求 (含冷启动 / reset 后首推, 首推超时 first_timeout_s 给 JIT 留余量) = 饥饿拍, 返回 STARVED 哨兵: 仲裁器给
      HOLD 冻结目标 (看门狗照常喂), 不计故障也不清故障计数; 块到达时 emit 一次 chunk_starved{ticks, max_consecutive}。
      无在途请求且无块 / 在途已超时 / worker 卡在超时请求上 仍是故障 (None)。线程分发时 infer_ms 恒 0 (循环不阻塞),
      后台往返记在每块的 "chunk" 事件 rtt_ms。
      Plan 2a T5: 执行器可选 conditioning_for(tick) -> dict (如 RtcExecutor 的承诺前缀), 提交时放进 encode 与
      InferRequest.conditioning, 提交成功后回调可选 on_submitted(req); 执行器可选 required_conditioning, 构造时检查契约 supported_conditioning 覆盖之, 否则
      ContractError (启动即失败, 而不是每拍 encode 报错)。
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from realstack.core.clock import Clock
from realstack.core.errors import ContractError, PolicyError, SafetyFault
from realstack.core.events import EventSink, LoopEvent
from realstack.core.types import ActionChunk, InferRequest, JointTarget, Source, TargetSample
from realstack.perception.hub import SensorSnapshot

from .dispatch import InferTimeout, SyncDispatcher, WorkerStuck


class _Starved:
    """哨兵: 本拍无步可执行, 但有未超时的在途请求 (等块中, ruling P2-R3) —— 不是故障。"""

    def __repr__(self) -> str:
        return "STARVED"


STARVED = _Starved()


class TargetSource(Protocol):
    name: Source

    def reset(self) -> None: ...

    # None = 故障 (仲裁器计 source fail + HOLD); STARVED = 等块中 (仲裁器给 HOLD 冻结目标, 不计 fail/ok)
    def next_target(self, tick: int, snap: SensorSnapshot) -> "TargetSample | None | _Starved": ...


class PolicySource:
    name = Source.POLICY

    def __init__(self, client, contract, executor, prompt: str, clock: Clock, sink: EventSink, dispatcher=None,
                 first_timeout_s: float | None = None):
        self.client = client
        self.contract = contract
        self.executor = executor
        self.prompt = prompt
        self.clock = clock
        self.sink = sink
        # Plan 2a T3: 请求经 RequestDispatcher 发出; 缺省 SyncDispatcher = Plan 1 同拍同步推理
        self.dispatcher = dispatcher if dispatcher is not None else SyncDispatcher(client, clock)
        need = frozenset(getattr(executor, "required_conditioning", ()))  # Plan 2a T5: 如 rtc 的承诺前缀
        missing = need - frozenset(getattr(contract, "supported_conditioning", ()))
        if missing:
            raise ContractError(f"executor needs conditioning {sorted(missing)} but contract "
                                f"'{getattr(contract, 'name', type(contract).__name__)}' does not declare it "
                                f"(set policy.allowed_conditioning)")
        self.first_timeout_s = first_timeout_s  # 启动/reset 后首个请求的超时 (server 首推 JIT); None = 分发器默认
        self._pending: tuple[InferRequest, float] | None = None  # 本来源提交、尚未取回的请求 (req, t_request)
        self._first = True        # 启动/reset 后还没收到过块
        self._retry_at = 0        # 出错后最早可再提交的 tick (P2-R3 minor 5: 退避 1 拍)
        self._starved_ticks = 0   # 等当前这块期间的饥饿拍数
        self._starved_run = 0
        self._starved_max = 0
        self._chunk_id = 0
        self.last_infer_ms = 0.0  # 本拍阻塞推理耗时 (本拍未阻塞推理 = 0; 后台往返记在 "chunk" 事件)
        self.last_tick: int | None = None  # last_infer_ms 属于哪一拍 (HOLD 拍不调用本来源, 循环据此不记陈旧值)

    def reset(self) -> None:
        self.executor.reset()
        self.last_infer_ms = 0.0
        self._pending = None  # 在途旧请求 (旧 obs) 的结果到达后丢弃
        self._first = True
        self._retry_at = 0
        self._starved_ticks = self._starved_run = self._starved_max = 0

    def close(self) -> None:
        self.dispatcher.close()

    def _error(self, tick: int, stage: str, e: BaseException, **extra) -> None:
        self.sink.emit(LoopEvent(tick=tick, t=self.clock.now(), kind="policy_error",
                                 data={"stage": stage, "error": repr(e), **extra}))

    def _submit(self, tick: int, snap: SensorSnapshot) -> bool:
        """编码 + 提交; 编码失败 emit policy_error{infer} (= Plan 1 阶段名) 并返回 False。"""
        t_req = self.clock.now()
        try:
            cond_for = getattr(self.executor, "conditioning_for", None)  # Plan 2a T5 (rtc); 其余执行器 = {}
            cond = cond_for(tick) if cond_for is not None else {}
            obs = self.contract.encode(snap, self.prompt, cond)
            req = InferRequest(obs=obs, tick=tick, conditioning=cond)
            self.dispatcher.submit(req, timeout_s=self.first_timeout_s if self._first else None)
        except Exception as e:
            self.last_infer_ms = (self.clock.now() - t_req) * 1000.0
            self._retry_at = tick + 1
            self._error(tick, "infer", e)
            return False
        self._pending = (req, t_req)
        on_submitted = getattr(self.executor, "on_submitted", None)  # Plan 2a T5: rtc 只在提交成功后记承诺前缀
        if on_submitted is not None:
            on_submitted(req)
        return True

    def _collect(self, tick: int) -> bool | None:
        """在循环线程取回结果并交给执行器。-> True 收到新块; False 本拍出错; None 无结果。
        超时 / 推理异常 / worker 卡死 (分发器失效) / NaN 块 -> emit policy_error 并退避 1 拍; chunk 违约 -> SafetyFault (同 Plan 1)。"""
        sync = self.dispatcher.synchronous
        try:
            got = self.dispatcher.poll()
        except PolicyError as e:
            stage = ("timeout" if isinstance(e, InferTimeout) else
                     "worker_stuck" if isinstance(e, WorkerStuck) else "infer")
            if self._pending is not None and sync:
                self.last_infer_ms = (self.clock.now() - self._pending[1]) * 1000.0
            self._pending = None
            self._retry_at = tick + 1
            if isinstance(e, WorkerStuck):  # 分发器永久失效: 此后无目标 -> 故障 -> HOLD
                self._error(tick, stage, e, action="dispatcher_dead_restart_run")
                print("[policy] !!! 推理 worker 卡死, 分发器已失效 (websocket 连接不可再用): 请重启 run; "
                      "再次出现则重启 server。现在进入 HOLD。", flush=True)
                return False
            self._error(tick, stage, e.__cause__ if e.__cause__ is not None else e)
            return False
        if got is None:
            return None
        req, actions = got
        if self._pending is None or req is not self._pending[0]:
            return None  # reset 之前提交的旧请求: 丢弃
        t_req = self._pending[1]
        self._pending = None
        t_resp = self.clock.now()
        if sync:
            self.last_infer_ms = (t_resp - t_req) * 1000.0
        try:
            chunk = ActionChunk(chunk_id=self._chunk_id, actions=np.asarray(actions),
                                request_tick=req.tick, start_tick=tick, t_request=t_req, t_response=t_resp)
        except ContractError as e:  # 模型吐 NaN/Inf (ActionChunk 拒非有限): 丢弃本块, 下一拍重新请求 (R8)
            self._retry_at = tick + 1
            self._error(tick, "chunk", e)
            return False
        try:
            self.executor.submit(chunk)
        except Exception as e:  # chunk 形状违约 (如短于 horizon) = 部署配置错, 不是瞬时故障
            self._error(tick, "submit", e)
            raise SafetyFault(f"policy chunk rejected: {e}") from e
        if not sync:  # 后台往返 (同步分发器 = Plan 1, 不加事件, 耗时在 infer_ms)
            self.sink.emit(LoopEvent(tick=tick, t=t_resp, kind="chunk", data={
                "chunk_id": self._chunk_id, "request_tick": req.tick, "arrive_tick": tick,
                "rtt_ms": (t_resp - t_req) * 1000.0}))
        if self._starved_ticks:
            self.sink.emit(LoopEvent(tick=tick, t=t_resp, kind="chunk_starved", data={
                "ticks": self._starved_ticks, "max_consecutive": self._starved_max,
                "chunk_id": self._chunk_id, "request_tick": req.tick}))
        self._starved_ticks = self._starved_run = self._starved_max = 0
        self._first = False
        self._chunk_id += 1
        return True

    def next_target(self, tick: int, snap: SensorSnapshot) -> "TargetSample | None | _Starved":
        self.last_infer_ms = 0.0
        self.last_tick = tick
        d = self.dispatcher
        # 1. 取回后台结果 (同步分发器此处恒无结果)
        self._collect(tick)
        # 2. 必须有块才能动: 提交 (同步 = 同拍出结果 = Plan 1; 线程 = 不阻塞, 等块期间为饥饿拍)
        if self.executor.wants_request(tick) and not d.busy and tick >= self._retry_at:
            if not self._submit(tick, snap):
                return None
            if d.synchronous and self._collect(tick) is False:
                return None
        # 3. 预取: 执行器要且分发器空闲
        wants_prefetch = getattr(self.executor, "wants_prefetch", None)
        if wants_prefetch is not None and not d.busy and tick >= self._retry_at and wants_prefetch(tick):
            self._submit(tick, snap)
        step = self.executor.step_for(tick)
        if step is None:
            if d.in_flight:  # 有未超时的在途请求: 饥饿, 非故障 (P2-R3)
                self._starved_ticks += 1
                self._starved_run += 1
                self._starved_max = max(self._starved_max, self._starved_run)
                return STARVED
            self._starved_run = 0
            return None
        self._starved_run = 0
        try:
            target = self.contract.decode(np.asarray(step.action)[None, :])[0]
        except Exception as e:  # ContractError (NaN / 维度) -> HOLD 来源 (R8)
            self._error(tick, "decode", e)
            return None
        return TargetSample(tick=tick, target=target, source=Source.POLICY, step=step,
                            model_action=np.asarray(step.action))


class HoldSource:
    name = Source.HOLD

    def __init__(self):
        self._last_sent_q: np.ndarray | None = None  # 最后一次下发给运动后端的关节目标
        self._last_grip: float | None = None         # 最后一次下发的夹爪命令 (m)
        self._frozen: JointTarget | None = None      # 本段 HOLD 冻结的目标

    @property
    def frozen(self) -> JointTarget | None:
        return self._frozen

    def note_sent(self, t: JointTarget) -> None:
        """控制循环每次 motion.set_target(t) 后调用。"""
        self._last_sent_q = np.array(t.q, dtype=np.float64, copy=True)
        if t.gripper is not None:
            self._last_grip = float(t.gripper)

    def release(self) -> None:
        """离开 HOLD (活动来源重新给出目标): 下次进入 HOLD 重新冻结。"""
        self._frozen = None

    def reset(self) -> None:
        self._frozen = None

    def _freeze(self, snap: SensorSnapshot) -> JointTarget:
        a = snap.arm.value
        q = self._last_sent_q if self._last_sent_q is not None else np.asarray(a.q, dtype=np.float64)
        g = self._last_grip if self._last_grip is not None else a.gripper
        return JointTarget(q=q.copy(), gripper=g)

    def next_target(self, tick: int, snap: SensorSnapshot) -> TargetSample:
        if self._frozen is None:
            self._frozen = self._freeze(snap)
        f = self._frozen
        return TargetSample(tick=tick, target=JointTarget(q=f.q.copy(), gripper=f.gripper), source=Source.HOLD,
                            step=None, model_action=None)



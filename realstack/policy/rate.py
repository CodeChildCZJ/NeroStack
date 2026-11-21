"""策略步速率适配: 控制环 control.hz 与策略动作频率 policy.action_hz (= 训练数据集 fps) 解耦。

对标: ros2_control JointTrajectoryController (轨迹点按时间戳给, 控制器以自身更新率在点间插值采样) + LeRobot
      async_inference 的"动作按 fps 节拍出队、与控制/观测频率无关"; 插值等价 ROS 的 linear 样条 (位置连续, 速度分段常数)。
差异: 不改执行器 —— 包在 PolicySource 外面, 自己持有一个**策略步时钟**: 每到一个 1/action_hz 的墙钟节拍
      (core.clock.grid_due) 才以 tick=策略步号 p (0,1,2…, 只增不跳) 调一次内层来源; 执行器 / timeline.align_chunk /
      请求拍 / lead / horizon / 饥饿计数 / rtc 延迟估计 / 失败退避 (_retry_at = 下一步) 因此全部仍以"策略步"为单位,
      与 30/30 时逐字相同。first_timeout_s / infer_timeout_s 是秒, 本来就与频率无关。
      - **插值**: 第 p 步到拍时取得目标 T_p, 此后到下一拍之间关节输出 = T_{p-1} + α·(T_p − T_{p-1}),
        α = 本步已过时间 × action_hz ∈ [0, 1] —— 到下一拍时恰好到达 T_p。代价: 关节比"最新一步"晚到最多 1 个策略步
        (30 Hz 下 ≤ 33 ms, 平均半步)。不用零阶保持的理由: 流式后端 (streaming_js 200 Hz) 要平滑目标, ZOH 每 3.3 拍一个
        台阶, 台阶被安全链逐拍限速切成锯齿; hover_force_close 的"单拍变化 < still_rad"判静止在 ZOH 下会被 0 变化拍误判。
        无上一步 (启动 / reset / 上一步饥饿或故障) 时该步直接输出 T_p (= 30 Hz 时的首步行为)。
      - **夹爪不插值**: 取最新一步的值 (P2-R4 / blend_gripper=False 同理: 二指夹爪不发训练里没有的半开中间命令;
        下发的夹爪命令集合与 30/30 时完全相同, 且不滞后)。
      - **步间拍**: 不调内层; 上一步给了目标 -> 插值目标 (step / model_action 沿用该步); 上一步饥饿 **或故障** ->
        返回 STARVED (仲裁器给 HOLD 冻结目标, 不计 fail/ok)。故障因此**按策略步计数** (fault_hold_after=3 = 3 个策略步,
        与 30/30 同为 ~100 ms), 而不是 3 个 10 ms 控制拍; 代价是故障步之间的拍在遥测里记成 "starved"。
        新块在步间到达也要等下一拍才取 (轮询只在步拍上做) —— 最多多等 1 步, 与 30/30 一致。
      - **超时 / 阻塞** (同步推理在步拍上阻塞 70–250 ms): 步号不跳 (不丢块里的步), 也不连发补拍, 从当前时刻重起算节拍
        (grid_due) —— 与 30/30 时"慢拍推迟整条时间轴"相同。内层调用本身阻塞 >= 1 步时, 本步从阻塞结束时刻重新计
        一个完整周期 (仍平滑插值到 T_p, 不在下一拍直接跳到下一步)。两种情况都计入 n_overruns。
      - **reset** (handback / resume) 后的首次调用立刻是步拍; 中途漏调 (tick 不连续, 正常只在 HOLD/接管之后且都伴随
        reset) 同样立刻重起算并丢掉插值起点。步号跨 reset 继续递增 (执行器 reset 后不看绝对步号)。
      - 事件: 内层来源 / 执行器的事件经 StepTickSink 转发: tick 改写为当前**控制拍** (与 telemetry 对齐),
        原步号放 data.policy_step; data 里的 request_tick / arrive_tick / stale 等仍是策略步。
      - 遥测: tick_extra(tick) -> {policy_step, policy_alpha} (本拍没调用 = NaN), 控制循环写成 extra_policy_step /
        extra_policy_alpha 列, 供分析 / 导出恢复策略时间轴。
      默认 (action_hz 未给或 = control.hz) 根本不装本适配器 (apps/run.py), 行为与 Plan 1 逐字相同。
"""
from __future__ import annotations

import math

import numpy as np

from realstack.core.clock import GRID_EPS_S, Clock, grid_due
from realstack.core.events import EventSink, LoopEvent
from realstack.core.types import JointTarget, Source, TargetSample
from realstack.perception.hub import SensorSnapshot

from .sources import STARVED


class StepTickSink:
    """把策略步时间轴上的事件改记到当前控制拍 (tick), 原步号存 data.policy_step。只在循环线程使用。"""

    def __init__(self, sink: EventSink):
        self.sink = sink
        self.tick = -1  # 当前控制拍 (StepRateAdapter 每拍设置)

    def emit(self, ev: LoopEvent) -> None:
        self.sink.emit(LoopEvent(tick=self.tick, t=ev.t, kind=ev.kind, data={**ev.data, "policy_step": ev.tick}))


class StepRateAdapter:
    """包住 PolicySource: 控制拍 -> 策略步 (见模块 docstring)。对仲裁器 / 控制循环表现为同一个 POLICY 来源。"""

    name = Source.POLICY

    def __init__(self, inner, control_hz: float, action_hz: float, clock: Clock, tick_sink: StepTickSink | None = None):
        c, a = float(control_hz), float(action_hz)
        if not (a > 0 and math.isfinite(a) and c > 0 and a <= c * (1 + 1e-9)):
            raise ValueError(f"need 0 < action_hz <= control_hz, got action_hz={action_hz} control_hz={control_hz}")
        self.inner = inner
        self.control_hz, self.action_hz = c, a
        self.period = 1.0 / a
        self.clock = clock
        self.tick_sink = tick_sink
        self.n_steps = 0              # 已调用内层的步数 = 下一步的步号
        self.n_overruns = 0           # 迟到 >= 1 个步周期而重起算节拍的次数
        self.last_infer_ms = 0.0
        self.last_tick: int | None = None
        self._next_t: float | None = None
        self._step: int | None = None          # 当前 (最近一次调用内层的) 步号
        self._alpha = math.nan
        self._from: JointTarget | None = None  # 插值起点 T_{p-1}
        self._cur: TargetSample | None = None  # 当前步的目标 T_p (饥饿 / 故障 = None)
        self._prev_call: int | None = None     # 上一次被调用的控制拍

    # --- 透传 (测试与 apps 直接读写内层的执行器 / 分发器) ---
    @property
    def executor(self):
        return self.inner.executor

    @property
    def dispatcher(self):
        return self.inner.dispatcher

    @dispatcher.setter
    def dispatcher(self, d) -> None:
        self.inner.dispatcher = d

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close is not None:
            close()

    def reset(self) -> None:
        self.inner.reset()
        self._next_t = None
        self._from = None
        self._cur = None
        self.last_infer_ms = 0.0

    def tick_extra(self, tick: int) -> dict:
        """本拍的策略时间轴列 (本拍没调用本来源 -> NaN)。"""
        if self.last_tick != tick or self._step is None:
            return {"policy_step": math.nan, "policy_alpha": math.nan}
        return {"policy_step": float(self._step), "policy_alpha": float(self._alpha)}

    def next_target(self, tick: int, snap: SensorSnapshot):
        now = self.clock.now()
        if self.tick_sink is not None:
            self.tick_sink.tick = tick
        if self._prev_call is None or tick != self._prev_call + 1:  # 漏调 (HOLD / 接管之后): 立刻重起算
            self._next_t = None
            self._from = None
            self._cur = None  # 不从漏调前的旧目标插值
        self._prev_call = tick
        self.last_tick = tick
        self.last_infer_ms = 0.0
        late = None if self._next_t is None else now - self._next_t
        due, self._next_t = grid_due(self._next_t, now, self.period)
        if due:
            if late is not None and late >= self.period - GRID_EPS_S:  # 与 grid_due 的重起算判据一致
                self.n_overruns += 1
            p = self.n_steps
            self.n_steps += 1
            self._step = p
            s = self.inner.next_target(p, snap)
            self.last_infer_ms = float(getattr(self.inner, "last_infer_ms", 0.0))
            t_after = self.clock.now()
            if t_after - now >= self.period - GRID_EPS_S:  # 本拍内阻塞 >= 1 步 (同步推理): 从阻塞结束重起算本步,
                self.n_overruns += 1                       # 让本步仍有完整一个周期插值过去, 而不是下一拍直接跳到下一步
                self._next_t = t_after + self.period
                now = t_after
            if isinstance(s, TargetSample):
                prev = self._cur
                self._from = prev.target if prev is not None else None
                self._cur = s
            else:
                self._from = None
                self._cur = None
                self._alpha = 0.0
                return s  # STARVED / None 原样: 仲裁器在步拍上照常计数
        self._alpha = float(np.clip(1.0 - (self._next_t - now) * self.action_hz, 0.0, 1.0))
        s = self._cur
        if s is None:
            return STARVED  # 步间拍沿用该步结论 (饥饿或故障), 不在 10 ms 拍上重复计故障
        tq = np.asarray(s.target.q, dtype=np.float64)
        q = tq if self._from is None else (1.0 - self._alpha) * np.asarray(self._from.q, np.float64) + self._alpha * tq
        return TargetSample(tick=tick, target=JointTarget(q=q, gripper=s.target.gripper), source=s.source,
                            step=s.step, model_action=s.model_action)

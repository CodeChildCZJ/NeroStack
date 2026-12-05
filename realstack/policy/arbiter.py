"""仲裁器: 按安全态与活动来源选出本拍目标。

对标: HG-DAgger (Kelly et al. 2019) 的 human-gated 切换 (门控决定谁的动作下发) + ros2 twist_mux 的优先级仲裁
      (高优先级 / 锁定源压过普通源; 源超时则退回)。
差异: 只有两级: 安全态非 RUNNING 一律 HOLD 来源; 否则活动来源, 其返回 None 时退 HOLD 并计 FaultCounter("source")
      (连续 N 次 -> 安全态 HOLD), 抛 SafetyFault 则安全态 FAULT; switch() 见下 (Plan 3 T5)。
      HOLD 目标冻结 (ruling R17): 循环每次下发后 note_sent() 告知 HoldSource; 活动来源给出目标即 release(),
      下次落到 HOLD 来源时重新冻结 (= 最后下发目标, 不跟随实测)。
      ruling P2-R3: 活动来源返回 STARVED (等块中) -> HOLD 冻结目标, 不调 faults.fail/ok; starved_tick 供记录打标。
      Plan 3 T5 switch(to, blend_s, align_tol_rad, force) (HG-DAgger 接管 / 交还):
      - 混合过渡在模型/SI 关节空间: from = 切换时最后实际下发目标 (= R17 HoldSource 冻结的同一值; 从未下发过则取
        首个混合拍的实测), 过渡 n = round(blend_s/dt) 拍, 第 k 拍 (k=1..n) 输出 (1−w)·from + w·to, w = k/n,
        source = BLEND; 按拍计 (超时拍拉长过渡, 不跳), 输出照常过修饰 + 安全链 (限速仍逐拍生效)。夹爪不混合:
        立即取目标来源的值 (同 P2-R4 / ExecutorCfg.blend_gripper=False: 二指夹爪不发半开命令)。
      - 过渡期目标来源返回 STARVED (handback 后新块未到 / 混合中途块用完): 保持最后实际下发目标 (q 与夹爪都取
        _last_sent, 从未下发过才取 from; Plan 3 T6 fix: 原先回到 from = 目标往回跳、夹爪重新开合) (source=HOLD, starved_tick 打标),
        混合权重不前进, 首个策略步到达才从 k=1 开始混合; 返回 None: 结束过渡 (blend_aborted), 转 HOLD 并照常计
        source 故障 (主臂丢失 -> 连续 N 拍 -> 安全 HOLD, Review Focus 2)。
      - 切到 TELEOP 且给 align_tol_rad: 先算 leader_error (max |leader−follower|), 超限或主臂读不到且未 force ->
        emit teleop_misaligned 返回 False, 什么都不改 (Review Focus 3)。给 align_tol_grip_m 时同时查夹爪差
        (ruling P3-R2: 主臂夹爪经 leader_gripper_scale 换算 + 限位裁剪后 vs 从臂实测, 防接管瞬间夹爪跳变);
        takeover / resume 重入用构造参数 teleop_align_tol_grip_m (默认 10 mm)。
      - switch(HOLD) 拒绝 (source_switch_rejected{hold_not_switchable}): 停住用干预 hold (安全态), 不是来源切换。
      - 被拒 (source_switch_rejected / teleop_misaligned) 同时打印一行控制台提示 (按键不会"什么都没发生")。
      - dt (过渡的拍长) 无默认值: 由组装处按 profile control.hz 传; 未给 dt 时请求 blend_s > 0 -> 拒绝 (ConfigError)。
      - 目标来源在切换时 reset(): handback 让策略执行器/在途请求作废, 下一拍重新请求 (不复用接管前旧块); 分发器
        dead 时 reset 不复活它 (PolicySource.reset 不碰 dispatcher), 此后照旧 无目标 -> 故障 -> HOLD。
      - 安全态交互 (不绕过安全态): FAULT 中切换一律拒绝 (source_switch_rejected); HOLD 中切换先做对齐检查,
        通过则排队 (source_switch_queued, 返回 False, 仍输出 HOLD), 到 resume 后首个 RUNNING 拍再执行 (重新对齐
        检查 —— 排队时丢弃 force, resume 时一律重查; 失败 -> 回安全 HOLD, 不让策略偷跑); 排队超过 pending_ttl_s
        (默认 10 s) 未执行 -> 丢弃 (source_switch_expired); 排队期间进 FAULT -> 丢弃 (source_switch_dropped)。resume
        (reset) 时活动来源为 TELEOP 且无排队 -> 自动排一次"重入": 重新对齐检查 + teleop_blend_s 过渡 (HOLD 期间
        主臂可能被挪动, 不直接跳到新读数)。过渡中途进 HOLD/FAULT -> 过渡作废。
      - on_intervention: takeover -> switch(TELEOP, teleop_blend_s, teleop_align_tol_rad, force=ev.data.force);
        handback -> switch(POLICY, teleop_blend_s); 缺对应来源 -> source_switch_rejected, 不抛。handback 后首次因等块
        保持 from 时 emit 一次 handback_waiting (+ 控制台一行)。
      - human_tick: 本拍输出由人驱动 (TELEOP, 或朝 TELEOP 的 BLEND) 的拍号; 控制循环据此让策略修饰器 (latch /
        hover_force_close / intervention_bias) 原样放行, 与 HOLD 一样不改人的动作。
      - switch_seq / last_switch (final fix wave): 每次成功切换 +1 并记 (from, to); 控制循环看到切到 POLICY
        (交还) 时对修饰器调 on_resume (见 policy/loop.py), 接管前的 latch / 悬停 / 下扎状态不在交还后复活。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from realstack.core.errors import ConfigError, HardwareError, SafetyFault
from realstack.core.events import EventSink, LoopEvent
from realstack.core.types import JointTarget, Source, TargetSample
from realstack.perception.hub import SensorSnapshot
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyMode, SafetyState

from .sources import STARVED, HoldSource


@dataclass
class _Blend:
    to: Source
    n: int                      # 过渡总拍数
    frm: JointTarget | None     # None = 从未下发过, 首个混合拍取实测
    k: int = 0                  # 已输出的混合拍数


class Arbiter:
    def __init__(self, sources: dict, active: Source, state: SafetyState, hold_after: int = 3,
                 sink: EventSink | None = None, dt: float | None = None, teleop_blend_s: float = 0.5,
                 teleop_align_tol_rad: float | None = math.radians(5.0),
                 teleop_align_tol_grip_m: float | None = 0.010, pending_ttl_s: float | None = 10.0,
                 teleop_align_grip_ref: str = "reading"):
        self.sources = dict(sources)
        self.sources.setdefault(Source.HOLD, HoldSource())
        if active not in self.sources:
            raise ConfigError(f"active source {active} not in {sorted(s.value for s in self.sources)}")
        self.active = active
        self.state = state
        self.faults = FaultCounter("source", hold_after, state)
        self.starved_tick: int | None = None  # 最近一次活动来源饥饿 (STARVED) 的拍号, 记录打标用
        # Plan 3 T5: 切换 / 混合过渡
        self.sink = sink if sink is not None else state.sink
        if dt is not None and not (float(dt) > 0 and math.isfinite(float(dt))):
            raise ConfigError(f"dt must be finite > 0, got {dt}")
        if dt is None and Source.TELEOP in self.sources:
            raise ConfigError("Arbiter with a TELEOP source needs dt (= 1 / control.hz) for blending")
        self.dt = None if dt is None else float(dt)
        self.teleop_blend_s = float(teleop_blend_s)
        self.teleop_align_tol_rad = teleop_align_tol_rad
        self.teleop_align_tol_grip_m = teleop_align_tol_grip_m
        if teleop_align_grip_ref not in ("reading", "command"):
            raise ConfigError(f"teleop_align_grip_ref must be reading|command, got {teleop_align_grip_ref!r}")
        self.teleop_align_grip_ref = teleop_align_grip_ref   # 11-22: command = 夹爪对齐比"最后下发目标" (见 grip_align_ref)
        self.pending_ttl_s = pending_ttl_s
        self.human_tick: int | None = None          # 本拍输出由人驱动 (TELEOP / 朝 TELEOP 的 BLEND): 修饰器放行
        self._last_sent: JointTarget | None = None  # 最后实际下发目标 (混合 from)
        self._last_snap = None                      # 最近一拍快照 (switch 未给 snap 时做对齐检查)
        self._blend: _Blend | None = None
        self._pending: tuple | None = None          # HOLD 中排队的切换 (to, blend_s, tol, tol_grip, reason, t_queued)
        self._handback = None                       # None | "armed" (等首个策略步) | "waiting" (已报 handback_waiting)
        self.switch_seq = 0                         # 成功切换计数 (控制循环据此在交还拍 on_resume 修饰器)
        self.last_switch: tuple | None = None       # 最近一次成功切换 (from, to)

    @property
    def active_source(self):
        return self.sources[self.active]

    def reset(self) -> None:
        for s in self.sources.values():
            s.reset()
        self._blend = None  # 过渡作废 (resume 时调用)
        if self.active is Source.TELEOP and self._pending is None:  # 重入遥操: 重新对齐 + 过渡 (见 docstring)
            self._pending = (Source.TELEOP, self.teleop_blend_s, self.teleop_align_tol_rad,
                             self.teleop_align_tol_grip_m, "resume", self.state.now())

    def note_sent(self, target) -> None:
        """控制循环在 motion.set_target(target) 之后调用 (R17: HOLD 冻结在最后下发目标)。"""
        self._last_sent = JointTarget(q=np.array(target.q, dtype=np.float64, copy=True), gripper=target.gripper)
        h = self.sources[Source.HOLD]
        if hasattr(h, "note_sent"):
            h.note_sent(target)

    def _release_hold(self) -> None:
        h = self.sources[Source.HOLD]
        if hasattr(h, "release"):
            h.release()

    # --- Plan 3 T5: 切换 ---
    def _emit(self, kind: str, data: dict) -> None:
        self.sink.emit(LoopEvent(tick=self.state.tick, t=self.state.now(), kind=kind, data=data))

    @staticmethod
    def _say(msg: str) -> None:
        print(f"[arbiter] {msg}", flush=True)

    def _reject(self, to: Source, reason: str, **extra) -> bool:
        self._emit("source_switch_rejected", {"to": to.value, "reason": reason, **extra})
        self._say(f"切换到 {to.value} 被拒: {reason}" + (f" ({extra})" if extra else ""))
        return False

    def grip_align_ref(self) -> float | None:
        """夹爪对齐 / 主臂扳机跟随的参考 (m): command 模式 = 最后实际下发的夹爪目标 (防接管瞬间命令跳变: 夹着东西时
        实测比命令宽, 比实测会让接管后命令变松); 没下发过 / reading 模式 -> None (= 用从臂实测)。"""
        if self.teleop_align_grip_ref != "command" or self._last_sent is None or self._last_sent.gripper is None:
            return None
        return float(self._last_sent.gripper)

    def _misaligned(self, to: Source, tol: float | None, tol_grip: float | None, force: bool, snap) -> bool:
        """切到 TELEOP 前的对齐检查 (关节 + 夹爪, P3-R2); 不通过时 emit teleop_misaligned 并返回 True。"""
        if to is not Source.TELEOP or force or (tol is None and tol_grip is None):
            return False
        d = {"err_deg": None, "grip_err_mm": None,
             "tol_deg": None if tol is None else math.degrees(tol),
             "tol_grip_mm": None if tol_grip is None else tol_grip * 1000.0}
        snap = snap if snap is not None else self._last_snap
        err = gerr = None
        try:
            if snap is None:
                raise HardwareError("no follower snapshot yet")
            src = self.sources[Source.TELEOP]
            if tol is not None:
                err = float(src.leader_error(snap))
                d["err_deg"] = math.degrees(err)
            if tol_grip is not None:
                gerr = float(src.gripper_error(snap, self.grip_align_ref()))
                d["grip_err_mm"] = None if math.isnan(gerr) else gerr * 1000.0
        except HardwareError as e:
            d["error"] = str(e)
        bad = "error" in d or (tol is not None and not err <= tol) or (tol_grip is not None and not gerr <= tol_grip)
        if not bad:  # NaN 也拒 (not x <= tol)
            return False
        self._emit("teleop_misaligned", d)
        self._say(f"接管被拒: 主从未对齐 err={d['err_deg']}° (tol {d['tol_deg']}°), grip_err={d['grip_err_mm']} mm "
                  f"(tol {d['tol_grip_mm']} mm){' ' + d['error'] if 'error' in d else ''}; 先把主臂摆到从臂附近")
        return True

    def switch(self, to: Source, blend_s: float = 0.0, align_tol_rad: float | None = None, force: bool = False,
               snap=None, align_tol_grip_m: float | None = None) -> bool:
        """切换活动来源; True = 已切换。见模块 docstring (对齐检查 / 混合过渡 / HOLD 排队 / FAULT 拒绝)。
        snap: 对齐检查用的从臂快照 (控制循环干预分发传本拍快照); 缺省用最近一次 select 的快照。
        align_tol_grip_m: 夹爪对齐容差 (m); None = 不查夹爪 (takeover / resume 重入用构造参数的默认 10 mm)。"""
        return self._request(to, blend_s, align_tol_rad, align_tol_grip_m, force, snap, reason="request")

    def _request(self, to: Source, blend_s: float, tol: float | None, tol_grip: float | None, force: bool, snap,
                 reason: str) -> bool:
        if to not in self.sources:
            raise ConfigError(f"unknown source {to}")
        if to is Source.HOLD:  # 停住 = 安全态 hold (干预 h), 不是来源切换
            return self._reject(to, "hold_not_switchable")
        blend_s = float(blend_s)
        if not (blend_s >= 0 and math.isfinite(blend_s)):
            raise ConfigError(f"blend_s must be finite >= 0, got {blend_s}")
        if blend_s > 0 and self.dt is None:
            raise ConfigError("Arbiter.dt not set: pass dt=1/control.hz to blend")
        mode = self.state.mode
        if mode is SafetyMode.FAULT:
            return self._reject(to, "safety_fault")
        if reason == "request" and to is self.active:
            if self._pending is not None:  # HOLD 中请求回到当前来源 = 取消排队
                self._pending = None
                self._emit("source_switch_cancelled", {"to": to.value})
                self._say(f"已取消排队的切换 (保持 {to.value})")
                return False
            return self._reject(to, "already_active")
        if self._misaligned(to, tol, tol_grip, force, snap):
            return False
        if mode is not SafetyMode.RUNNING:  # HOLD: 排队到 resume, 绝不绕过 HOLD; force 丢弃, resume 时一律重查对齐
            self._pending = (to, blend_s, tol, tol_grip, reason, self.state.now())
            self._emit("source_switch_queued", {"from": self.active.value, "to": to.value, "blend_s": blend_s,
                                                "force_dropped": bool(force)})
            self._say(f"HOLD 中: 切换到 {to.value} 已排队, resume 后执行 (届时重查对齐)")
            return False
        frm = self.active
        self.sources[to].reset()  # handback: 策略旧块 / 在途请求作废 (dead 分发器不复活)
        n = int(round(blend_s / self.dt)) if blend_s > 0 else 0
        self._blend = _Blend(to=to, n=n, frm=self._last_sent) if n >= 1 else None
        self.active = to
        self._pending = None
        self._handback = "armed" if to is Source.POLICY else None
        self.switch_seq += 1
        self.last_switch = (frm, to)
        self._emit("source_switch", {"from": frm.value, "to": to.value, "blend_s": blend_s,
                                     "blend_ticks": n if self._blend is not None else 0, "forced": bool(force),
                                     "reason": reason})
        return True

    def on_intervention(self, ev, tick: int | None = None, snap=None) -> None:
        """控制循环干预分发: takeover / handback (其余动作忽略)。"""
        if ev.action == "takeover":
            to, tol, tol_grip = Source.TELEOP, self.teleop_align_tol_rad, self.teleop_align_tol_grip_m
        elif ev.action == "handback":
            to, tol, tol_grip = Source.POLICY, None, None
        else:
            return
        if to not in self.sources:
            self._reject(to, f"{to.value}_not_configured")
            return
        force = bool((ev.data or {}).get("force", False))
        try:
            self.switch(to, self.teleop_blend_s, tol, force=force, snap=snap, align_tol_grip_m=tol_grip)
        except ConfigError as e:  # 配置错 (如未给 dt) 不让一次按键拖垮控制循环
            self._reject(to, "config_error", error=str(e))

    def _apply_pending(self, tick: int, snap: SensorSnapshot) -> bool:
        """resume 后首个 RUNNING 拍执行排队的切换; 被拒 (对齐失败) -> 回安全 HOLD 并返回 False。"""
        to, blend_s, tol, tol_grip, reason, _ = self._pending
        self._pending = None
        try:
            ok = self._request(to, blend_s, tol, tol_grip, False, snap,
                               reason="queued" if reason == "request" else reason)
        except ConfigError as e:
            ok = self._reject(to, "config_error", error=str(e))
        if ok:
            return True
        self.state.hold(f"switch to {to.value} rejected at resume")
        return False

    def _expire_pending(self) -> None:
        if self._pending is None or self.pending_ttl_s is None:
            return
        age = self.state.now() - self._pending[5]
        if age > self.pending_ttl_s:
            to = self._pending[0]
            self._pending = None
            self._emit("source_switch_expired", {"to": to.value, "age_s": age, "ttl_s": self.pending_ttl_s})
            self._say(f"排队的切换到 {to.value} 已过期 ({age:.1f}s > {self.pending_ttl_s}s), 已丢弃; 需要请重按")

    def _blend_select(self, tick: int, snap: SensorSnapshot, s) -> TargetSample:
        b = self._blend
        if b.frm is None:
            a = snap.arm.value
            b.frm = JointTarget(q=np.array(a.q, dtype=np.float64, copy=True), gripper=a.gripper)
        if s is STARVED:  # 新块未到: 保持最后实际下发目标 (q + 夹爪; 无则 from), 权重不前进 (T6 fix: 不回跳 from)
            self.starved_tick = tick
            hold = self._last_sent if self._last_sent is not None else b.frm
            return TargetSample(tick=tick, target=JointTarget(q=np.array(hold.q, dtype=np.float64, copy=True),
                                                              gripper=hold.gripper),
                                source=Source.HOLD, step=None, model_action=None)
        b.k += 1
        w = b.k / b.n
        q = (1 - w) * b.frm.q + w * np.asarray(s.target.q, dtype=np.float64)
        if b.k >= b.n:
            self._blend = None
        if b.to is Source.TELEOP:
            self.human_tick = tick
        return TargetSample(tick=tick, target=JointTarget(q=q, gripper=s.target.gripper), source=Source.BLEND,
                            step=s.step, model_action=s.model_action)

    def _hold(self, tick: int, snap: SensorSnapshot) -> TargetSample:
        return self.sources[Source.HOLD].next_target(tick, snap)

    def select(self, tick: int, snap: SensorSnapshot) -> TargetSample:
        self._last_snap = snap
        self._expire_pending()
        if self.state.mode is not SafetyMode.RUNNING:
            self._blend = None
            if self.state.mode is SafetyMode.FAULT and self._pending is not None:
                self._emit("source_switch_dropped", {"to": self._pending[0].value, "reason": "safety_fault"})
                self._pending = None
            return self._hold(tick, snap)
        if self._pending is not None and not self._apply_pending(tick, snap):
            return self._hold(tick, snap)
        try:
            s = self.active_source.next_target(tick, snap)
        except SafetyFault as e:
            self.state.fault(str(e))
            return self._hold(tick, snap)
        if self._handback is not None and self.active is Source.POLICY:
            if s is STARVED:
                if self._handback == "armed":
                    self._handback = "waiting"
                    self._emit("handback_waiting", {})
                    self._say("handback: 保持当前位置, 等策略新块 ...")
            else:
                self._handback = None
        if self._blend is not None:
            if s is None:  # 过渡中目标来源无目标: 结束过渡, 走下面的 None 路径 (HOLD + 计数)
                b, self._blend = self._blend, None
                self._emit("blend_aborted", {"to": b.to.value, "k": b.k, "n": b.n})
            elif s is STARVED:
                return self._blend_select(tick, snap, s)  # P2-R3: 不计 fail/ok
            else:
                self.faults.ok()
                self._release_hold()
                return self._blend_select(tick, snap, s)
        if s is STARVED:  # P2-R3: 等块中, 给 HOLD 冻结目标, 不计 fail 也不 ok (不清已有计数)
            self.starved_tick = tick
            return self._hold(tick, snap)
        if s is None:
            self.faults.fail(f"{self.active.value} gave no target at tick {tick}")
            return self._hold(tick, snap)
        self.faults.ok()
        if self.active is not Source.HOLD:
            self._release_hold()
        if self.active is Source.TELEOP:
            self.human_tick = tick
        return s

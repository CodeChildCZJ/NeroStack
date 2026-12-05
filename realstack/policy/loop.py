"""唯一控制循环: 感知快照 -> 干预 -> 仲裁 -> 修饰 -> 安全链 -> 下发 -> 记录 -> 定拍。

对标: openpi_client runtime.Runtime (`max_hz` 定拍, 每步 get_observation -> agent.get_action -> apply_action)
      + LeRobot record_loop (`busy_wait` 定拍, 先写帧再推理) + experiments/agilex_route/client_b.py 主循环 (逐行顺序)。
差异: 多了 Arbiter / 安全状态机 (RUNNING/HOLD/FAULT) / 事件流 / 干预轮询; FAULT 时不下发但循环继续 (可看可记);
      HOLD/FAULT->RUNNING (FAULT 需先 clear) 时重置所有 FaultCounter 与 Watchdog 并 reset 来源 (避免残留计数立刻再 HOLD);
      只依赖 core 的 TickLogger/Renderer 协议 (ruling R1), 工厂 build_loop 在 apps/run.py。
      看门狗按旧顺序 set_target -> feed -> check, 只在不下发 (FAULT) 时才会超时; 推理慢不触发 HOLD (保持旧默认行为)。
      run() 结束状态反映安全态 (ruling R16): 运行中进过 FAULT -> "fault"; 结束时在 HOLD -> "hold"; 否则 "ok"
      (Ctrl+C / 异常仍为 "interrupted" / "error"); 记录元数据带 final_safety_mode / worst_safety_mode。
      Plan 3 T6: hub 带主臂 (hub.leader) 时每拍 TickRecord.extra = {leader_q (7,) rad, leader_grip m} (本拍读不到 ->
      NaN, 列照样存在); 无主臂 extra 为空 (telemetry 不变)。request_stop(): 其它线程/按键回调请求在本拍结束后
      正常退出 (采集 esc 用; 结束状态照常按安全态判, 不算 interrupted)。
      final fix wave: 仲裁器切到 POLICY (交还 / 任何离开 TELEOP 的切换, 含 HOLD 排队到 resume 才执行的) 的那一拍,
      在修饰前对每个修饰器调 on_resume(tick) (无则 reset()) —— 与 HOLD->RUNNING 同一语义 (ruling P2-R2): 操作员意图
      (偏置目标 / 夹爪覆盖, 含接管期间按的偏置键) 保留并按 ramp 叠上, latch / 悬停计数清零, 进行中的下扎取消。
      接管期间修饰器不 apply (human_tick), 状态冻结; 不这样做, 交还后会复活接管前的强制闭爪 / 下扎 / latch。
      policy.action_hz 解耦 (policy/rate.py; 默认不开 = 以上全部不变): 控制环仍按 control.hz 逐拍跑 (遥操 / HOLD /
      混合 / 安全链 / 记录都逐控制拍), 策略步由 StepRateAdapter 按 action_hz 推进; 每拍 extra 多 policy_step /
      policy_alpha 两列; 录像只在 1/action_hz 网格上写帧 (相机本身 ≤30 fps, 100 Hz 写 = 七成重复帧, 且 mp4v 编码
      1280x480 每帧数 ms 挤占 10 ms 拍预算), video_ticks.npy 照常逐帧记 tick。
      对齐提示 (2026-11-11 上机加): 有 TELEOP 来源、安全态 HOLD 且尚未接管时, 每 ALIGN_HINT_PERIOD_S 秒在控制台打印一行
      逐关节 主-从 差 + 夹爪差 + 能否按 t (容差 = 仲裁器 teleop_align_tol_*), 让操作员看着数把主臂摆到从臂附近
      (原来只有按 t 被拒才知道差多少)。只打印, 不改任何控制; 读主臂失败等异常一律吞掉。
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np

from realstack.config.schema import decoupled_action_hz
from realstack.control.base import MotionBackend
from realstack.control.receipts import ReceiptBatch, ReceiptEvent, ReceiptLog
from realstack.core.clock import Clock, grid_due
from realstack.core.errors import SafetyFault
from realstack.core.events import (EventSink, InterventionSource, ListSink, LoopEvent, Renderer, TickLogger,
                                   TickRecord)
from realstack.core.types import Source
from realstack.perception.contracts.base import CAM_HIGH, CAM_WRIST
from realstack.perception.hub import SensorHub, snapshot_stamps
from realstack.safety.chain import SafetyChain
from realstack.safety.state import SafetyMode, SafetyState
from realstack.safety.watchdog import Watchdog

from .arbiter import Arbiter

ALIGN_HINT_PERIOD_S = 1.0


def format_align_hint(leader_q, follower_q, leader_grip_m, follower_grip_m, tol_deg, tol_grip_mm) -> tuple[bool, str]:
    """主从对齐提示行。leader_grip_m = 已按 leader_gripper_scale 换算 + 限位裁剪的从臂夹爪目标 (m), 可 None。
    返回 (是否已满足接管条件, 文本)。符号 = 主 - 从: 正 = 主臂该关节比从臂大, 把主臂往负方向掰。"""
    d = np.degrees(np.asarray(leader_q, float) - np.asarray(follower_q, float))
    worst = int(np.argmax(np.abs(d)))
    ok_j = tol_deg is None or abs(d[worst]) <= tol_deg
    if leader_grip_m is None or follower_grip_m is None:
        gtxt, ok_g = "夹爪 ?", tol_grip_mm is None
    else:
        gd = 1000.0 * (float(leader_grip_m) - float(follower_grip_m))
        ok_g = tol_grip_mm is None or abs(gd) <= tol_grip_mm
        gtxt = f"夹爪 {gd:+.0f}mm" + ("" if ok_g else f"(要<{tol_grip_mm:.0f})")
    joints = " ".join(f"j{i + 1}{x:+.1f}" + ("*" if tol_deg is not None and abs(x) > tol_deg else "") for i, x in enumerate(d))
    ok = ok_j and ok_g
    tail = "→ 可以按 t 接管" if ok else f"→ 还不行 (最大 j{worst + 1} {d[worst]:+.1f}°, 要 <{tol_deg:.0f}°; *=超限)"
    return ok, f"[对齐 主-从] {joints} | {gtxt} {tail}"

_SEVERITY = {SafetyMode.RUNNING: 0, SafetyMode.HOLD: 1, SafetyMode.FAULT: 2}


@dataclass
class LoopParts:
    hub: SensorHub
    arbiter: Arbiter
    shapers: list
    safety: SafetyChain
    safety_state: SafetyState
    watchdog: Watchdog
    motion: MotionBackend
    intervention: InterventionSource
    faults: list = field(default_factory=list)  # 所有 FaultCounter (resume 时 reset)
    sink: EventSink = field(default_factory=ListSink)
    torque: object | None = None  # TorqueMonitor (Plan 2a T7); None = 不监测
    mirror: object | None = None  # 主臂镜像协调器 (policy/leader_mirror.py, 11-19); None = 不镜像 (旧行为)


def _accepts_ref(fn) -> bool:
    try:
        return "ref" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


class ControlLoop:
    def __init__(self, profile, session_parts: LoopParts, clock: Clock,
                 record: TickLogger | None = None, viz: Renderer | None = None):
        self.profile = profile
        self.parts = session_parts
        self.clock = clock
        self.record = record
        self.viz = viz
        self.dt = 1.0 / float(profile.control.hz)
        # policy.action_hz 解耦 (policy/rate.py): 录像只在 1/action_hz 网格上写帧 (None = 每拍写, 旧行为)
        ahz = decoupled_action_hz(profile)
        self.video_period = None if ahz is None else 1.0 / ahz
        self._video_next: float | None = None
        self._last_mode = session_parts.safety_state.mode
        self.worst_mode = session_parts.safety_state.mode
        self._torque_seq = None  # 已检查过的最新力矩读数 seq (沿用拍不重复检查)
        self._stop_requested = False  # Plan 3 T6: request_stop()
        self._switch_seq = getattr(session_parts.arbiter, "switch_seq", 0)  # final fix wave: 交还时 on_resume 修饰器
        self._align_hint_next: float | None = None
        # D28 (2026-11-12, RPent observe): 每拍的快照引用。SensorSnapshot 是 frozen dataclass, 图像在 Image 构造时
        # 已拷贝并设只读 -> 整拍不可变; 引用赋值在 CPython 下原子, 其他线程读到的总是完整的一拍。run 之前为 None。
        self.last_snapshot = None
        # D30/D34/D35 (2026-11-12, RPent chunk_step): 执行回执 = 只追加的冻结事件流 (control/receipts.py)。
        # loop 和后端只追加, 不回调外部代码; 消费者在自己线程 receipts_since(seq) 轮询。
        self.receipts = ReceiptLog(clock)
        motion = session_parts.motion
        bind = getattr(motion, "bind_receipts", None)
        st_fn = getattr(motion, "set_target", None)
        # 只有 "有 bind_receipts 且 set_target 收 ref" 的后端才传 ref; 记下那个函数, 之后被替换 (测试 / 包装) 就不再传
        self._ref_fn = getattr(st_fn, "__func__", None) if callable(bind) and _accepts_ref(st_fn) else None
        if self._ref_fn is not None:
            bind(self.receipts)

    def latest_snapshot(self):
        """最近一拍的 SensorSnapshot (只读; 跨线程安全, 见 __init__ 注释); 还没跑过任何一拍 = None。"""
        return self.last_snapshot

    def latest_receipt(self) -> ReceiptEvent | None:
        """最新一条执行回执事件 (线程安全)。"""
        return self.receipts.latest()

    def receipts_next_seq(self) -> int:
        """下一条回执将得到的 seq (提交块之前记下, 之后 receipts_since 从这里读)。"""
        return self.receipts.next_seq()

    def receipts_since(self, seq: int = 0) -> ReceiptBatch:
        """seq 起 (含) 的回执事件; batch.next_seq 供下次调用, batch.gap = 中间有事件被挤掉 (不能推断已执行)。"""
        return self.receipts.since(seq)

    def request_stop(self) -> None:
        """请求在当前拍结束后退出 run() (线程安全: 只置标志)。"""
        self._stop_requested = True

    def _note_mode(self) -> None:
        m = self.parts.safety_state.mode
        if _SEVERITY[m] > _SEVERITY[self.worst_mode]:
            self.worst_mode = m

    # --- 事件 ---
    def _emit(self, tick: int, kind: str, data: dict) -> None:
        self.parts.sink.emit(LoopEvent(tick=tick, t=self.clock.now(), kind=kind, data=data))

    def _on_resume(self, tick: int) -> None:
        p = self.parts
        for fc in p.faults:
            fc.reset()
        p.watchdog.reset()
        p.arbiter.reset()  # 旧块已过期, 重新请求
        self._resume_shapers(tick)
        self._emit(tick, "resume", {})

    def _resume_shapers(self, tick: int) -> None:
        for sh in self.parts.shapers:  # ResumeAware: 保留操作员意图, 只重置计时器 (ruling P2-R2); 否则整体 reset
            if hasattr(sh, "on_resume"):
                sh.on_resume(tick)
            else:
                sh.reset()

    def _check_handback(self, tick: int) -> None:
        """仲裁器本拍 (干预或排队) 切到了 POLICY -> 修饰器 on_resume (见模块 docstring final fix wave)。"""
        seq = getattr(self.parts.arbiter, "switch_seq", None)
        if seq is None or seq == self._switch_seq:
            return
        self._switch_seq = seq
        frm, to = self.parts.arbiter.last_switch
        if to is Source.POLICY and frm is not to:
            self._resume_shapers(tick)

    def _handle_intervention(self, tick: int, snap=None) -> None:
        st = self.parts.safety_state
        for ev in self.parts.intervention.poll():
            self._emit(tick, "intervention", {"t": ev.t, "key": ev.key, "action": ev.action, "data": ev.data})
            if ev.action == "discard_last":  # 11-22 DAgger 撤销: 只记事件 (导出按它丢段), 不影响控制
                print(f"[dagger] 已撤销最近一段接管 (tick {tick}); 导出时丢掉", flush=True)
            try:
                if ev.action == "hold":
                    st.hold("operator")
                elif ev.action == "resume":
                    st.resume()
                elif ev.action == "clear":
                    st.clear()
            except SafetyFault as e:
                self._emit(tick, "intervention_rejected", {"action": ev.action, "error": str(e)})
            for sh in self.parts.shapers:  # InterventionAware (policy/shapers_builtin.py)
                if hasattr(sh, "on_intervention"):
                    sh.on_intervention(ev, tick)
            if self.parts.mirror is not None:  # 11-19 主臂镜像: takeover 时主臂还不能拖 -> 先停从臂 (切换排队, resume 重查对齐)
                ev = self.parts.mirror.before_intervention(ev, st, self.parts.arbiter)
            if hasattr(self.parts.arbiter, "on_intervention"):  # Plan 3 T5: takeover / handback -> Arbiter.switch
                self.parts.arbiter.on_intervention(ev, tick, snap)

    # --- 单拍 ---
    def _align_hint(self, snap) -> None:
        """HOLD 且可接管时每秒打印主从对齐提示 (见模块 docstring); 任何异常吞掉, 绝不影响控制。"""
        try:
            arb = self.parts.arbiter
            src = (getattr(arb, "sources", None) or {}).get(Source.TELEOP)
            if src is None or getattr(arb, "active", None) is Source.TELEOP or self.parts.safety_state.mode is not SafetyMode.HOLD:
                self._align_hint_next = None
                return
            now = self.clock.now()
            if self._align_hint_next is not None and now < self._align_hint_next:
                return
            self._align_hint_next = now + ALIGN_HINT_PERIOD_S
            lead = src.read()
            tol = getattr(arb, "teleop_align_tol_rad", None)
            tolg = getattr(arb, "teleop_align_tol_grip_m", None)
            fq = src.align_ref(snap.arm.value.q) if hasattr(src, "align_ref") else snap.arm.value.q  # 镜像: 同对齐检查口径
            gref = arb.grip_align_ref() if hasattr(arb, "grip_align_ref") else None   # 11-22: 与对齐检查同参考
            _, line = format_align_hint(lead.q, fq, src.target_gripper(lead.gripper),
                                        snap.arm.value.gripper if gref is None else gref,
                                        None if tol is None else float(np.degrees(tol)),
                                        None if tolg is None else 1000.0 * float(tolg))
            print(line, flush=True)
        except Exception:
            pass

    def _tick(self, tick: int, loop_dt: float, t_start: float) -> None:
        p = self.parts
        st = p.safety_state
        st.tick = tick
        # 1. 快照 + 录像 (= 旧 build_b_obs + rec.write, 在推理前)
        snap = p.hub.snapshot(tick)
        self.last_snapshot = snap  # D28: 给 RPent observe 等读者 (不另读硬件)
        if self.record is not None and CAM_HIGH in snap.images and CAM_WRIST in snap.images and self._video_due(t_start):
            self.record.add_frame(snap.images[CAM_HIGH].value.rgb, snap.images[CAM_WRIST].value.rgb)
        if p.torque is not None and snap.torques is not None and snap.torques.seq != self._torque_seq:
            self._torque_seq = snap.torques.seq
            p.torque.check(snap.torques)  # 超阈值 -> torque_exceed 事件; mode=hold 时 state.hold
        # 2. 干预
        self._handle_intervention(tick, snap)
        if p.mirror is not None:  # 11-19 主臂镜像: 跟随 / 收敛 / 切换推进; 主臂可拖后 resume 自己那次 HOLD
            p.mirror.on_tick(snap, st, p.arbiter)
        self._note_mode()
        if self._last_mode is not SafetyMode.RUNNING and st.mode is SafetyMode.RUNNING:  # HOLD 或 FAULT->clear->resume
            self._on_resume(tick)
        self._align_hint(snap)
        # 3. 仲裁 + 修饰
        sample = p.arbiter.select(tick, snap)
        self._check_handback(tick)
        human = getattr(p.arbiter, "human_tick", None) == tick  # Plan 3 T5: 人驱动 (TELEOP / 朝 TELEOP 的 BLEND) 不修饰
        for sh in (() if human else p.shapers):
            sample = sh.apply(sample, snap)
        # 4. 安全链
        try:
            res = p.safety.apply(sample.target, measured=snap.arm.value, dt_measured=loop_dt)
            safe, changes = res.target, res.changes
        except SafetyFault as e:  # 无安全输出: 不下发, 记录里 safe 记 NaN (绝不把未过滤目标记成 safe)
            st.fault(f"safety: {e}")
            safe, changes = None, [f"safety_fault:{e}"]
        # 5. 下发
        if hasattr(p.motion, "set_smoothing"):  # streaming Ruckig 平滑: 只对策略驱动生效; 非 RUNNING -> 刹停
            p.motion.set_smoothing(policy=not human, hold=st.mode is not SafetyMode.RUNNING)
        # 5. 下发。回执 (D30/D34/D35): submit 在 set_target 之前追加 (先占 seq, 后端的 written 才有处可指);
        #    后端返回 False = rejected -> 不算已执行 (不 note_sent / 不 on_sent / 不喂 watchdog); None (旧后端) = accepted。
        #    HOLD: 发冻结的 hold 目标 (arbiter 给的), 不发待执行的 POLICY 目标; FAULT: 不写, 记 skipped。
        ctx = dict(tick=tick, source=sample.source.value,
                   chunk_id=sample.step.chunk_id if sample.step is not None else -1,
                   chunk_index=sample.step.index if sample.step is not None else -1,
                   mode=st.mode.value, measured=snap.arm)  # Stamped: 带臂读数自己的 seq / t_capture
        if safe is not None and st.mode is not SafetyMode.FAULT:
            ref = self.receipts.submit(target=safe, safety_changes=changes, **ctx)
            fn = p.motion.set_target
            takes_ref = self._ref_fn is not None and getattr(fn, "__func__", None) is self._ref_fn
            r = fn(safe, ref=ref) if takes_ref else fn(safe)
            accepted = r is not False
            self.receipts.ack(ref, accepted)
            if accepted:
                p.arbiter.note_sent(safe)  # R17: HOLD 冻结目标 = 最后 (成功) 下发目标
                for sh in p.shapers:  # SentAware (policy/shapers_builtin.py): 上一拍实际下发 = 旧 _prev_action
                    if hasattr(sh, "on_sent"):
                        sh.on_sent(safe)
                p.watchdog.feed()
        else:
            self.receipts.skipped(reason="fault_mode" if st.mode is SafetyMode.FAULT else "no_safe_output", **ctx)
        p.watchdog.check()
        # 6. 记录 / 渲染
        a = snap.arm.value
        src = p.arbiter.active_source
        rec = TickRecord(
            tick=tick, t=t_start, state_q=np.asarray(a.q), state_grip=a.gripper,
            model_action=sample.model_action, target_q=np.asarray(sample.target.q),
            target_grip=sample.target.gripper, safe_q=np.full(7, np.nan) if safe is None else np.asarray(safe.q),
            safe_grip=None if safe is None else safe.gripper,
            source="starved" if getattr(p.arbiter, "starved_tick", None) == tick else sample.source.value,
            chunk_id=sample.step.chunk_id if sample.step is not None else -1,
            chunk_index=sample.step.index if sample.step is not None else -1,
            infer_ms=self._infer_ms(src, tick), loop_dt=loop_dt,
            safety_mode=st.mode.value, safety_changes=list(changes))
        rec.stamps, rec.seqs = snapshot_stamps(snap)  # 每流估计采集时刻 + 相机帧 seq (eval.align)
        if getattr(p.hub, "leader", None) is not None:  # Plan 3 T6: 主臂读数进遥测 (extra_leader_q / extra_leader_grip)
            rec.extra = _leader_extra(getattr(snap, "leader", None))
        pol_extra = getattr((getattr(p.arbiter, "sources", None) or {}).get(Source.POLICY), "tick_extra", None)  # 只有 StepRateAdapter 有
        if pol_extra is not None:
            rec.extra = {**rec.extra, **pol_extra(tick)}
        mot_extra = getattr(p.motion, "tick_extra", None)  # 只有 streaming_js 有: 实际下发命令 + 平滑计数
        if mot_extra is not None:
            rec.extra = {**rec.extra, **mot_extra()}
        if self.record is not None:
            self.record.log_tick(rec)
        if self.viz is not None:
            try:
                self.viz.render(snap, rec)
            except Exception as e:  # 旧代码: viz 异常只打印, 不中断控制
                self._emit(tick, "viz_error", {"error": repr(e)})
        self._note_mode()
        self._last_mode = st.mode

    def _video_due(self, t_start: float) -> bool:
        """本拍写不写录像帧: 默认每拍写; 解耦时只在 1/action_hz 网格 (core.clock.grid_due, 用拍起点 t_start =
        telemetry t 列) 上写 —— flywheel.export 按同一规则在 t 列上重采样, 选中的正是这些拍。缺图的拍不推进网格。"""
        if self.video_period is None:
            return True
        due, nxt = grid_due(self._video_next, t_start, self.video_period)
        if due:
            self._video_next = nxt
        return due

    @staticmethod
    def _infer_ms(src, tick: int) -> float:
        """本拍推理耗时; 本拍没调用活动来源 (HOLD/FAULT 拍) 记 0, 不沿用上一次的陈旧值。"""
        if getattr(src, "last_tick", tick) != tick:
            return 0.0
        return float(getattr(src, "last_infer_ms", 0.0))

    def run(self, max_steps: int | None = None) -> str:
        if max_steps is None:
            max_steps = self.profile.control.max_steps
        p = self.parts
        status, error = "ok", None
        p.motion.start()
        p.watchdog.reset()
        for sh in p.shapers:
            sh.reset()
        self._last_mode = p.safety_state.mode
        self.worst_mode = p.safety_state.mode
        try:
            tick = 0
            prev_start = None
            next_tick = self.clock.now()
            while True:
                t_start = self.clock.now()
                loop_dt = self.dt if prev_start is None else t_start - prev_start
                prev_start = t_start
                self._tick(tick, loop_dt, t_start)
                tick += 1
                if max_steps and tick >= max_steps:  # = 旧 `if args.max_steps and step >= max_steps`
                    break
                if self._stop_requested:  # Plan 3 T6: 采集 esc
                    break
                # 7. 定拍 (= 旧 client_b: 超时则 next_tick = now)
                next_tick += self.dt
                if next_tick - self.clock.now() > 0:
                    self.clock.sleep_until(next_tick)
                else:
                    next_tick = self.clock.now()
            status = self._end_status()
        except KeyboardInterrupt:
            status = "interrupted"
        except BaseException as e:
            status, error = "error", repr(e)
            raise
        finally:
            try:
                p.motion.stop()
            finally:
                if self.record is not None:
                    self.record.close(status, error, extra={
                        "final_safety_mode": p.safety_state.mode.value,
                        "worst_safety_mode": self.worst_mode.value})
        return status

    def _end_status(self) -> str:
        """R16: 进过 FAULT -> fault; 结束在 HOLD -> hold; 否则 ok。"""
        self._note_mode()
        if self.worst_mode is SafetyMode.FAULT:
            return "fault"
        if self.parts.safety_state.mode is SafetyMode.HOLD:
            return "hold"
        return "ok"


def _leader_extra(leader) -> dict:
    """主臂读数 -> TickRecord.extra (读不到 -> NaN, 保证列存在且逐拍对齐)。"""
    if leader is None:
        return {"leader_q": np.full(7, np.nan), "leader_grip": float("nan")}
    a = leader.value
    return {"leader_q": np.asarray(a.q, np.float64).copy(),
            "leader_grip": float("nan") if a.gripper is None else float(a.gripper)}

"""执行回执 (D30/D34/D35, 2026-11-12): 只追加的冻结事件流 + 块统计 + 到位判定 (纯函数, 离线可测)。

对标: ros2_control FollowJointTrajectory 的 goal accepted / feedback / result 分离; 事件溯源 (append-only log,
      消费者按引用聚合); YAM rlinf_env._check_measured_transition (到位 / 跟踪判定放在执行器之外)。
差异: 控制线程 (loop 30 Hz) 和发送线程 (streaming 200 Hz) 只往日志里追加事件, 不回调任何外部代码;
      消费者 (RPent env_server) 在自己的线程里按 seq 轮询 since(), 再用 account_chunk / ReachTracker 下结论。

事件 kind (入队 != 已执行):
  submit      loop 在 motion.set_target 之前追加 (先占 seq, 后端的 written 才有处可指); ref_seq = 自己的 seq
  accepted /  set_target 返回后 loop 追加。返回 False = rejected; 旧后端返回 None 记 accepted (保持旧行为)
  rejected
  written     后端追加, 每个 submit 每个 part (arm / gripper) 至多一条:
                movej          = 同步 SDK 调用无异常返回。pyAgxArm 无固件 ack: 只代表帧已发出, 不代表固件已收
                streaming / mit = 发送线程第一次发出 "段终点、且没被限速截断" 的值; gripper = 这个目标的 gripper.write 成功
  superseded  后端追加: arm 段终点写到之前被下一个目标顶掉。streaming 下是常态 (段长 = 控制周期, 下一个目标
              差不多同时到), 不是失败。带 residual_rad (顶掉那一刻最后实际发出的 q 与段终点之差的 inf 范数) 和
              clamped (这一段是否被限速截过), 用来区分 "轨迹在流动" 和 "限速追不上"
  skipped     没提交 (FAULT / 安全链无输出), 带 reason
measured-reached 不是事件: submit / skipped 都带本拍写之前的实测 (measured_q_before_write), 消费者据此判定。
没实现 bind_receipts 的后端 (测试替身 / 外部实现) 没有 written / superseded: 一律按 "未写" 保守处理, 不推断。
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from realstack.core.clock import Clock

KINDS = ("submit", "accepted", "rejected", "written", "superseded", "skipped")
PARTS = ("arm", "gripper")
DEFAULT_MAXLEN = 8192   # 每拍最多 ~5 条 (submit + ack + 2 written + superseded) -> 30 Hz 下约 55 s
_CTX_KEEP = 4096        # 留多少个 submit 的上下文 (供后端事件复制 tick / source / chunk)
_NO_CTX = (-1, "unknown", -1, -1)


def _vec(x) -> tuple[float, ...] | None:
    return None if x is None else tuple(float(v) for v in np.asarray(x, dtype=np.float64).ravel())


def _num(x) -> float | None:
    return None if x is None else float(x)


@dataclass(frozen=True)
class ReceiptEvent:
    seq: int
    kind: str
    t: float                 # 主机单调时钟 (= loop 注入的那个 clock)
    ref_seq: int             # submit / skipped: = seq; 其余: 指向原 submit
    tick: int
    source: str              # policy / hold / teleop / ... (= Source.value)
    chunk_id: int            # -1 = 不属于任何块
    chunk_index: int
    part: str | None = None  # written / superseded: arm | gripper
    mode: str | None = None  # submit / skipped: 本拍安全模式
    target_q: tuple[float, ...] | None = None          # submit: 安全链之后的目标 (rad)
    target_grip: float | None = None                    # submit: 夹爪目标 (m)
    safety_changes: tuple[str, ...] = ()
    measured_q_before_write: tuple[float, ...] | None = None  # submit / skipped: 本拍快照 (写之前)
    measured_grip_before_write: float | None = None
    measured_seq: int | None = None            # 这份臂读数自己的 seq (同一读数被多拍复用时相同 -> 消费者去重)
    measured_t_capture: float | None = None    # 这份臂读数的采集时刻 (不是事件追加时刻 t)
    # §10 第 2 步: 夹爪读数自己的接收时刻 (hub 门控开时 status["gripper"]["rx"] 为 proven 才有; 否则 None = 旧行为)
    measured_grip_t_rx: float | None = None
    residual_rad: float | None = None   # superseded(arm)
    clamped: bool | None = None         # superseded(arm)
    reason: str | None = None           # rejected / skipped


@dataclass(frozen=True)
class ReceiptBatch:
    events: tuple[ReceiptEvent, ...]
    next_seq: int        # 下次 since() 传这个
    gap: bool            # 请求区间里有事件已被挤出缓冲 -> 不能据此推断已执行 (D34 ②)
    dropped_total: int


class ReceiptLog:
    """线程安全的有界只追加日志。追加和读拷贝在同一把锁下 (D34 ①: 迭代 deque 时并发 append 会抛
    RuntimeError); 持锁极短, 不回调外部代码。"""

    def __init__(self, clock: Clock, maxlen: int = DEFAULT_MAXLEN):
        if int(maxlen) < 16:
            raise ValueError(f"ReceiptLog maxlen 太小: {maxlen}")
        self.clock = clock
        self._lock = threading.Lock()
        self._dq: deque[ReceiptEvent] = deque(maxlen=int(maxlen))
        self._seq = 0
        self.dropped = 0
        self._ctx: OrderedDict[int, tuple] = OrderedDict()

    # ---- 追加 ----
    def _append_locked(self, kind: str, t: float, ref_seq: int | None, ctx: tuple, **kw) -> ReceiptEvent:
        seq = self._seq
        self._seq += 1
        if len(self._dq) == self._dq.maxlen:
            self.dropped += 1
        ev = ReceiptEvent(seq=seq, kind=kind, t=float(t), ref_seq=seq if ref_seq is None else int(ref_seq),
                          tick=ctx[0], source=ctx[1], chunk_id=ctx[2], chunk_index=ctx[3], **kw)
        self._dq.append(ev)
        return ev

    @staticmethod
    def _measured(measured) -> dict:
        """measured = Stamped[ArmState] (loop 传 snap.arm: 带 seq / t_capture) 或裸 ArmState (只有 q / gripper)。"""
        if measured is None:
            return {}
        val = getattr(measured, "value", measured)
        seq, tc = getattr(measured, "seq", None), getattr(measured, "t_capture", None)
        status = getattr(val, "status", None)
        grip = status.get("gripper") if isinstance(status, dict) else None
        ev = grip.get("rx") if isinstance(grip, dict) else None
        grip_t = getattr(ev, "t_rx", None) if getattr(ev, "state", None) == "proven" else None
        return {"measured_q_before_write": _vec(getattr(val, "q", None)),
                "measured_grip_before_write": _num(getattr(val, "gripper", None)),
                "measured_seq": None if seq is None else int(seq), "measured_t_capture": _num(tc),
                "measured_grip_t_rx": _num(grip_t)}

    def submit(self, *, tick: int, source: str, chunk_id: int, chunk_index: int, mode: str, target,
               safety_changes: Iterable[str] = (), measured=None) -> int:
        ctx = (int(tick), str(source), int(chunk_id), int(chunk_index))
        kw = dict(mode=str(mode), target_q=_vec(target.q), target_grip=_num(target.gripper),
                  safety_changes=tuple(str(c) for c in safety_changes), **self._measured(measured))
        with self._lock:
            ev = self._append_locked("submit", self.clock.now(), None, ctx, **kw)
            self._ctx[ev.seq] = ctx
            while len(self._ctx) > _CTX_KEEP:
                self._ctx.popitem(last=False)
        return ev.seq

    def skipped(self, *, tick: int, source: str, chunk_id: int, chunk_index: int, mode: str, reason: str,
                measured=None) -> int:
        ctx = (int(tick), str(source), int(chunk_id), int(chunk_index))
        with self._lock:
            return self._append_locked("skipped", self.clock.now(), None, ctx, mode=str(mode), reason=str(reason),
                                       **self._measured(measured)).seq

    def _ref_event(self, kind: str, ref: int | None, t: float | None, **kw) -> None:
        if ref is None:
            return
        with self._lock:
            self._append_locked(kind, self.clock.now() if t is None else t, ref, self._ctx.get(int(ref), _NO_CTX), **kw)

    def ack(self, ref: int | None, accepted: bool, reason: str | None = None) -> None:
        self._ref_event("accepted" if accepted else "rejected", ref, None, reason=reason)

    def written(self, ref: int | None, part: str, t: float | None = None) -> None:
        self._ref_event("written", ref, t, part=_part(part))

    def superseded(self, ref: int | None, part: str, *, residual_rad: float | None = None,
                   clamped: bool | None = None, t: float | None = None) -> None:
        self._ref_event("superseded", ref, t, part=_part(part), residual_rad=_num(residual_rad),
                        clamped=None if clamped is None else bool(clamped))

    # ---- 读 ----
    def latest(self) -> ReceiptEvent | None:
        with self._lock:
            return self._dq[-1] if self._dq else None

    def next_seq(self) -> int:
        """下一条事件将得到的 seq (提交块之前记下它, 不必拷贝整个缓冲)。"""
        with self._lock:
            return self._seq

    def since(self, seq: int = 0) -> ReceiptBatch:
        """从尾部反向扫到 seq 为止 (8f 评审 P3: 消费者每拍轮询时只拷新事件, 不在锁内遍历整个缓冲)。"""
        seq = int(seq)
        with self._lock:
            oldest = self._dq[0].seq if self._dq else self._seq
            out = []
            for e in reversed(self._dq):
                if e.seq < seq:
                    break
                out.append(e)
            out.reverse()
            return ReceiptBatch(events=tuple(out), next_seq=self._seq, gap=seq < oldest, dropped_total=self.dropped)


def _part(part: str) -> str:
    if part not in PARTS:
        raise ValueError(f"part 必须是 {PARTS}, 得到 {part!r}")
    return part


# ---------------------------------------------------------------- 块统计 (消费者侧, 纯函数)
@dataclass(frozen=True)
class ChunkAccount:
    chunk_id: int
    n_submitted: int        # source=policy 且 chunk_id=本块 的 submit (D34 ③: HOLD 冻结目标不计入)
    n_accepted: int
    n_rejected: int
    n_written: int          # arm written
    n_superseded: int       # arm superseded (streaming 常态, 不是失败)
    n_unresolved: int       # 既没 written 也没 superseded 的 submit
    n_unresolved_mid: int   # 其中不是最后一条、且后一条已 ack 的 (后一条的 set_target 已返回, 它的终态早该追加了
                            # -> 真问题)。后一条还没 ack 时不算: streaming 的 superseded 是在后一条 set_target 里才追加的
    n_unacked_mid: int      # 不是最后一条、却没有 accepted / rejected 的 submit (loop 每拍先 ack 再进下一拍 -> 真问题)
    last_acked: bool        # 最后一条 submit 已有 accepted / rejected (movej 会先追加 written 再 ack: 没 ack 不放行)
    n_grip_written: int
    n_skipped: int
    indices: tuple[int, ...]  # 本块 submit / skipped 的 chunk_index (按 seq)
    interleaved: bool       # 本块第一条和最后一条之间夹了别的来源 / 别的块的 submit (被干预打断过)
    foreign_after: bool     # 本块最后一条之后出现了别的来源 / 别的块的 submit
    last_ref: int | None    # 块最后一个 POLICY submit 的 seq
    last_state: str         # 最后一个目标的臂: delivered / open (还在等终态) / broken (接替链断了) / none
    t_arm_delivered: float | None   # 最后一个目标臂那一半 delivered 的那条 written 的时刻
    t_grip_delivered: float | None  # 夹爪那一半 (不要求夹爪 = None)
    t_delivered: float | None  # 臂与所需夹爪**都**写完的较晚时刻 = 到位判定起点 (D34 ⑥; Codex 11-13); 没都写完 = None
    grip_required: bool     # 最后一个目标带夹爪目标
    grip_state: str         # 同 last_state, 夹爪那一半 (不要求夹爪 = "n/a")
    grip_prior: str         # 本块夹爪命令相对之前: changed / same / unknown (前面没有任何夹爪命令记录) / n/a
    grip_before_change: float | None  # ReachTracker.grip_before: changed = 最后一次改命令那拍写之前的读数;
                                      # unknown = 本块第一条夹爪命令写之前的读数 (保守: 也要求先动过); same = None
    max_residual_rad: float | None
    any_clamped: bool
    seq_range: tuple[int, int] | None

    @property
    def last_delivered(self) -> bool:
        return self.last_state == "delivered"

    @property
    def last_grip_delivered(self) -> bool:
        return self.grip_state == "delivered"


def _delivery(evs, subs_after, last, has, part: str, key):
    """last 的 part 下发状态 (D35 b): delivered = 自己 written, 或被 key 相同的后续 submit 接替且后者 written;
    open = 还没有终态 (还在写出窗口 / 接替目标还没写到); broken = 接替链上出现 key 不同的目标 (再也写不到了)。
    返回 (state, delivered 那条 written 的时刻)。"""
    def t_written(ref):
        return next((e.t for e in evs if e.kind == "written" and e.part == part and e.ref_seq == ref), None)

    if has(last.seq, "written", part):
        return "delivered", t_written(last.seq)
    if not has(last.seq, "superseded", part):
        return "open", None
    for e in subs_after:
        if key(e) != key(last):
            return "broken", None
        if has(e.seq, "written", part):
            return "delivered", t_written(e.seq)
        if not has(e.seq, "superseded", part):
            return "open", None
    return "open", None


def account_chunk(events: Iterable[ReceiptEvent], chunk_id: int, *, grip_change_tol_m: float = 0.002,
                  prior_grip_target: float | None = None) -> ChunkAccount:
    """prior_grip_target (r5, 8f #30 建议): 消费者显式传入**上一块最后一条已下发的夹爪目标** (m), 作为"之前的命令",
    不靠事件历史 (消费者每块清空事件时, 历史里看不到上一条命令 -> 抬起阶段被误判 grip_not_moving)。None = 不知道
    (只应在进程刚启动时出现), 退回旧逻辑: 从 events 里找, 找不到 -> grip_prior="unknown" 保守处理。"""
    if prior_grip_target is not None and not math.isfinite(float(prior_grip_target)):
        raise ValueError(f"account_chunk: prior_grip_target 必须有限, 得到 {prior_grip_target!r}")
    evs = sorted(events, key=lambda e: e.seq)
    cid = int(chunk_id)

    def own(e):
        return e.source == "policy" and e.chunk_id == cid

    subs = [e for e in evs if e.kind == "submit" and own(e)]
    skipped = [e for e in evs if e.kind == "skipped" and own(e)]
    both = sorted(subs + skipped, key=lambda e: e.seq)
    refs = {e.seq for e in subs}
    by_ref: dict[int, set[tuple[str, str | None]]] = {}
    res, clamped = [], False
    for e in evs:
        if e.kind in ("accepted", "rejected", "written", "superseded"):
            by_ref.setdefault(e.ref_seq, set()).add((e.kind, e.part))
            if e.kind == "superseded" and e.part == "arm" and e.ref_seq in refs:
                if e.residual_rad is not None:
                    res.append(e.residual_rad)
                clamped = clamped or bool(e.clamped)

    def has(ref, kind, part=None):
        return (kind, part) in by_ref.get(ref, set())

    def resolved(ref):
        return has(ref, "written", "arm") or has(ref, "superseded", "arm")

    n_written = sum(has(r, "written", "arm") for r in refs)
    n_sup = sum(has(r, "superseded", "arm") and not has(r, "written", "arm") for r in refs)
    last = subs[-1] if subs else None
    foreign = [e for e in evs if e.kind in ("submit", "skipped") and not own(e)]
    first_seq, last_seq = (both[0].seq, both[-1].seq) if both else (None, None)
    interleaved = bool(both) and any(first_seq < e.seq < last_seq for e in foreign)
    foreign_after = bool(both) and any(e.seq > last_seq for e in foreign)

    def acked(ref):
        return has(ref, "accepted") or has(ref, "rejected")

    arm_state, t_arm, grip_req, grip_state, t_grip = "none", None, False, "n/a", None
    grip_prior, grip_before = "n/a", None
    if last is not None:
        after = [e for e in evs if e.kind == "submit" and e.seq > last.seq]
        arm_state, t_arm = _delivery(evs, after, last, has, "arm", lambda e: e.target_q)
        grip_req = last.target_grip is not None
        if grip_req:
            grip_state, t_grip = _delivery(evs, [e for e in after if e.target_grip is not None], last, has, "gripper",
                                           lambda e: e.target_grip)
            # 8f 评审 P2 + Codex 11-13: blocked 要有 "先动过" 的证据。起点 = 本块最后一次改夹爪命令那拍写之前的读数;
            # 前面没有任何夹爪命令记录 (如首块, monitor 从提交前的 cursor 开始) -> 不知道是不是持握, 保守按 "改了"
            # 处理, 起点 = 本块第一条夹爪命令写之前的读数。只有明确知道上一条命令相同才按持握 (不要求先动过)。
            prev = None if prior_grip_target is None else float(prior_grip_target)
            grip_prior = "same"
            for e in evs:
                if e.kind != "submit" or e.seq > last.seq or e.target_grip is None:
                    continue
                if own(e):
                    if prev is None:
                        grip_prior, grip_before = "unknown", e.measured_grip_before_write
                    elif abs(e.target_grip - prev) > grip_change_tol_m:
                        grip_prior, grip_before = "changed", e.measured_grip_before_write
                prev = e.target_grip
    t_del = None
    if arm_state == "delivered" and (not grip_req or grip_state == "delivered"):
        t_del = t_arm if t_grip is None else max(t_arm, t_grip)
    return ChunkAccount(
        chunk_id=cid, n_submitted=len(subs),
        n_accepted=sum(has(r, "accepted") for r in refs), n_rejected=sum(has(r, "rejected") for r in refs),
        n_written=n_written, n_superseded=n_sup, n_unresolved=sum(not resolved(r) for r in refs),
        n_unresolved_mid=sum(not resolved(a.seq) and acked(b.seq) for a, b in zip(subs, subs[1:])),
        n_unacked_mid=sum(not acked(e.seq) for e in subs[:-1]), last_acked=bool(subs) and acked(subs[-1].seq),
        n_grip_written=sum(has(r, "written", "gripper") for r in refs), n_skipped=len(skipped),
        indices=tuple(e.chunk_index for e in both), interleaved=interleaved, foreign_after=foreign_after,
        last_ref=None if last is None else last.seq, last_state=arm_state,
        t_arm_delivered=t_arm, t_grip_delivered=t_grip, t_delivered=t_del,
        grip_required=grip_req, grip_state=grip_state, grip_prior=grip_prior, grip_before_change=grip_before,
        max_residual_rad=max(res) if res else None, any_clamped=clamped,
        seq_range=(first_seq, last_seq) if both else None)


# ---------------------------------------------------------------- 到位判定 (消费者侧, 纯逻辑)
@dataclass(frozen=True)
class MeasuredSample:
    seq: int                 # 臂读数自己的 seq
    t_capture: float         # 臂读数采集时刻 (与 loop 同一个 clock)
    q: tuple[float, ...]
    grip: float | None
    grip_t: float | None = None  # 夹爪读数的接收时刻 (门控开时才有); ReachTracker 据此去重同一份夹爪读数


def measured_samples(events: Iterable[ReceiptEvent], after_t: float | None = None):
    """从回执里取臂实测样本: submit / skipped 都带本拍写之前的读数 (块结束后 HOLD 每拍照样有)。
    按臂读数 seq 去重 (同一读数被多拍复用只出一次); after_t: 只要 t_capture > after_t 的 (最后一条 written 之后)。"""
    seen = set()
    for e in sorted(events, key=lambda e: e.seq):
        if e.kind not in ("submit", "skipped") or e.measured_q_before_write is None:
            continue
        if e.measured_seq is None or e.measured_t_capture is None or e.measured_seq in seen:
            continue
        if after_t is not None and not e.measured_t_capture > after_t:
            continue
        seen.add(e.measured_seq)
        yield MeasuredSample(e.measured_seq, e.measured_t_capture, e.measured_q_before_write,
                             e.measured_grip_before_write, e.measured_grip_t_rx)


@dataclass(frozen=True)
class ReachParams:
    tol_q_rad: float = math.radians(1.0)   # 关节到位: 每关节 |q - q_tgt| <= tol
    consecutive: int = 2                   # 连续多少个 (不同 seq 的) 实测样本都在容差内
    grip_tol_m: float = 0.002
    stall_eps_m: float = 0.0003            # 夹爪堵转: 连续 stall_n 个样本相邻差都 < eps
    stall_n: int = 3
    t_reach_s: float = 1.0                 # 从最后一条 written 起算 (D34 ⑥)
    # 8f 评审 P2: 改了夹爪命令后, 要朝目标方向先动过 grip_min_motion_m 才可能判 blocked; 到 t_start 之后
    # grip_min_motion_s 还没动够 -> grip_not_moving (失败, 不算 blocked_contact)。暂定值, 夹爪响应延迟待上机测。
    grip_min_motion_m: float = 0.003
    grip_min_motion_s: float = 0.3

    def __post_init__(self):
        """r5 (Codex 11-13 ③): 拒绝 NaN / inf / 非正容差与时长 / 非整数或 <1 的计数, 免得错误配置让判定静默放行。
        注意: 成熟系统 (ros2 JTC) 常用 0 表示"不检查", 这里**不支持**这种写法 —— 0 一律拒绝。"""
        for name in ("tol_q_rad", "grip_tol_m", "stall_eps_m", "t_reach_s", "grip_min_motion_m", "grip_min_motion_s"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"ReachParams.{name} 必须是有限正数 (不支持 0=不检查), 得到 {v!r}")
        for name in ("consecutive", "stall_n"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
                raise ValueError(f"ReachParams.{name} 必须是 >=1 的整数, 得到 {v!r}")


def _finite_or_none(name: str, v) -> float | None:
    if v is None:
        return None
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"ReachTracker: {name} 必须有限, 得到 {v!r}")
    return f


class ReachTracker:
    """块执行完后判定到位。feed(seq, t_capture, q, grip) -> status: pending / reached / blocked_contact / not_reached;
    终态之后不再变。
    - 只收 seq 严格递增、t_capture > t_start (最后一条 written 之后)、q 为 7 维有限值、grip/t 有限的样本, 其余忽略
      (同一个观测被轮询多次不会被算成"连续到位")。
    - 先判超时 (t_capture - t_start > t_reach_s, 或 > t_deadline), 再判到位: 截止之后才到的样本不算成功。
    - 终态要求 **当前** 的臂 streak 仍 >= consecutive (臂短暂到位后又离开, 不报 reached)。
    - 夹爪 (D34 ⑤): reached / blocked_closing (想合合不上, 如夹着东西) / blocked_opening (想张张不开) / moving /
      not_moving / none, 都按当前样本算。blocked_* 只说明夹爪停住了, **不代表抓取成功**。
      grip_before (= ChunkAccount.grip_before_change) 不为 None 时 (本块改过夹爪命令), blocked 必须先朝目标方向动过
      grip_min_motion_m; 一直没动且 t_start 之后超过 grip_min_motion_s -> not_moving -> 整块 not_reached。
      None (本块没改命令, 如一直夹着) -> 停着就是 blocked (正常持握)。
    - 夹爪接收证据 (r5, 可选): feed(..., grip_t=夹爪读数自己的接收时刻 RxEvidence("gripper").t_rx)。给了的话, 只有
      grip_t 比上一份新、且晚于 t_start 的夹爪读数才进夹爪判定; 同一份夹爪读数被反复带上来 (夹爪帧停更) 不会被
      当成"相邻差为 0" 的堵转证据。不给 = 旧行为。
    - 构造参数校验 (r5 ③): target_q 7 维有限; target_grip / t_start / t_deadline / grip_before 有限 (或 None);
      params 必须是 ReachParams (其自身已校验)。"""

    def __init__(self, target_q, target_grip: float | None, t_start: float, params: ReachParams = ReachParams(),
                 t_deadline: float | None = None, grip_before: float | None = None):
        self.q_tgt = np.asarray(target_q, dtype=np.float64)
        if self.q_tgt.shape != (7,) or not np.all(np.isfinite(self.q_tgt)):
            raise ValueError(f"ReachTracker target_q 非法: {target_q!r}")
        if not isinstance(params, ReachParams):
            raise TypeError(f"ReachTracker params 必须是 ReachParams, 得到 {type(params).__name__}")
        self.g_tgt = _finite_or_none("target_grip", target_grip)
        self.g_before = _finite_or_none("grip_before", grip_before)
        self.t_start = _finite_or_none("t_start", t_start)
        if self.t_start is None:
            raise ValueError("ReachTracker: t_start 不能为 None")
        self.p = params
        self.t_deadline = _finite_or_none("t_deadline", t_deadline)
        self._last_grip_t: float | None = None
        self._streak = 0
        self._last_seq: int | None = None
        self._grips: deque[float] = deque(maxlen=params.stall_n + 1)
        self.arm_status = "moving"
        self.grip_status = "none" if self.g_tgt is None else "moving"
        self.max_err_rad: float | None = None
        self.n_used = 0
        self.n_ignored = 0
        self.status = "pending"

    def _valid(self, seq, t, q, grip) -> bool:
        if self._last_seq is not None and not seq > self._last_seq:
            return False
        if not (np.isfinite(t) and t > self.t_start) or q.shape != (7,) or not np.all(np.isfinite(q)):
            return False
        return grip is None or bool(np.isfinite(grip))

    def _grip(self, t: float, g: float) -> str:
        self._grips.append(g)
        d = g - self.g_tgt
        if abs(d) <= self.p.grip_tol_m:
            return "reached"
        stalled = len(self._grips) > self.p.stall_n and float(np.max(np.abs(np.diff(self._grips)))) < self.p.stall_eps_m
        if not stalled:
            return "moving"
        if self.g_before is not None:
            progress = (self.g_before - g) * float(np.sign(self.g_before - self.g_tgt))
            if progress < self.p.grip_min_motion_m:  # 改了命令却一直没朝目标动过: 不是被挡, 是没动 (或还没起步)
                return "not_moving" if t - self.t_start > self.p.grip_min_motion_s else "moving"
        return "blocked_closing" if d > 0 else "blocked_opening"

    def feed(self, seq: int, t_capture: float, q, grip: float | None, grip_t: float | None = None) -> str:
        if self.status != "pending":
            return self.status
        q = np.asarray(q, dtype=np.float64)
        t = float(t_capture)
        if not self._valid(int(seq), t, q, grip) or (grip_t is not None and not math.isfinite(float(grip_t))):
            self.n_ignored += 1
            return self.status
        self._last_seq = int(seq)
        self.n_used += 1
        if t - self.t_start > self.p.t_reach_s or (self.t_deadline is not None and t > self.t_deadline):
            self.status = "not_reached"
            return self.status
        err = float(np.max(np.abs(q - self.q_tgt)))
        self.max_err_rad = err if self.max_err_rad is None else max(self.max_err_rad, err)
        self._streak = self._streak + 1 if err <= self.p.tol_q_rad else 0
        self.arm_status = "reached" if self._streak >= self.p.consecutive else "moving"
        if self.g_tgt is not None:
            if grip is None:
                self.grip_status = "moving"
            elif grip_t is not None and (grip_t <= self.t_start
                                         or (self._last_grip_t is not None and grip_t <= self._last_grip_t)):
                pass  # 夹爪读数没有新的接收证据 (或采于写完之前): 不进夹爪判定, grip_status 保持上一次结论
            else:
                if grip_t is not None:
                    self._last_grip_t = float(grip_t)
                self.grip_status = self._grip(t, float(grip))
        if self.grip_status == "not_moving":
            self.status = "not_reached"
        elif self.arm_status == "reached" and self.grip_status != "moving":
            self.status = "reached" if self.grip_status in ("reached", "none") else "blocked_contact"
        return self.status


@dataclass(frozen=True)
class StepResult:
    chunk_id: int
    n_steps_expected: int
    account: ChunkAccount
    reach: str              # reached / blocked_contact / not_reached / pending
    arm_status: str
    grip_status: str
    max_track_err_rad: float | None
    stop_reason: str | None
    done: bool              # True = 结论已定, 停止轮询 (只有 reach in (reached, blocked_contact) 才允许提交下一块)
    waiting_for: str | None = None  # 未定时在等什么: awaiting_submit / awaiting_delivery / awaiting_reach


def step_result(account: ChunkAccount, n_steps_expected: int, tracker: ReachTracker | None, *,
                gap: bool = False, now: float | None = None, execution_deadline: float | None = None) -> StepResult:
    """块统计 + 到位判定 -> StepResult。边执行边轮询也可以调 (8f 评审 P0): 还在执行 = 未定 (done=False),
    不会被判失败; 超过 execution_deadline 仍未定 -> not_reached / execution_timeout。按顺序第一条命中:
     1. 回执有缺口 (dropped / seq 断档)              -> 定 pending      / receipts_dropped (D34 ②: 不得提交下一块)
     2. chunk_index 重复或越界 [0, n)                -> 定 not_reached  / chunk_index_mismatch
     3. 有 rejected                                  -> 定 not_reached  / write_rejected
     4. 有 skipped                                   -> 定 not_reached  / steps_not_executed
     5. 块没完成时被别的来源 / 别的块插队 (干预)     -> 定 not_reached  / preempted
     6. index 不是 0..k-1 的前缀                      -> 定 not_reached  / chunk_index_mismatch
     7. 中间的目标没有终态 (且后一条已 ack) / 没 ack -> 定 not_reached  / steps_not_executed
     8. k < n (还没提交完)                           -> 未定 awaiting_submit
     8b. 最后一条还没 ack                            -> 未定 awaiting_acceptance
     9. 最后一个目标: 臂 open -> 未定 awaiting_delivery; broken -> 定 not_reached / last_target_not_written
    10. 要求夹爪: 同上, broken -> 定 not_reached / last_gripper_not_written
    11. 还没有到位结论                               -> 未定 awaiting_reach
    12. 到位判定终态: reached / blocked_contact; not_reached -> grip_not_moving 或 reach_timeout
    """
    a, n = account, int(n_steps_expected)
    arm = tracker.arm_status if tracker else "unknown"
    grip = tracker.grip_status if tracker else "unknown"
    err = tracker.max_err_rad if tracker else None

    def done(reach, reason):
        return StepResult(a.chunk_id, n, a, reach, arm, grip, err, reason, True)

    def wait(what):
        if now is not None and execution_deadline is not None and now > execution_deadline:
            return StepResult(a.chunk_id, n, a, "not_reached", arm, grip, err, "execution_timeout", True, what)
        return StepResult(a.chunk_id, n, a, "pending", arm, grip, err, None, False, what)

    idx = list(a.indices)
    if gap:
        return done("pending", "receipts_dropped")
    if len(set(idx)) != len(idx) or any(i < 0 or i >= n for i in idx):
        return done("not_reached", "chunk_index_mismatch")
    if a.n_rejected:
        return done("not_reached", "write_rejected")
    if a.n_skipped:
        return done("not_reached", "steps_not_executed")
    if a.interleaved or (len(idx) < n and a.foreign_after):
        return done("not_reached", "preempted")
    if idx != list(range(len(idx))):
        return done("not_reached", "chunk_index_mismatch")
    if a.n_unresolved_mid or a.n_unacked_mid:
        return done("not_reached", "steps_not_executed")
    if len(idx) < n:
        return wait("awaiting_submit")
    if not a.last_acked:  # Codex 11-13: movej 先追加 written 再 ack; 没 ack 之前不知道后端是否收下
        return wait("awaiting_acceptance")
    if a.last_state == "broken":
        return done("not_reached", "last_target_not_written")
    if a.last_state != "delivered":
        return wait("awaiting_delivery")
    if a.grip_required and a.grip_state == "broken":
        return done("not_reached", "last_gripper_not_written")
    if a.grip_required and a.grip_state != "delivered":
        return wait("awaiting_delivery")
    if tracker is None or tracker.status == "pending":
        return wait("awaiting_reach")
    if tracker.status == "not_reached":
        return done("not_reached", "grip_not_moving" if tracker.grip_status == "not_moving" else "reach_timeout")
    return done(tracker.status, None)


class ChunkWatcher:
    """chunk_step 消费端参考实现 (交付说明里的伪代码就是它; 测试按它边执行边轮询)。每次轮询喂一个 ReceiptBatch:

        w = ChunkWatcher(chunk_id, n_steps, execution_deadline=t0 + budget_s)
        cur = loop.receipts_next_seq()          # 提交块之前记下
        submit_chunk_to_P1_source(...)
        while True:
            b = loop.receipts_since(cur); cur = b.next_seq
            res = w.update(b, now=clock.now())
            if res.done:
                break                            # 只有 res.reach in (reached, blocked_contact) 才提交下一块
            wait(~1 control tick)
    """

    def __init__(self, chunk_id: int, n_steps: int, params: ReachParams = ReachParams(),
                 execution_deadline: float | None = None, prior_grip_target: float | None = None):
        self.chunk_id, self.n = int(chunk_id), int(n_steps)
        self.params = params
        self.deadline = execution_deadline
        self.prior_grip_target = prior_grip_target  # r5: 上一块最后一条已下发的夹爪目标, 见 account_chunk
        self.events: list[ReceiptEvent] = []
        self._seen = -1
        self.gap = False
        self.tracker: ReachTracker | None = None
        self.result: StepResult | None = None

    def update(self, batch: ReceiptBatch, now: float | None = None) -> StepResult:
        if self.result is not None and self.result.done:
            return self.result
        self.gap = self.gap or batch.gap
        new = [e for e in batch.events if e.seq > self._seen]
        if new:
            self.events.extend(new)
            self._seen = new[-1].seq
        acc = account_chunk(self.events, self.chunk_id, prior_grip_target=self.prior_grip_target)
        complete = len(acc.indices) >= self.n  # 必须整块都提交完才建 tracker ("最后一条" 才是真的最后一条)
        if self.tracker is None and complete and acc.last_acked and acc.t_delivered is not None:
            last = next(e for e in self.events if e.seq == acc.last_ref)
            self.tracker = ReachTracker(last.target_q, last.target_grip, acc.t_delivered, self.params,
                                        t_deadline=self.deadline, grip_before=acc.grip_before_change)
        if self.tracker is not None:
            for s in measured_samples(self.events, after_t=self.tracker.t_start):  # 重复 seq 由 tracker 忽略
                self.tracker.feed(s.seq, s.t_capture, s.q, s.grip, grip_t=s.grip_t)
        self.result = step_result(acc, self.n, self.tracker, gap=self.gap, now=now,
                                  execution_deadline=self.deadline)
        return self.result


# ---------------------------------------------------------------- 实测跟踪误差 (a7 评审 #1 / Codex 11-13; 对标 YAM _check_measured_transition)
@dataclass(frozen=True)
class TrackingSample:
    seq: int                      # 臂读数自己的 seq
    t_capture: float              # 臂读数采集时刻
    reference_ref: int            # 参考目标的 submit seq
    reference_t: float            # 参考目标臂终态事件 (written / superseded) 的时刻, < t_capture
    reference_kind: str           # written / superseded
    reference_residual_rad: float | None  # superseded: 顶掉那一刻最后实际发出的 q 离参考目标多远 (streaming ~0.1-0.2°)
    error_rad: tuple[float, ...]  # 逐关节 q_meas - q_ref
    max_error_rad: float


def tracking_errors(events: Iterable[ReceiptEvent], *, after_seq: int = -1,
                    max_age_s: float | None = None) -> list[TrackingSample]:
    """实测跟踪误差序列 (纯函数)。对每个**新**臂读数 (submit / skipped 带的写之前实测; 臂读数 seq 与 t_capture 都严格
    递增, 重复 / 回退的不算), 参考 = 采集时刻**之前**已经有臂终态的最新目标 (written; streaming 下块中间几乎都是
    superseded, 也算 —— 那一段已经在走, residual 一并给出)。**不拿本拍写之前的读数比本拍的新目标**。
    max_age_s: 事件追加时刻 - t_capture 超过它的读数 (hub 复用了旧读数) 不算; 给了 max_age_s 时, 采集时刻晚于事件
    时刻 (年龄 < 0 = 时钟域不一致) 的也不算 (与消费端 0 <= age <= max_age 同口径)。after_seq: 只看 seq 大于它的事件。
    找不到参考 (还没有任何目标写出 / 参考的 submit 已不在 events 里) 的读数跳过。"""
    evs = sorted(events, key=lambda e: e.seq)
    targets = {e.seq: e.target_q for e in evs if e.kind == "submit" and e.target_q is not None}
    terminals: list[ReceiptEvent] = []
    out: list[TrackingSample] = []
    last_seq, last_t = None, None
    for e in evs:
        if e.kind in ("written", "superseded") and e.part == "arm":
            terminals.append(e)
            continue
        if e.seq <= after_seq or e.kind not in ("submit", "skipped"):
            continue
        q, seq, tc = e.measured_q_before_write, e.measured_seq, e.measured_t_capture
        if q is None or seq is None or tc is None or not np.isfinite(tc):
            continue
        if (last_seq is not None and seq <= last_seq) or (last_t is not None and tc <= last_t):
            continue
        if max_age_s is not None and not (0.0 <= e.t - tc <= max_age_s):
            continue
        ref = next((r for r in reversed(terminals) if r.t < tc and r.ref_seq in targets), None)
        if ref is None:
            continue
        qm = np.asarray(q, dtype=np.float64)
        qr = np.asarray(targets[ref.ref_seq], dtype=np.float64)
        if qm.shape != (7,) or qr.shape != (7,) or not (np.all(np.isfinite(qm)) and np.all(np.isfinite(qr))):
            continue
        last_seq, last_t = seq, tc
        err = qm - qr
        out.append(TrackingSample(seq=int(seq), t_capture=float(tc), reference_ref=ref.ref_seq, reference_t=ref.t,
                                  reference_kind=ref.kind, reference_residual_rad=ref.residual_rad,
                                  error_rad=tuple(float(x) for x in err), max_error_rad=float(np.max(np.abs(err)))))
    return out


def tracking_gate(samples: Iterable[TrackingSample], max_error_rad: float = math.radians(10.0),
                  consecutive: int = 3) -> TrackingSample | None:
    """连续 consecutive 个 (不同臂读数的) 样本 max_error_rad 都超过阈值 -> 返回触发的那个样本, 否则 None。
    默认 10° / 连续 3 个 (Codex 11-13 暂定, 待上机核验; 正常运动的跟随滞后也会进这个量, 阈值不能太小)。"""
    if isinstance(max_error_rad, bool) or not (np.isfinite(max_error_rad) and max_error_rad > 0) \
            or isinstance(consecutive, bool) or not isinstance(consecutive, (int, np.integer)) or consecutive < 1:
        raise ValueError("tracking_gate: max_error_rad 必须为正有限值, consecutive 必须是 >=1 的整数")
    streak = 0
    for s in samples:
        streak = streak + 1 if s.max_error_rad > max_error_rad else 0
        if streak >= consecutive:
            return s
    return None

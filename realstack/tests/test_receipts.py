"""执行回执 (D30/D34/D35, 2026-11-12): ReceiptLog / loop 接线 / movej + streaming 后端 / 块统计 / 到位判定 /
IsolatedSource。D30 合入前必须验证的三点: HOLD/FAULT 不发待执行的 POLICY 目标、watchdog 照常喂、on_sent 时序不变。"""
from __future__ import annotations

import math
import random
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from realstack.control.receipts import (ChunkWatcher, ReachParams, ReachTracker, ReceiptBatch, ReceiptLog,
                                        account_chunk, measured_samples, step_result, tracking_errors, tracking_gate)
from realstack.control.streaming import StreamingJSBackend
from realstack.core.clock import FakeClock
from realstack.core.errors import SafetyFault
from realstack.core.types import JointTarget, Source
from realstack.hw.fake.arm import FakeGripper
from realstack.policy.isolated_source import IsolatedSource
from realstack.safety.state import SafetyMode
from realstack.tests.test_loop import H, ListLogger, ScriptedIntervention, _chunk, _make

DT = 1.0 / 30.0


def _t(v, g=None):
    return JointTarget(q=np.full(7, float(v)), gripper=g)


def _kinds(evs, ref):
    return [(e.kind, e.part) for e in evs if e.ref_seq == ref and e.seq != ref]


def _spy_feed(loop, out: list, tag=1):
    """只数第 5 步的 watchdog.feed (Watchdog.reset 内部也调 feed; run 开始时会 reset 一次, 不算)。"""
    wd = loop.parts.watchdog
    orig = wd.feed
    wd.reset = lambda: setattr(wd, "_last", wd.clock.now())
    wd.feed = lambda: (out.append(tag), orig())[1]


# ---------------------------------------------------------------- ReceiptLog
def test_log_submit_ack_written_chain_copies_context():
    log = ReceiptLog(FakeClock())
    ref = log.submit(tick=3, source="policy", chunk_id=7, chunk_index=2, mode="RUNNING", target=_t(0.1, 0.02),
                     safety_changes=["rate_limit:j2"], measured=SimpleNamespace(q=np.zeros(7), gripper=0.05))
    log.ack(ref, True)
    log.written(ref, "arm")
    log.superseded(ref, "gripper")
    b = log.since(0)
    assert [e.kind for e in b.events] == ["submit", "accepted", "written", "superseded"]
    assert all(e.ref_seq == ref and (e.tick, e.source, e.chunk_id, e.chunk_index) == (3, "policy", 7, 2)
               for e in b.events)
    s = b.events[0]
    assert s.target_q == (0.1,) * 7 and s.target_grip == pytest.approx(0.02)
    assert s.measured_q_before_write == (0.0,) * 7 and s.measured_grip_before_write == pytest.approx(0.05)
    assert s.safety_changes == ("rate_limit:j2",) and b.next_seq == 4 and not b.gap
    with pytest.raises(Exception):
        s.kind = "x"  # 冻结
    with pytest.raises(ValueError):
        log.written(ref, "elbow")


def test_log_overflow_sets_gap_and_dropped():
    log = ReceiptLog(FakeClock(), maxlen=16)
    for k in range(40):
        log.submit(tick=k, source="policy", chunk_id=0, chunk_index=k, mode="RUNNING", target=_t(0))
    assert log.dropped == 24
    b = log.since(0)
    assert b.gap and len(b.events) == 16 and b.events[0].seq == 24 and b.next_seq == 40
    b2 = log.since(30)
    assert not b2.gap and [e.seq for e in b2.events] == list(range(30, 40))
    assert not log.since(40).events and not log.since(40).gap


def test_log_concurrent_append_and_read_no_error():
    """D34 ①: 读拷贝和追加同一把锁 —— 迭代 deque 时并发 append 不会抛 RuntimeError。"""
    import time
    log = ReceiptLog(FakeClock(), maxlen=256)
    errors, stop = [], threading.Event()

    def writer():
        try:
            for k in range(3000):
                ref = log.submit(tick=k, source="policy", chunk_id=0, chunk_index=k % 8, mode="RUNNING", target=_t(0))
                log.written(ref, "arm")
        except Exception as e:  # pragma: no cover
            errors.append(e)
        finally:
            stop.set()

    def reader():
        cur = 0
        try:
            while not stop.is_set():
                b = log.since(cur)
                seqs = [e.seq for e in b.events]
                assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
                cur = b.next_seq
                time.sleep(0)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ths = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(2)]
    for th in ths:
        th.start()
    for th in ths:
        th.join(timeout=60)
    assert not any(th.is_alive() for th in ths)
    assert not errors and log.since(0).next_seq == 6000


# ---------------------------------------------------------------- loop 接线 (movej)
def _evs(loop):
    return loop.receipts_since(0).events


def test_loop_movej_every_tick_submit_accepted_written_in_order():
    loop, arm, client, rec = _make([_chunk()])
    loop.run(max_steps=8)
    evs = _evs(loop)
    subs = [e for e in evs if e.kind == "submit"]
    assert len(subs) == 8 and all(e.source == "policy" and e.chunk_id == 0 for e in subs)
    assert [e.chunk_index for e in subs] == list(range(8))
    for s in subs:  # submit 在 written 之前占 seq; movej 同步: written(arm, gripper) 再 accepted
        assert _kinds(evs, s.seq) == [("written", "arm"), ("written", "gripper"), ("accepted", None)]
        assert s.measured_q_before_write is not None and s.mode == "RUNNING"
    acc = account_chunk(evs, 0)
    assert (acc.n_submitted, acc.n_accepted, acc.n_written, acc.n_superseded, acc.n_unresolved) == (8, 8, 8, 0, 0)
    assert acc.last_delivered and acc.n_grip_written == 8
    assert loop.latest_receipt().seq == evs[-1].seq


def test_loop_on_sent_order_unchanged():
    """D30: 写成功后 write -> note_sent -> on_sent -> watchdog.feed, 每拍一次, 顺序不变。"""
    loop, arm, client, rec = _make([_chunk()])
    order = []
    p = loop.parts
    orig_move, orig_note = arm.move_j, p.arbiter.note_sent
    arm.move_j = lambda q: (order.append("write"), orig_move(q))[1]
    p.arbiter.note_sent = lambda t: (order.append("note_sent"), orig_note(t))[1]
    _spy_feed(loop, order, "feed")

    class SentSpy:
        def reset(self):
            pass

        def apply(self, sample, snap):
            return sample

        def on_sent(self, t):
            order.append("on_sent")

    p.shapers.append(SentSpy())
    loop.run(max_steps=3)
    assert order == ["write", "note_sent", "on_sent", "feed"] * 3


def test_loop_rejected_write_not_counted_watchdog_not_fed():
    loop, arm, client, rec = _make([_chunk()])
    feeds = []
    _spy_feed(loop, feeds)

    def boom(q):
        raise RuntimeError("can down")

    arm.move_j = boom
    loop.run(max_steps=2)
    evs = _evs(loop)
    for s in [e for e in evs if e.kind == "submit"]:
        ks = _kinds(evs, s.seq)
        assert ("rejected", None) in ks and ("written", "arm") not in ks
        assert ("written", "gripper") in ks  # 夹爪那一半确实写成功了: 如实记
    assert feeds == []
    acc = account_chunk(evs, 0)
    assert acc.n_rejected == 2 and acc.n_written == 0 and acc.n_unresolved == 2 and not acc.last_delivered


def test_loop_legacy_backend_returning_none_still_feeds_watchdog():
    loop, arm, client, rec = _make([_chunk()])
    sent, feeds = [], []

    class Legacy:  # 旧后端: 无 bind_receipts, set_target(t) 返回 None
        def start(self):
            pass

        def stop(self):
            pass

        def status(self):
            return {}

        def set_target(self, t):
            sent.append(t)

    loop.parts.motion = Legacy()
    _spy_feed(loop, feeds)
    loop.run(max_steps=4)
    evs = _evs(loop)
    assert len(sent) == 4 and len(feeds) == 4
    assert [e.kind for e in evs].count("accepted") == 4 and not [e for e in evs if e.kind == "written"]
    acc = account_chunk(evs, 0)
    assert acc.n_unresolved == 4 and not acc.last_delivered  # 没回执的后端: 不推断已写


def test_loop_hold_sends_frozen_target_not_policy():
    loop, arm, client, rec = _make([_chunk(5.0)], intervention=ScriptedIntervention({3: ["hold"]}))
    loop.run(max_steps=8)
    subs = [e for e in _evs(loop) if e.kind == "submit"]
    pol = [e for e in subs if e.source == "policy"]
    hold = [e for e in subs if e.tick >= 3]
    assert [e.tick for e in pol] == [0, 1, 2]
    assert hold and all(e.source == "hold" and e.mode == "HOLD" for e in hold)
    assert all(e.target_q == pol[-1].target_q for e in hold)  # 冻结目标 = 最后一次成功下发
    acc = account_chunk(_evs(loop), 0)
    assert acc.n_submitted == 3 and acc.last_delivered     # D34 ③: HOLD 冻结目标不计入本块


def test_loop_fault_writes_nothing_and_records_skipped():
    loop, arm, client, rec = _make([_chunk()])
    n0 = len([c for c in arm.commands if c[0] == "move_j"])
    loop.parts.safety_state.fault("test")
    loop.run(max_steps=3)
    evs = _evs(loop)
    assert not [e for e in evs if e.kind == "submit"]
    assert [e.reason for e in evs if e.kind == "skipped"] == ["fault_mode"] * 3
    assert len([c for c in arm.commands if c[0] == "move_j"]) == n0
    assert loop.parts.safety_state.mode is SafetyMode.FAULT


def test_loop_replaced_set_target_gets_no_ref():
    """set_target 被换成只收一个参数的函数 (测试替身 / 包装): loop 不传 ref, 也就没有 written (保守)。"""
    loop, arm, client, rec = _make([_chunk()])
    got = []
    loop.parts.motion.set_target = lambda t: got.append(t)
    loop.run(max_steps=2)
    assert len(got) == 2 and not [e for e in _evs(loop) if e.kind == "written"]


# ---------------------------------------------------------------- streaming 后端 (真 StreamingJSBackend + 抖动)
class _Faults:
    def __init__(self):
        self.fails = []

    def ok(self):
        pass

    def fail(self, detail=""):
        self.fails.append(detail)
        return len(self.fails)


def _streaming_run(targets, hold_ticks, *, max_speed=4.1887902047863905, rate_hz=200.0, jitter_s=0.002, seed=0,
                   grip=None, tail_s=0.5):
    """控制 30 Hz 推目标 (前 len(targets) 个 = 块 0 的 POLICY, 之后 hold_ticks 个 = 冻结最后目标的 HOLD),
    发送线程 rate_hz 定时 step; 两者都加 +-jitter_s 抖动, 按时间顺序交错执行。"""
    rng = random.Random(seed)
    clock = FakeClock()
    from realstack.hw.fake.arm import FakeArm
    arm = FakeArm(clock=clock)
    b = StreamingJSBackend(arm=arm, gripper=grip, gripper_force_n=5.0, write_faults=_Faults(), clock=clock,
                           rate_hz=rate_hz, stale_s=0.35, dt_control=DT, max_speed_rad_s=max_speed)
    log = ReceiptLog(clock)
    b.bind_receipts(log)
    b.seed(np.asarray(targets[0].q) - 0.01)  # 起点不等于第一个目标 (否则第一段一推就到终点)
    n = len(targets) + hold_ticks
    ctrl = [(k * DT + rng.uniform(-jitter_s, jitter_s), 0, k) for k in range(n)]
    t_end = (n - 1) * DT + tail_s
    send = [(j / rate_hz + rng.uniform(-jitter_s / 4, jitter_s / 4), 1, j) for j in range(int(t_end * rate_hz))]
    for t, kind, k in sorted(ctrl + send):
        clock._t = max(clock.now(), t)
        if kind == 0:
            pol = k < len(targets)
            tgt = targets[k] if pol else targets[-1]
            ref = log.submit(tick=k, source="policy" if pol else "hold", chunk_id=0 if pol else -1,
                             chunk_index=k if pol else -1, mode="RUNNING" if pol else "HOLD", target=tgt)
            log.ack(ref, b.set_target(tgt, ref=ref) is not False)
        else:
            b.step(clock.now())
    return log, b


def test_streaming_superseded_is_normal_and_last_target_delivered_via_hold():
    """D35 a/b/d: 30 Hz 控制 / 200 Hz 发送 + 抖动, 平滑轨迹不限速: 块中间每个目标都有终态 (written 或 superseded),
    superseded 残差 <= 一段的步长; 最后一个 POLICY 目标经同 target_q 的 HOLD 冻结目标 written 而判 delivered。"""
    targets = [_t(0.01 * k) for k in range(8)]
    ratios = []
    for seed in range(20):
        log, b = _streaming_run(targets, hold_ticks=6, seed=seed)
        evs = log.since(0).events
        acc = account_chunk(evs, 0)
        assert acc.n_unresolved == 0 and acc.n_written + acc.n_superseded == 8
        assert acc.last_delivered
        assert not acc.any_clamped and (acc.max_residual_rad is None or acc.max_residual_rad <= 0.0101)
        ratios.append(acc.n_superseded / 8)
        for e in evs:  # written(arm) 时发出的必须正是段终点
            if e.kind == "written" and e.part == "arm":
                sub = next(s for s in evs if s.seq == e.ref_seq)
                assert sub.kind == "submit"
    assert max(ratios) > 0.25  # superseded 是常态 (有抖动时大比例出现), 不是失败


def test_streaming_rate_limited_segments_flagged_clamped_with_large_residual():
    targets = [_t(0.05 * k) for k in range(8)]  # 0.05 rad/拍 = 1.5 rad/s > 限速 0.6 rad/s
    log, b = _streaming_run(targets, hold_ticks=30, max_speed=0.6, jitter_s=0.0)
    acc = account_chunk(log.since(0).events, 0)
    assert acc.any_clamped and acc.max_residual_rad > 0.03 and acc.n_written == 0 and acc.n_superseded == 8
    assert acc.last_delivered  # 30 拍 HOLD 之后终于追上了


def test_streaming_hold_too_short_last_target_not_delivered():
    targets = [_t(0.05 * k) for k in range(8)]
    log, b = _streaming_run(targets, hold_ticks=1, max_speed=0.6, jitter_s=0.0, tail_s=0.05)
    acc = account_chunk(log.since(0).events, 0)
    assert not acc.last_delivered and acc.last_state == "open"   # 还没追上: 未定, 到截止时间才判超时
    assert step_result(acc, 8, None, now=1.0, execution_deadline=2.0).waiting_for == "awaiting_delivery"
    res = step_result(acc, 8, None, now=3.0, execution_deadline=2.0)
    assert (res.reach, res.stop_reason, res.waiting_for) == ("not_reached", "execution_timeout", "awaiting_delivery")


def test_streaming_gripper_written_once_per_target_and_failure_not_written():
    clock = FakeClock()
    grip = FakeGripper(clock=clock)
    log, b = _streaming_run([_t(0.0, 0.03), _t(0.0, 0.02)], hold_ticks=0, grip=grip, jitter_s=0.0)
    evs = log.since(0).events
    assert len([e for e in evs if e.kind == "written" and e.part == "gripper"]) == 2

    class BadGrip:
        def write(self, w, f):
            raise RuntimeError("grip bus")

    log2, b2 = _streaming_run([_t(0.0, 0.03)], hold_ticks=0, grip=BadGrip(), jitter_s=0.0)
    assert not [e for e in log2.since(0).events if e.kind == "written" and e.part == "gripper"]


def test_streaming_set_target_false_when_thread_dead():
    clock = FakeClock()
    from realstack.hw.fake.arm import FakeArm
    b = StreamingJSBackend(arm=FakeArm(clock=clock), gripper=None, gripper_force_n=5.0, write_faults=_Faults(),
                           clock=clock, rate_hz=200.0, stale_s=0.35, dt_control=DT, max_speed_rad_s=4.19)
    assert b.set_target(_t(0.0)) is True     # 没 start: 不算死
    b._started = True                         # 模拟: 启动过但发送线程不在了
    assert b.set_target(_t(0.0)) is False


# ---------------------------------------------------------------- 块统计 / StepResult
def _chunk_log(n=4, *, grip=None, write_grip=True, skip_last=False, dup_index=False, other_chunk_after=True):
    log = ReceiptLog(FakeClock())
    for k in range(n):
        if skip_last and k == n - 1:
            log.skipped(tick=k, source="policy", chunk_id=1, chunk_index=k, mode="FAULT", reason="fault_mode")
            continue
        idx = 0 if (dup_index and k == n - 1) else k
        r = log.submit(tick=k, source="policy", chunk_id=1, chunk_index=idx, mode="RUNNING", target=_t(k, grip))
        log.ack(r, True)
        log.written(r, "arm")
        if grip is not None and write_grip:
            log.written(r, "gripper")
    if other_chunk_after:
        log.submit(tick=n, source="policy", chunk_id=2, chunk_index=0, mode="RUNNING", target=_t(9))  # 别的块
    return log


def _reached_tracker(q, g=None):
    tr = ReachTracker(np.full(7, float(q)), g, t_start=0.0)
    tr.feed(1, 0.1, np.full(7, float(q)), g)
    tr.feed(2, 0.2, np.full(7, float(q)), g)
    return tr


def test_account_filters_chunk_and_source():
    acc = account_chunk(_chunk_log().since(0).events, 1)
    assert (acc.n_submitted, acc.n_written, acc.n_skipped, acc.indices) == (4, 4, 0, (0, 1, 2, 3))
    assert acc.last_delivered and acc.t_delivered is not None and not acc.grip_required
    res = step_result(acc, 4, _reached_tracker(3))
    assert (res.reach, res.stop_reason, res.done) == ("reached", None, True)
    res = step_result(acc, 4, None)
    assert (res.reach, res.done, res.waiting_for) == ("pending", False, "awaiting_reach")


def test_step_result_gap_gives_pending_receipts_dropped_and_done():
    acc = account_chunk(_chunk_log().since(0).events, 1)
    res = step_result(acc, 4, _reached_tracker(3), gap=True)
    assert (res.reach, res.stop_reason, res.done) == ("pending", "receipts_dropped", True)


def test_step_result_index_mismatch_unexecuted_and_preempted():
    """Codex 早期评审 #3 + 8f P0: 重复 index 是终态; 块没完成时别的块开始了 = preempted; 只是没提交完 = 未定。"""
    acc = account_chunk(_chunk_log(dup_index=True).since(0).events, 1)
    assert step_result(acc, 4, _reached_tracker(3)).stop_reason == "chunk_index_mismatch"
    acc = account_chunk(_chunk_log().since(0).events, 1)
    res = step_result(acc, 5, _reached_tracker(3))          # 4/5 提交了, 之后别的块开始了
    assert (res.reach, res.stop_reason, res.done) == ("not_reached", "preempted", True)
    acc = account_chunk(_chunk_log(other_chunk_after=False).since(0).events, 1)
    res = step_result(acc, 5, None, now=1.0, execution_deadline=2.0)  # 4/5 提交了, 还在执行
    assert (res.reach, res.done, res.waiting_for) == ("pending", False, "awaiting_submit")
    res = step_result(acc, 5, None, now=2.5, execution_deadline=2.0)
    assert (res.reach, res.stop_reason, res.done, res.waiting_for) == \
        ("not_reached", "execution_timeout", True, "awaiting_submit")
    acc = account_chunk(_chunk_log(skip_last=True).since(0).events, 1)
    res = step_result(acc, 4, _reached_tracker(2))
    assert (res.reach, res.stop_reason) == ("not_reached", "steps_not_executed")
    log = ReceiptLog(FakeClock())
    for k in range(3):
        r = log.submit(tick=k, source="policy", chunk_id=0, chunk_index=k, mode="RUNNING", target=_t(k))
        log.ack(r, True)  # 没有 written / superseded = 未结案
    acc = account_chunk(log.since(0).events, 0)
    assert acc.n_unresolved == 3 and acc.n_unresolved_mid == 2
    assert step_result(acc, 3, None).stop_reason == "steps_not_executed"   # 中间的未结案 = 真问题
    log = ReceiptLog(FakeClock())
    for k in range(3):
        r = log.submit(tick=k, source="policy", chunk_id=0, chunk_index=k, mode="RUNNING", target=_t(k))
        log.ack(r, True)
        if k < 2:
            log.superseded(r, "arm", residual_rad=0.001, clamped=False)
    res = step_result(account_chunk(log.since(0).events, 0), 3, None)       # 只有最后一条还在写出窗口里
    assert (res.reach, res.done, res.waiting_for) == ("pending", False, "awaiting_delivery")


def test_step_result_requires_gripper_written_when_chunk_has_gripper():
    """Codex 早期评审 #4: 臂写成、夹爪没写成 -> 不能靠旧夹爪读数判完成 (还没写 = 未定, 超时 / 接替链断 = 失败)。"""
    acc = account_chunk(_chunk_log(grip=0.0, write_grip=False).since(0).events, 1)
    assert acc.grip_required and acc.grip_state == "open"
    res = step_result(acc, 4, _reached_tracker(3, 0.0), now=1.0, execution_deadline=2.0)
    assert (res.reach, res.done, res.waiting_for) == ("pending", False, "awaiting_delivery")
    res = step_result(acc, 4, _reached_tracker(3, 0.0), now=3.0, execution_deadline=2.0)
    assert (res.reach, res.stop_reason) == ("not_reached", "execution_timeout")
    log = _chunk_log(grip=0.0, write_grip=False, other_chunk_after=False)
    last = log.latest().ref_seq
    log.superseded(last, "gripper")
    log.submit(tick=9, source="hold", chunk_id=-1, chunk_index=-1, mode="HOLD", target=_t(3, 0.05))  # 夹爪目标变了
    acc = account_chunk(log.since(0).events, 1)
    assert acc.grip_state == "broken"
    assert step_result(acc, 4, _reached_tracker(3, 0.0)).stop_reason == "last_gripper_not_written"
    acc = account_chunk(_chunk_log(grip=0.0).since(0).events, 1)
    assert acc.last_grip_delivered and step_result(acc, 4, _reached_tracker(3, 0.0)).reach == "reached"


# ---------------------------------------------------------------- 到位判定
def test_reach_arm_needs_consecutive_distinct_samples():
    tr = ReachTracker(np.zeros(7), None, t_start=0.0)
    assert tr.feed(1, 0.03, np.full(7, math.radians(0.5)), None) == "pending"
    assert tr.feed(2, 0.06, np.full(7, math.radians(2.0)), None) == "pending"   # 断了, 重新数
    assert tr.feed(3, 0.09, np.zeros(7), None) == "pending"
    assert tr.feed(3, 0.09, np.zeros(7), None) == "pending"                     # 同一观测轮询两次: 忽略
    assert tr.n_ignored == 1
    assert tr.feed(4, 0.12, np.zeros(7), None) == "reached"
    assert tr.feed(5, 5.0, np.full(7, 1.0), None) == "reached"                  # 终态不变


def test_reach_arm_leaving_while_waiting_for_gripper_is_not_reached():
    """Codex 早期评审 #1: 臂短暂到位后, 等夹爪期间又离开 -> 终态时当前 streak 不成立, 不报 reached。"""
    tr = ReachTracker(np.zeros(7), 0.0, t_start=0.0, params=ReachParams(t_reach_s=0.5))
    tr.feed(1, 0.03, np.zeros(7), 0.030)
    tr.feed(2, 0.06, np.zeros(7), 0.020)           # 臂到位, 夹爪还在动
    tr.feed(3, 0.09, np.full(7, 0.1), 0.0005)      # 臂离开; 夹爪到位
    assert tr.status == "pending" and tr.arm_status == "moving" and tr.grip_status == "reached"
    assert tr.feed(4, 0.12, np.full(7, 0.1), 0.0005) == "pending"
    assert tr.feed(5, 0.6, np.full(7, 0.1), 0.0005) == "not_reached"


def test_reach_checks_deadline_before_success_and_validates_samples():
    """Codex 早期评审 #2 / #5: 截止后才到的样本不算成功; 非有限 / 维度错 / t_capture 早于起点的样本忽略。"""
    tr = ReachTracker(np.zeros(7), None, t_start=10.0, params=ReachParams(t_reach_s=0.5))
    assert tr.feed(1, 10.1, np.full(7, 0.1), None) == "pending"
    assert tr.feed(2, 10.6, np.zeros(7), None) == "not_reached"   # 在目标上, 但已超时
    tr2 = ReachTracker(np.zeros(7), None, t_start=10.0, t_deadline=10.2)
    tr2.feed(1, 10.1, np.zeros(7), None)
    assert tr2.feed(2, 10.25, np.zeros(7), None) == "not_reached"
    tr3 = ReachTracker(np.zeros(7), None, t_start=10.0)
    tr3.feed(1, 9.9, np.zeros(7), None)                           # 最后一条 written 之前采的: 陈旧
    tr3.feed(2, 10.1, np.full(7, np.nan), None)
    tr3.feed(3, 10.1, np.zeros(6), None)
    tr3.feed(4, float("nan"), np.zeros(7), None)
    tr3.feed(5, 10.1, np.zeros(7), float("inf"))
    assert tr3.n_ignored == 5 and tr3.n_used == 0 and tr3.status == "pending"


def test_reach_gripper_blocked_closing_is_contact_not_success():
    """D34 ⑤ + 11-12 真机: 夹方块时命令 ~0 mm, 读数停在 ~47 mm -> blocked_closing (不是没到位, 也不代表抓取成功)。"""
    tr = ReachTracker(np.zeros(7), 0.0, t_start=0.0)
    st = [tr.feed(k + 1, 0.03 * (k + 1), np.zeros(7), w)
          for k, w in enumerate([0.060, 0.050, 0.0471, 0.0470, 0.0470, 0.0470])]
    assert st[-1] == "blocked_contact" and tr.grip_status == "blocked_closing"


def test_reach_gripper_blocked_opening_and_reached():
    tr = ReachTracker(np.zeros(7), 0.076, t_start=0.0)
    for k, w in enumerate([0.03, 0.05, 0.0600, 0.0601, 0.0600, 0.0600]):
        s = tr.feed(k + 1, 0.03 * (k + 1), np.zeros(7), w)
    assert s == "blocked_contact" and tr.grip_status == "blocked_opening"
    tr2 = ReachTracker(np.zeros(7), 0.076, t_start=0.0)
    tr2.feed(1, 0.03, np.zeros(7), 0.0755)
    assert tr2.feed(2, 0.06, np.zeros(7), 0.0758) == "reached" and tr2.grip_status == "reached"


def test_measured_samples_dedup_by_arm_seq_and_filter_after_written():
    log = ReceiptLog(FakeClock())
    arm = lambda seq, t: SimpleNamespace(value=SimpleNamespace(q=np.zeros(7), gripper=0.05), seq=seq, t_capture=t)
    for k, (seq, t) in enumerate([(1, 0.1), (1, 0.1), (2, 0.2), (3, 0.3)]):  # 第 2 拍复用了同一份臂读数
        log.submit(tick=k, source="hold", chunk_id=-1, chunk_index=-1, mode="HOLD", target=_t(0), measured=arm(seq, t))
    smp = list(measured_samples(log.since(0).events))
    assert [s.seq for s in smp] == [1, 2, 3] and smp[0].t_capture == pytest.approx(0.1)
    assert [s.seq for s in measured_samples(log.since(0).events, after_t=0.15)] == [2, 3]


def test_measured_samples_from_loop_receipts_include_hold_ticks():
    loop, arm, client, rec = _make([_chunk()], intervention=ScriptedIntervention({4: ["hold"]}))
    loop.run(max_steps=8)
    smp = list(measured_samples(_evs(loop)))
    assert len(smp) == 8 and all(len(s.q) == 7 for s in smp)
    assert [s.seq for s in smp] == sorted({s.seq for s in smp})


# ---------------------------------------------------------------- IsolatedSource
class _Boom:
    extra_attr = 42

    def next_target(self, tick, snap):
        raise RuntimeError("rpc gone")


def test_isolated_source_swallows_errors_emits_event_and_forwards_attrs():
    sink = ListLogger()
    src = IsolatedSource(_Boom(), sink=sink, clock=FakeClock())
    assert src.next_target(0, None) is None and src.errors == 1
    assert sink.events[-1].kind == "source_error" and "rpc gone" in sink.events[-1].data["error"]
    assert src.extra_attr == 42

    class Unsafe:
        def next_target(self, tick, snap):
            raise SafetyFault("nan")

    with pytest.raises(SafetyFault):
        IsolatedSource(Unsafe()).next_target(0, None)

    class Stop:
        def next_target(self, tick, snap):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        IsolatedSource(Stop()).next_target(0, None)


def test_isolated_source_in_loop_holds_instead_of_crashing():
    loop, arm, client, rec = _make([_chunk()])
    arb = loop.parts.arbiter
    arb.sources[Source.POLICY] = IsolatedSource(_Boom(), sink=loop.parts.sink)
    status = loop.run(max_steps=6)
    assert status == "hold" and loop.parts.safety_state.mode is SafetyMode.HOLD


# ---------------------------------------------------------------- 8f 评审 P0: 边执行边轮询 (原样跑交付说明里的伪代码 = ChunkWatcher)
def _poll_per_event(evs, chunk_id, n, deadline_s=5.0):
    """模拟消费者在每条事件追加之后立刻轮询一次 (最细粒度): 回执只追加, 所以 "前缀" = 那一刻消费者能看到的全部。"""
    w = ChunkWatcher(chunk_id, n, execution_deadline=evs[0].t + deadline_s)
    out = []
    for e in evs:
        res = w.update(ReceiptBatch((e,), e.seq + 1, False, 0), now=e.t)
        out.append((e, res))
        if res.done:
            break
    return out


def test_chunk_watcher_polling_during_execution_movej_reaches_without_false_failure():
    loop, arm, client, rec = _make([_chunk()])
    loop.run(max_steps=14)
    out = _poll_per_event(_evs(loop), 0, 8)
    results = [r for _, r in out]
    assert results[-1].done and results[-1].reach == "reached", results[-1]
    assert not any(r.done for r in results[:-1])                    # 执行中从来没被判成终态
    waits = {r.waiting_for for r in results[:-1]}
    assert {"awaiting_submit", "awaiting_reach"} <= waits          # 确实是在块执行到一半时就开始轮询的
    # 按拍轮询 (伪代码: 每拍一次) 结论相同
    evs = _evs(loop)
    w = ChunkWatcher(0, 8, execution_deadline=evs[0].t + 5.0)
    cur, res = 0, None
    for tick in sorted({e.tick for e in evs if e.tick >= 0}):
        part = tuple(e for e in evs if e.seq >= cur and e.tick <= tick)
        res = w.update(ReceiptBatch(part, part[-1].seq + 1 if part else cur, False, 0), now=part[-1].t if part else 0)
        cur = part[-1].seq + 1 if part else cur
        if res.done:
            break
    assert res.done and res.reach == "reached"


def test_chunk_watcher_preempted_by_hold_intervention():
    loop, arm, client, rec = _make([_chunk()], intervention=ScriptedIntervention({3: ["hold"]}))
    loop.run(max_steps=8)
    out = _poll_per_event(_evs(loop), 0, 8)
    e, res = out[-1]
    assert (res.reach, res.stop_reason, res.done) == ("not_reached", "preempted", True)
    assert e.kind == "submit" and e.source == "hold"                # 判定发生在第一条 HOLD submit 出现时
    assert not any(r.done for _, r in out[:-1])


def test_chunk_watcher_streaming_never_fails_mid_execution():
    """streaming 下块中间几乎全是 superseded, 最后一条还在 33 ms 写出窗口里 -> 都只是未定, 不判失败。"""
    for seed in range(10):
        log, b = _streaming_run([_t(0.01 * k) for k in range(8)], hold_ticks=6, seed=seed, jitter_s=0.003)
        out = _poll_per_event(log.since(0).events, 0, 8)
        assert not any(r.done for _, r in out)                       # 没有臂实测 -> 停在 awaiting_reach, 但从未误判
        assert out[-1][1].waiting_for == "awaiting_reach"


# ---------------------------------------------------------------- 8f 评审 P1: movej 臂写成、夹爪失败
def test_movej_gripper_failure_still_counts_arm_as_sent():
    loop, arm, client, rec = _make([_chunk()])
    grip = loop.parts.motion.gripper
    sent = []
    orig_note = loop.parts.arbiter.note_sent
    loop.parts.arbiter.note_sent = lambda t: (sent.append(t), orig_note(t))[1]

    def boom(w, f):
        raise RuntimeError("grip bus")

    grip.write = boom
    loop.run(max_steps=2)
    evs = _evs(loop)
    subs = [e for e in evs if e.kind == "submit"]
    for s in subs:
        ks = _kinds(evs, s.seq)
        assert ("accepted", None) in ks and ("written", "arm") in ks and ("written", "gripper") not in ks
    assert len(sent) == len(subs) == 2                               # 臂已收到 safe.q: HOLD 冻结目标 = 它
    assert loop.parts.motion.faults.count >= 1                       # 夹爪失败照样进 fault 计数


# ---------------------------------------------------------------- 8f 评审 P2: 夹爪起步延迟不等于被挡
def test_reach_gripper_latency_is_not_blocked_then_blocked_after_motion():
    tr = ReachTracker(np.zeros(7), 0.0, t_start=0.0, grip_before=0.076)
    st = [tr.feed(k + 1, 0.03 * (k + 1), np.zeros(7), 0.076) for k in range(5)]  # 165 ms 没动 (还没起步)
    assert st[-1] == "pending" and tr.grip_status == "moving"
    for k, w in enumerate([0.065, 0.052, 0.0471, 0.0470, 0.0470, 0.0470]):
        s = tr.feed(10 + k, 0.2 + 0.03 * k, np.zeros(7), w)
    assert s == "blocked_contact" and tr.grip_status == "blocked_closing"


def test_reach_gripper_never_moving_after_command_is_failure():
    tr = ReachTracker(np.zeros(7), 0.0, t_start=0.0, grip_before=0.076)
    for k in range(12):
        s = tr.feed(k + 1, 0.03 * (k + 1), np.zeros(7), 0.076)
    assert s == "not_reached" and tr.grip_status == "not_moving"
    acc = account_chunk(_chunk_log(grip=0.0).since(0).events, 1)
    assert step_result(acc, 4, tr).stop_reason == "grip_not_moving"


def test_reach_gripper_steady_hold_without_command_change_is_blocked():
    """一直夹着 (本块没改夹爪命令, grip_before=None): 停在 47 mm 就是正常持握 -> blocked_closing。"""
    tr = ReachTracker(np.zeros(7), 0.0, t_start=0.0, grip_before=None)
    for k in range(5):
        s = tr.feed(k + 1, 0.03 * (k + 1), np.zeros(7), 0.047)
    assert s == "blocked_contact" and tr.grip_status == "blocked_closing"


def test_account_grip_before_change_reading_at_command_change():
    log = ReceiptLog(FakeClock())
    arm = lambda g, seq: SimpleNamespace(value=SimpleNamespace(q=np.zeros(7), gripper=g), seq=seq, t_capture=0.1 * seq)
    log.submit(tick=0, source="hold", chunk_id=-1, chunk_index=-1, mode="RUNNING", target=_t(0, 0.076),
               measured=arm(0.076, 1))
    for k, (gt, gm) in enumerate([(0.076, 0.076), (0.0, 0.075), (0.0, 0.070)]):
        r = log.submit(tick=k + 1, source="policy", chunk_id=3, chunk_index=k, mode="RUNNING", target=_t(0, gt),
                       measured=arm(gm, k + 2))
        log.ack(r, True)
        log.written(r, "arm")
        log.written(r, "gripper")
    acc = account_chunk(log.since(0).events, 3)
    assert acc.grip_before_change == pytest.approx(0.075)           # 命令从 76 改成 0 那一拍写之前的读数
    acc2 = account_chunk(_chunk_log(grip=0.0).since(0).events, 1)
    assert acc2.grip_before_change is None                           # 整块夹爪命令没变


# ---------------------------------------------------------------- 8f 评审 P3
def test_since_reverse_scan_matches_and_next_seq():
    log = ReceiptLog(FakeClock(), maxlen=64)
    for k in range(100):
        log.submit(tick=k, source="policy", chunk_id=0, chunk_index=k, mode="RUNNING", target=_t(0))
    assert log.next_seq() == 100
    for s in (0, 36, 37, 50, 99, 100, 150):
        b = log.since(s)
        assert [e.seq for e in b.events] == [x for x in range(36, 100) if x >= s]
        assert b.gap == (s < 36) and b.next_seq == 100
    loop, arm, client, rec = _make([_chunk()])
    n0 = loop.receipts_next_seq()
    loop.run(max_steps=2)
    assert loop.receipts_next_seq() > n0 and loop.receipts_since(n0).events[0].seq == n0


def test_chunk_watcher_tracker_uses_true_last_target_of_varying_chunk():
    """回归 (11-12 自测发现): 块没提交完时不能建 tracker —— 否则拿已提交的第一条当 "最后一条", 目标和起点都错。"""
    c = _chunk()
    c[:, 0] = np.arange(H, dtype=np.float32) * 0.5      # 块内每步目标都不同 (deg)
    # 块执行完就停住等结论 (= RPent chunk_step: 源给完一块返回 STARVED -> HOLD 冻结目标); 否则下一块马上把臂带走
    loop, arm, client, rec = _make([c], intervention=ScriptedIntervention({H: ["hold"]}))
    loop.run(max_steps=16)
    evs = _evs(loop)
    w = ChunkWatcher(0, H, execution_deadline=evs[0].t + 5.0)
    for e in evs:
        res = w.update(ReceiptBatch((e,), e.seq + 1, False, 0), now=e.t)
        if res.done:
            break
    last = [e for e in evs if e.kind == "submit" and e.source == "policy" and e.chunk_id == 0][-1]
    assert last.chunk_index == H - 1 and tuple(w.tracker.q_tgt) == last.target_q
    assert w.tracker.t_start == account_chunk(w.events, 0).t_delivered
    assert res.done and res.reach == "reached"


# ---------------------------------------------------------------- 8f r2 复核: 发送线程清 ref 与追加 written 的缺口
@pytest.mark.parametrize("where", ["move_js", "gripper_write", "faults_ok"])
def test_streaming_interleaved_set_target_never_leaves_mid_unresolved(where):
    """控制线程在发送线程一步的任意位置插进 set_target(next) + ack(next): 日志每个前缀都不许出现
    "后一条已 ack、前一条既没 written 也没 superseded" (否则消费者会把正常块定成 steps_not_executed)。"""
    from realstack.hw.fake.arm import FakeArm
    clock = FakeClock()
    hook = {"fn": None}

    def fire(name):
        if hook["fn"] is not None and where == name:
            f, hook["fn"] = hook["fn"], None
            f()

    class Arm(FakeArm):
        def move_js(self, q):
            fire("move_js")
            return super().move_js(q)

    class Grip(FakeGripper):
        def write(self, w, f):
            fire("gripper_write")
            return super().write(w, f)

    class Faults(_Faults):
        def ok(self):
            fire("faults_ok")

    b = StreamingJSBackend(arm=Arm(clock=clock), gripper=Grip(clock=clock), gripper_force_n=5.0, write_faults=Faults(),
                           clock=clock, rate_hz=200.0, stale_s=0.35, dt_control=DT, max_speed_rad_s=4.19)
    log = ReceiptLog(clock)
    b.bind_receipts(log)
    b.seed(np.zeros(7))

    def control_tick(i):
        t = _t(0.001 * (i + 1), 0.03 - 0.001 * i)
        ref = log.submit(tick=i, source="policy", chunk_id=0, chunk_index=i, mode="RUNNING", target=t)
        log.ack(ref, b.set_target(t, ref=ref) is not False)

    control_tick(0)
    clock.advance(DT + 0.001)              # 段 0 终点到期, 夹爪命令待写
    hook["fn"] = lambda: control_tick(1)   # 发送线程这一步的 "where" 处, 控制线程推下一个目标
    b.step(clock.now())
    clock.advance(DT + 0.001)
    b.step(clock.now())
    evs = log.since(0).events
    for k in range(1, len(evs) + 1):       # 消费者在任意时刻能看到的 = 某个前缀
        acc = account_chunk(evs[:k], 0)
        assert acc.n_unresolved_mid == 0, (where, k, [(e.seq, e.kind, e.ref_seq, e.part) for e in evs])
        assert not step_result(acc, 2, None, now=clock.now(), execution_deadline=clock.now() + 5).done
    first = evs[0].seq
    ks = _kinds(evs, first)
    assert (("written", "arm") in ks) != (("superseded", "arm") in ks)        # 前一条臂: 恰有一个终态
    assert (("written", "gripper") in ks) != (("superseded", "gripper") in ks)


# ---------------------------------------------------------------- Codex 11-13 请求: 实测跟踪误差 / ack 闸门 / 交付时刻 / 首块夹爪
def _arm(q, seq, t, g=0.05):
    return SimpleNamespace(value=SimpleNamespace(q=np.full(7, float(q)), gripper=g), seq=seq, t_capture=t)


def test_tracking_errors_movej_loop_reference_is_previous_written_target_and_gate_quiet():
    loop, arm, client, rec = _make([_chunk()])
    loop.run(max_steps=10)
    evs = _evs(loop)
    smp = tracking_errors(evs)
    subs = {e.seq: e for e in evs if e.kind == "submit"}
    assert len(smp) >= 8 and [s.seq for s in smp] == sorted({s.seq for s in smp})
    for s in smp:
        ref = subs[s.reference_ref]
        assert s.reference_kind == "written" and s.reference_t < s.t_capture
        assert ref.tick < next(e.tick for e in evs if e.kind == "submit" and e.measured_seq == s.seq)  # 前一拍的目标
    assert tracking_gate(smp) is None                       # 正常跟随: 不触发


def test_tracking_gate_trips_when_arm_stays_behind():
    """臂被挡住 (实测不动), 目标一直往前走 -> 误差超 10° 连续 3 个新读数 -> 触发; 不满 3 个不触发。"""
    clock = FakeClock()
    log = ReceiptLog(clock)
    for k in range(8):
        clock.advance(DT)
        r = log.submit(tick=k, source="policy", chunk_id=0, chunk_index=k, mode="RUNNING",
                       target=_t(math.radians(4.0 * (k + 1))), measured=_arm(0.0, k + 1, clock.now()))
        log.written(r, "arm")
        log.ack(r, True)
    smp = tracking_errors(log.since(0).events)
    errs = [round(math.degrees(s.max_error_rad)) for s in smp]
    assert errs == [4, 8, 12, 16, 20, 24, 28]                # 每个读数比的是上一拍已写出的目标
    hit = tracking_gate(smp)
    assert hit is not None and round(math.degrees(hit.max_error_rad)) == 20   # 12/16/20 连续 3 个 > 10°
    assert tracking_gate(smp[:4]) is None                    # 只有 12/16 两个超: 不触发
    assert tracking_gate(smp, max_error_rad=math.radians(30)) is None


def test_tracking_errors_reference_written_before_capture_dedup_and_stale():
    clock = FakeClock(1.0)
    log = ReceiptLog(clock)
    a = log.submit(tick=0, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0.0))
    clock.advance(0.02)                                      # t=1.02: A 写出
    log.written(a, "arm")
    log.submit(tick=1, source="policy", chunk_id=0, chunk_index=1, mode="RUNNING", target=_t(0.1),
               measured=_arm(0.0, 1, 1.01))                 # 读数采于 A 写出之前 -> 没有参考, 跳过
    clock.advance(0.04)                                      # t=1.06
    b = log.submit(tick=2, source="policy", chunk_id=0, chunk_index=2, mode="RUNNING", target=_t(0.2),
                   measured=_arm(0.01, 2, 1.03))            # 参考 = A; 年龄 0.03
    log.superseded(b, "arm", residual_rad=0.002, clamped=False)  # t=1.06
    clock.advance(0.04)                                      # t=1.10
    log.submit(tick=3, source="hold", chunk_id=-1, chunk_index=-1, mode="HOLD", target=_t(0.2),
               measured=_arm(0.01, 2, 1.03))                # 同一份读数被复用: 去重
    log.submit(tick=4, source="hold", chunk_id=-1, chunk_index=-1, mode="HOLD", target=_t(0.2),
               measured=_arm(0.15, 3, 1.08))                # 参考 = B (superseded, 带 residual); 年龄 0.02
    smp = tracking_errors(log.since(0).events)
    assert [(s.seq, s.reference_ref, s.reference_kind) for s in smp] == [(2, a, "written"), (3, b, "superseded")]
    assert smp[0].max_error_rad == pytest.approx(0.01)
    assert smp[1].reference_residual_rad == pytest.approx(0.002)
    assert smp[1].max_error_rad == pytest.approx(0.05)
    # 陈旧: 事件追加时刻 - t_capture 超过 max_age_s 的不算 (seq2 年龄 0.03 > 0.025)
    assert [s.seq for s in tracking_errors(log.since(0).events, max_age_s=0.025)] == [3]
    # 采集时刻晚于事件时刻 (年龄 < 0, 时钟域不一致): 不给 max_age_s 时照算, 给了就丢
    log2 = ReceiptLog(FakeClock(2.0))
    a2 = log2.submit(tick=0, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0.0))
    log2.written(a2, "arm")                                  # t=2.0
    log2.submit(tick=1, source="policy", chunk_id=0, chunk_index=1, mode="RUNNING", target=_t(0.1),
                measured=_arm(0.0, 1, 2.01))                # 事件 t=2.0 < t_capture=2.01
    assert len(tracking_errors(log2.since(0).events)) == 1
    assert tracking_errors(log2.since(0).events, max_age_s=0.03) == []


def test_step_result_waits_for_last_ack_after_written():
    """movej 先追加 written(arm/gripper) 再 ack: 最后一条没 ack 之前不放行 (awaiting_acceptance)。"""
    log = ReceiptLog(FakeClock())
    for k in range(2):
        r = log.submit(tick=k, source="policy", chunk_id=0, chunk_index=k, mode="RUNNING", target=_t(k))
        log.written(r, "arm")
        if k == 0:
            log.ack(r, True)
    acc = account_chunk(log.since(0).events, 0)
    assert acc.last_delivered and not acc.last_acked
    res = step_result(acc, 2, _reached_tracker(1))
    assert (res.reach, res.done, res.waiting_for) == ("pending", False, "awaiting_acceptance")
    log.ack(r, True)
    assert step_result(account_chunk(log.since(0).events, 0), 2, _reached_tracker(1)).reach == "reached"
    log2 = ReceiptLog(FakeClock())                           # 中间一条没 ack = 真问题
    r0 = log2.submit(tick=0, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0))
    log2.written(r0, "arm")
    r1 = log2.submit(tick=1, source="policy", chunk_id=0, chunk_index=1, mode="RUNNING", target=_t(1))
    log2.written(r1, "arm")
    log2.ack(r1, True)
    acc2 = account_chunk(log2.since(0).events, 0)
    assert acc2.n_unacked_mid == 1 and step_result(acc2, 2, None).stop_reason == "steps_not_executed"


def test_t_delivered_is_later_of_arm_and_gripper():
    clock = FakeClock(1.0)
    log = ReceiptLog(clock)
    r = log.submit(tick=0, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0, 0.0))
    log.ack(r, True)
    log.written(r, "arm")                                    # t=1.0
    acc = account_chunk(log.since(0).events, 0)
    assert acc.t_arm_delivered == pytest.approx(1.0) and acc.t_delivered is None   # 夹爪还没写
    clock.advance(0.2)
    log.written(r, "gripper")                                # t=1.2
    acc = account_chunk(log.since(0).events, 0)
    assert acc.t_grip_delivered == pytest.approx(1.2) and acc.t_delivered == pytest.approx(1.2)


def test_first_chunk_without_prior_grip_command_is_conservative():
    """Codex 11-13: 首块之前没有任何夹爪命令记录 -> 不知道是不是持握, 起点 = 首条命令写之前的读数, 要求先动过;
    只有明确上一条命令相同才按持握 (停住即 blocked)。"""
    def run(prior):
        log = ReceiptLog(FakeClock())
        if prior is not None:
            log.submit(tick=0, source="hold", chunk_id=-1, chunk_index=-1, mode="HOLD", target=_t(0, prior),
                       measured=_arm(0, 1, 0.01, g=0.047))
        r = log.submit(tick=1, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0, 0.0),
                       measured=_arm(0, 2, 0.02, g=0.047))
        log.ack(r, True)
        log.written(r, "arm")
        log.written(r, "gripper")
        return account_chunk(log.since(0).events, 0)

    unknown, same, changed = run(None), run(0.0), run(0.076)
    assert (unknown.grip_prior, unknown.grip_before_change) == ("unknown", pytest.approx(0.047))
    assert (same.grip_prior, same.grip_before_change) == ("same", None)
    assert (changed.grip_prior, changed.grip_before_change) == ("changed", pytest.approx(0.047))
    t_un = ReachTracker(np.zeros(7), 0.0, t_start=0.0, grip_before=unknown.grip_before_change)
    t_same = ReachTracker(np.zeros(7), 0.0, t_start=0.0, grip_before=same.grip_before_change)
    for k in range(14):                                      # 读数一直停在 47 mm
        a = t_un.feed(k + 1, 0.03 * (k + 1), np.zeros(7), 0.047)
        b = t_same.feed(k + 1, 0.03 * (k + 1), np.zeros(7), 0.047)
    assert (a, t_un.grip_status) == ("not_reached", "not_moving")   # 保守: 没证据就不算夹住
    assert (b, t_same.grip_status) == ("blocked_contact", "blocked_closing")  # 明确在持握


# ---------------------------------------------------------------- r5 (Codex 11-13 ②③ / 8f #30)
class _SlowArm:
    """move_j / move_js 返回前推进假时钟 (模拟 SDK 写调用耗时)。"""

    def __init__(self, clock, dt):
        self.clock, self.dt = clock, dt

    def move_j(self, q):
        self.clock.advance(self.dt)

    move_js = move_j


class _SlowGrip:
    def __init__(self, clock, dt, fail=False):
        self.clock, self.dt, self.fail = clock, dt, fail

    def write(self, w, f):
        self.clock.advance(self.dt)
        if self.fail:
            raise RuntimeError("grip bus")


def _written_t(log):
    return {e.part: e.t for e in log.since(0).events if e.kind == "written"}


def test_r5_movej_written_time_is_after_each_part_returns():
    from realstack.control.movej import MoveJBackend
    clock = FakeClock(1.0)
    b = MoveJBackend(_SlowArm(clock, 0.010), _SlowGrip(clock, 0.020), 5.0, _Faults())
    log = ReceiptLog(clock)
    b.bind_receipts(log)
    r = log.submit(tick=0, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0, 0.03))
    assert b.set_target(_t(0, 0.03), ref=r)
    w = _written_t(log)
    assert w["arm"] == pytest.approx(1.010) and w["gripper"] == pytest.approx(1.030)   # 臂那条不再晚到夹爪写完
    b2 = MoveJBackend(_SlowArm(clock, 0.010), _SlowGrip(clock, 0.020, fail=True), 5.0, _Faults())
    log2 = ReceiptLog(clock)
    b2.bind_receipts(log2)
    t0 = clock.now()
    r2 = log2.submit(tick=0, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0, 0.03))
    assert b2.set_target(_t(0, 0.03), ref=r2)
    assert _written_t(log2) == {"arm": pytest.approx(t0 + 0.010)}                       # 夹爪失败: 只有臂


def test_r5_streaming_written_time_is_after_send_returns_not_step_entry():
    clock = FakeClock(2.0)
    b = StreamingJSBackend(arm=_SlowArm(clock, 0.004), gripper=_SlowGrip(clock, 0.006), gripper_force_n=5.0,
                           write_faults=_Faults(), clock=clock, rate_hz=200.0, stale_s=0.35, dt_control=DT,
                           max_speed_rad_s=4.19)
    log = ReceiptLog(clock)
    b.bind_receipts(log)
    b.seed(np.zeros(7))                                   # 起点 = 目标: 第一发就是段终点
    r = log.submit(tick=0, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0, 0.03))
    assert b.set_target(_t(0, 0.03), ref=r)
    t0 = clock.now()
    b.step(t0)
    w = _written_t(log)
    assert w["arm"] == pytest.approx(t0 + 0.004) and w["gripper"] == pytest.approx(t0 + 0.010)


@pytest.mark.parametrize("kw", [dict(tol_q_rad=0.0), dict(tol_q_rad=float("nan")), dict(grip_tol_m=-0.001),
                                dict(stall_eps_m=float("inf")), dict(t_reach_s=True), dict(grip_min_motion_m=0),
                                dict(grip_min_motion_s="0.3"), dict(consecutive=0), dict(consecutive=1.5),
                                dict(consecutive=True), dict(stall_n=0), dict(stall_n=np.float64(3))])
def test_r5_reach_params_reject_bad_values(kw):
    with pytest.raises(ValueError):
        ReachParams(**kw)


def test_r5_reach_params_accept_defaults_and_numpy_ints():
    assert ReachParams().consecutive == 2
    assert ReachParams(consecutive=np.int64(3), stall_n=np.int32(2)).stall_n == 2


@pytest.mark.parametrize("kw", [dict(target_grip=float("nan")), dict(t_start=None), dict(t_start=float("inf")),
                                dict(t_deadline=float("nan")), dict(grip_before=float("-inf")),
                                dict(target_q=np.full(7, np.nan)), dict(target_q=np.zeros(6))])
def test_r5_reach_tracker_rejects_bad_construction(kw):
    args = dict(target_q=np.zeros(7), target_grip=0.0, t_start=0.0)
    args.update(kw)
    with pytest.raises(ValueError):
        ReachTracker(args.pop("target_q"), args.pop("target_grip"), args.pop("t_start"), **args)


def test_r5_reach_tracker_rejects_non_params_and_gate_non_int_consecutive():
    with pytest.raises(TypeError):
        ReachTracker(np.zeros(7), None, 0.0, params={"tol_q_rad": 0.01})
    for bad in (True, 2.0, 0, -1):
        with pytest.raises(ValueError):
            tracking_gate([], consecutive=bad)


def _prior_log(target_grip):
    log = ReceiptLog(FakeClock())
    r = log.submit(tick=1, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=_t(0, target_grip),
                   measured=_arm(0, 2, 0.02, g=0.047))
    log.ack(r, True)
    log.written(r, "arm")
    log.written(r, "gripper")
    return log.since(0).events


def test_r5_prior_grip_target_explicit_overrides_unknown():
    """8f #30: 上一块最后一条已下发的夹爪目标由消费者显式传入 —— 不依赖 cursor 起点之前的日志。"""
    evs = _prior_log(0.0)
    assert account_chunk(evs, 0).grip_prior == "unknown"                       # 不传 = r4 行为 (保守)
    same = account_chunk(evs, 0, prior_grip_target=0.001)                      # 差 1 mm < 2 mm 容差
    changed = account_chunk(evs, 0, prior_grip_target=0.076)
    assert (same.grip_prior, same.grip_before_change) == ("same", None)
    assert (changed.grip_prior, changed.grip_before_change) == ("changed", pytest.approx(0.047))
    with pytest.raises(ValueError):
        account_chunk(evs, 0, prior_grip_target=float("nan"))
    w = ChunkWatcher(0, 1, prior_grip_target=0.0)
    assert w.update(ReceiptBatch(tuple(evs), evs[-1].seq + 1, False, 0), now=0.1).account.grip_prior == "same"


def test_r5_reach_tracker_grip_t_dedupes_repeated_gripper_reading():
    """夹爪帧停更时同一份读数被反复带上来: 给了 grip_t 就不当成 "相邻差为 0" 的堵转证据。"""
    def run(grip_ts):
        tr = ReachTracker(np.zeros(7), 0.0, t_start=0.0, grip_before=None)
        for k, gt in enumerate(grip_ts):
            s = tr.feed(k + 1, 0.03 * (k + 1), np.zeros(7), 0.047, grip_t=gt)
        return s, tr
    s, tr = run([None] * 6)
    assert (s, tr.grip_status) == ("blocked_contact", "blocked_closing")      # 不给 grip_t = 旧行为
    s, tr = run([0.02] * 6)                                                   # 同一份读数: 只算第一次
    assert (s, tr.grip_status) == ("pending", "moving")
    s, tr = run([0.03 * (k + 1) for k in range(6)])                           # 每次都是新读数
    assert (s, tr.grip_status) == ("blocked_contact", "blocked_closing")
    s, tr = run([-0.1] * 6)                                                   # 读数采于写完之前: 不进夹爪判定
    assert s == "pending" and tr.n_used == 6
    tr = ReachTracker(np.zeros(7), 0.0, t_start=0.0)
    tr.feed(1, 0.03, np.zeros(7), 0.0, grip_t=float("nan"))
    assert tr.n_ignored == 1 and tr.n_used == 0                               # 非有限 grip_t: 整个样本忽略

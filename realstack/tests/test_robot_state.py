"""§10 第 2 步 (2026-11-13): q_history 区间 (8f #33 / #35 P2, Codex 08) + get_robot_state (规格 v1.1 §1) +
回执里夹爪接收时刻透传给 ReachTracker。全部离线, 无硬件。"""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.control.receipts import ChunkWatcher, ReceiptBatch, ReceiptLog, measured_samples
from realstack.control.robot_state import RobotStateReader, build_robot_state, classify_freshness
from realstack.core.clock import FakeClock
from realstack.core.types import ArmState, JointTarget, RxEvidence, Stamped
from realstack.hw.nero.rx_monitor import RxMonitor
from realstack.perception.hub import SensorHub
from realstack.perception.q_history import QHistory
from realstack.tests.test_rx_freshness import EvGrip, _F


def _s(seq, t, q, fr="proven", stream=1, grip_rx=None):
    ev = RxEvidence("joint", "proven", t, (1, 1, 1, 1), stream_id=stream) if fr == "proven" else \
        RxEvidence("joint", "unproven", None, (1, 1, 1, 1), "x", stream_id=stream)
    status = {"rx": ev, "freshness": fr}
    if grip_rx is not None:
        status["gripper"] = {"width_m": 0.03, "force_n": 1.5, "mode": "width", "rx": grip_rx}
    return Stamped(ArmState(q=np.full(7, float(q)), gripper=0.03, status=status), t, t, seq)


def _ivs(h):
    return [(i.seq_first, i.seq_last, i.q[0], i.chain) for i in h.intervals()]


# ---------------------------------------------------------------- QHistory
def test_qhistory_merges_identical_and_chains_are_seamless():
    h = QHistory()
    for k, q in enumerate([0.1, 0.1, 0.1, 0.2, 0.2, 0.1]):
        h.feed(_s(k + 1, 0.033 * k, q))
    assert _ivs(h) == [(1, 3, 0.1, 1), (4, 5, 0.2, 1), (6, 6, 0.1, 1)]   # 同一 chain: 首尾相接
    iv = h.intervals()
    assert all(a.seq_last + 1 == b.seq_first for a, b in zip(iv, iv[1:]))
    assert iv[0].t_first == 0.0 and iv[0].t_last == pytest.approx(0.066)
    assert not h.breaks


@pytest.mark.parametrize("bad", ["held:no_new_frame", "held:read_failed", "held:callback_error:x", "unproven",
                                 "unknown", None])
def test_qhistory_held_or_unproven_breaks_chain_and_is_not_recorded(bad):
    h = QHistory()
    h.feed(_s(1, 0.0, 0.1))
    h.feed(_s(2, 0.033, 0.1))
    held = _s(2, 0.033, 0.1, fr=bad if bad is not None else "proven")
    if bad is None:
        held.value.status.pop("freshness")
    h.feed(held)
    h.feed(_s(3, 0.066, 0.1))                    # 同样的 q: 但中间断过 -> 不并进去, 开新 chain
    assert _ivs(h) == [(1, 2, 0.1, 1), (3, 3, 0.1, 2)]


def test_qhistory_reconnect_stream_change_breaks_even_without_held_sample():
    """重连后新监视器在两次 poll 之间就 proven 了 (hub 没看到 unproven 样本): 仍按 stream_id 断开 (Codex 08)。"""
    h = QHistory()
    h.feed(_s(1, 0.0, 0.1, stream=1))
    h.feed(_s(2, 0.033, 0.1, stream=2))
    assert _ivs(h) == [(1, 1, 0.1, 1), (2, 2, 0.1, 2)] and h.breaks == {"stream_changed": 1}


def test_qhistory_time_gap_seq_gap_duplicate_and_missing_stream():
    h = QHistory(max_gap_s=0.1)
    h.feed(_s(1, 0.0, 0.1))
    h.feed(_s(1, 0.0, 0.1))                      # 同一样本再喂一次: 忽略, 不断链
    h.feed(_s(2, 0.2, 0.1))                      # 控制环卡了 200 ms: 中间读数没看到
    h.feed(_s(4, 0.233, 0.1))                    # seq 跳号
    assert _ivs(h) == [(1, 1, 0.1, 1), (2, 2, 0.1, 2), (4, 4, 0.1, 3)]
    assert h.breaks == {"time_gap": 1, "seq_gap": 1}
    h2 = QHistory()
    h2.feed(_s(1, 0.0, 0.1, stream=None))
    h2.feed(_s(2, 0.033, 0.1, stream=None))      # 没有流编号: 无法证明连续, 每个样本单独成链
    assert _ivs(h2) == [(1, 1, 0.1, 1), (2, 2, 0.1, 2)]


def test_qhistory_retention_prunes_old_but_keeps_current_and_validates():
    h = QHistory(retention_s=0.5)
    h.feed(_s(1, 0.0, 0.1))
    h.feed(_s(2, 0.033, 0.2))
    for k in range(3, 40):                       # 之后一直静止在 0.3
        h.feed(_s(k, 0.033 * (k - 1), 0.3))
    iv = h.intervals()
    assert [i.q[0] for i in iv] == [0.3] and iv[0].seq_first == 3   # 0.1 / 0.2 已超出 0.5 s
    for bad in (0, -1, float("nan"), True):
        with pytest.raises(ValueError):
            QHistory(retention_s=bad)


def test_rx_monitor_stream_ids_differ_per_monitor():
    a, b = RxMonitor(FakeClock()), RxMonitor(FakeClock())
    assert a.stream_id != b.stream_id
    assert a.evidence("joint").stream_id == a.stream_id
    assert RxMonitor(FakeClock(), {"joint": (0x2A5,)}).evidence("gripper").reason == "not_monitored"


# ---------------------------------------------------------------- hub 集成
class StreamArm:
    def __init__(self, clock):
        self.clock, self.q, self.ev = clock, 0.0, "proven"
        self.stream = 7

    def read(self):
        t = self.clock.now()
        ev = (RxEvidence("joint", "proven", t - 0.001, (1, 1, 1, 1), stream_id=self.stream) if self.ev == "proven"
              else RxEvidence("joint", "unproven", None, (1, 1, 1, 1), "callback_error:x", stream_id=self.stream))
        return ArmState(q=np.full(7, self.q), gripper=None, status={"rx": ev})


def test_hub_feeds_q_history_only_when_gating_and_breaks_on_frozen_evidence():
    clock = FakeClock(10.0)
    arm = StreamArm(clock)
    hub = SensorHub(arm, EvGrip(), {}, clock, arm_faults=_F(), cam_faults={}, rx_gating=True)
    for k in range(5):
        hub.snapshot(k)
        clock.advance(0.033)
    assert [(i.seq_first, i.seq_last, i.chain) for i in hub.q_history.intervals()] == [(1, 5, 1)]
    arm.ev = "unproven"                          # 8f probe 场景: 证据永久坏掉 -> 不再有新区间
    for k in range(5, 20):
        hub.snapshot(k)
        clock.advance(0.033)
    assert [(i.seq_first, i.seq_last) for i in hub.q_history.intervals()] == [(1, 5)]
    arm.ev = "proven"
    hub.snapshot(20)
    assert [(i.seq_first, i.chain) for i in hub.q_history.intervals()] == [(1, 1), (6, 2)]
    off = SensorHub(StreamArm(clock), EvGrip(), {}, clock, arm_faults=_F(), cam_faults={}, rx_gating=False)
    off.snapshot(0)
    assert off.q_history is None


# ---------------------------------------------------------------- get_robot_state
class FakeSolver:
    solver_id, profile_hash = "nero_flange_fake", "deadbeef"

    def __init__(self, bad=None):
        self.calls, self.bad = [], bad

    def fk(self, q, tcp):
        self.calls.append(tcp)
        if self.bad == "raise":
            raise RuntimeError("no ik server")
        z = 0.5 if tcp is None else 0.6
        quat = [0, 0, 0, 2.0] if self.bad == "quat" else [0, 0, 0, 1.0]
        return [float(q[0]), 0.0, z, *quat]


def _snap(sample):
    return NS(arm=sample)


@pytest.mark.parametrize("detail,age,want", [("proven", 0.05, "fresh"), ("proven", 0.2, "stale"),
                                             ("held:no_new_frame", 0.05, "fresh"),
                                             ("held:no_new_frame", 0.3, "stale"), ("held:read_failed", 0.01, "stale"),
                                             ("held:callback_error:x", 0.01, "unproven"), ("unproven", 0.0, "unproven"),
                                             ("unknown", 0.0, "unproven"), (None, 0.0, "unproven")])
def test_classify_freshness(detail, age, want):
    assert classify_freshness(detail, age, 0.1) == want


def test_robot_state_basic_fields_without_solver_or_history():
    assert build_robot_state(None, now=1.0) == {"ok": False, "state": "UNAVAILABLE", "reason": "no_snapshot_yet"}
    s = _s(5, 1.0, 0.25, grip_rx=RxEvidence("gripper", "proven", 0.99, (3,), stream_id=1))
    r = build_robot_state(_snap(s), now=1.04, safety_mode=NS(name="RUNNING"), active_source=NS(name="POLICY"),
                          sdk_version="1.0.0")
    assert r["q_rad"] == [0.25] * 7 and r["q_seq"] == 5 and r["q_age_s"] == pytest.approx(0.04)
    assert r["q_freshness"] == "fresh" and r["q_freshness_detail"] == "proven"
    assert r["q_history"] is None and r["q_history_state"]["reason"] == "rx_freshness_off"
    assert (r["gripper_width_m"], r["gripper_t_capture"], r["gripper_freshness"]) == (0.03, 0.99, "proven")
    assert (r["gripper_force_n"], r["gripper_mode"]) == (1.5, "width")
    assert r["flange_pose"] is None and r["flange_state"]["reason"] == "solver_unavailable"
    assert r["tcp_state"]["reason"] == "solver_unavailable" and r["flange_source"] is None
    assert r["model_state"] == "UNCHECKED" and r["health"]["state"] == "UNAVAILABLE"   # 第 3 步再采样, 不冒充
    assert r["safety"] == {"mode": "RUNNING", "active_source": "POLICY"}
    assert r["versions"]["pyAgxArm"] == "1.0.0" and r["versions"]["firmware"] is None


def test_robot_state_solver_flange_tcp_gates():
    s = _s(1, 1.0, 0.3)
    sol = FakeSolver()
    r = build_robot_state(_snap(s), now=1.0, solver=sol)
    assert r["flange_pose"] == [0.3, 0.0, 0.5, 0, 0, 0, 1.0] and r["flange_state"] == {"state": "OK"}
    assert r["flange_source"] == {"kind": "solver_fk", "solver_id": "nero_flange_fake", "profile_hash": "deadbeef"}
    assert r["tcp_pose"] is None and r["tcp_state"]["reason"] == "tcp_not_validated"
    nominal = NS(nominal=True)
    assert build_robot_state(_snap(s), now=1.0, solver=sol, tcp=nominal)["tcp_state"]["reason"] == \
        "nominal_not_allowed"
    assert build_robot_state(_snap(s), now=1.0, solver=sol, tcp=NS())["tcp_state"]["reason"] == \
        "nominal_not_allowed"                                       # 没有 nominal 属性: 按 nominal 拒绝
    assert build_robot_state(_snap(s), now=1.0, solver=sol, tcp=nominal, allow_nominal_tcp=True)["tcp_pose"][2] == 0.6
    validated = NS(nominal=False, artifact_id="a", sha256="b", robot_serial="c")
    assert build_robot_state(_snap(s), now=1.0, solver=sol, tcp=validated)["tcp_pose"][2] == 0.6
    for bad in ("raise", "quat"):
        r = build_robot_state(_snap(s), now=1.0, solver=FakeSolver(bad))
        assert r["flange_pose"] is None and r["flange_state"]["reason"].startswith("solver_error")


def test_robot_state_reader_over_assembled_loop_is_read_only():
    from realstack.tests.test_loop import _chunk, _make
    loop, arm, client, rec = _make([_chunk()])
    reader = RobotStateReader(loop, solver=FakeSolver(), sdk_version=lambda: "1.0.0")
    assert reader.get_robot_state()["reason"] == "no_snapshot_yet"
    loop.run(max_steps=2)

    def no_hw(*a, **k):
        raise AssertionError("get_robot_state 不得读硬件 (RPC 线程)")

    hub = loop.parts.hub
    arm.read = no_hw                                              # 臂 / 夹爪 / 相机任何一次读都直接失败
    hub.gripper.read = no_hw
    for cam in hub.cameras.values():
        cam.read = no_hw
    r = reader.get_robot_state()
    snap = loop.latest_snapshot()
    assert r["q_seq"] == snap.arm.seq and r["q_rad"] == [float(x) for x in snap.arm.value.q]
    assert r["q_freshness"] == "unproven"                         # 门控关 (bench_ref): 没有接收证据
    assert r["q_history_state"]["reason"] == "rx_freshness_off"
    assert r["safety"]["mode"] in ("RUNNING", "HOLD") and r["flange_source"]["solver_id"] == "nero_flange_fake"
    with pytest.raises(ValueError):
        RobotStateReader(loop, fresh_max_age_s=0.0, sdk_version=lambda: None)


# ---------------------------------------------------------------- 回执透传夹爪接收时刻
def test_receipts_carry_gripper_rx_time_and_watcher_feeds_it():
    clock = FakeClock(1.0)
    log = ReceiptLog(clock)
    g_ev = lambda t: RxEvidence("gripper", "proven", t, (1,), stream_id=1)
    r = log.submit(tick=0, source="policy", chunk_id=4, chunk_index=0, mode="RUNNING",
                   target=JointTarget(q=np.zeros(7), gripper=0.0), measured=_s(1, 0.99, 0.0, grip_rx=g_ev(0.98)))
    log.ack(r, True)
    log.written(r, "arm")
    log.written(r, "gripper")
    clock.advance(0.05)
    for k in range(3):                           # 块后 HOLD 每拍: 臂新样本, 夹爪帧停在同一份 (t_rx 不变)
        clock.advance(0.033)
        log.submit(tick=k + 1, source="hold", chunk_id=-1, chunk_index=-1, mode="HOLD",
                   target=JointTarget(q=np.zeros(7), gripper=0.0),
                   measured=_s(k + 2, clock.now() - 0.001, 0.0, grip_rx=g_ev(1.06)))
    unproven = RxEvidence("gripper", "unproven", None, (0,), "never_received:0x2A8", stream_id=1)
    log.submit(tick=9, source="hold", chunk_id=-1, chunk_index=-1, mode="HOLD",
               target=JointTarget(q=np.zeros(7), gripper=0.0), measured=_s(9, clock.now(), 0.0, grip_rx=unproven))
    evs = log.since(0).events
    ms = list(measured_samples(evs))
    assert [m.grip_t for m in ms] == [0.98, 1.06, 1.06, 1.06, None]   # unproven 的不给时刻
    w = ChunkWatcher(4, 1)
    w.update(ReceiptBatch(tuple(evs), evs[-1].seq + 1, False, 0), now=clock.now())
    assert w.tracker is not None and w.tracker._last_grip_t == pytest.approx(1.06)
    plain = ReceiptLog(FakeClock())
    plain.submit(tick=0, source="policy", chunk_id=0, chunk_index=0, mode="RUNNING", target=JointTarget(
        q=np.zeros(7), gripper=None), measured=NS(q=np.zeros(7), gripper=0.05))
    assert plain.since(0).events[0].measured_grip_t_rx is None          # 旧调用方式 (门控关): 不变

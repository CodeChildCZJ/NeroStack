"""TeleopSource + Arbiter.switch (混合过渡 / 接管对齐 / handback / 安全态交互) 测试 (Plan 3 Task 5)。

对标: HG-DAgger (Kelly et al. 2019) 的 human-gated 接管; ros2 twist_mux 的源切换。
差异: 用 FakeClock + 假主臂 / 脚本策略来源逐拍驱动; 整环用 assemble_loop(bench_ref) + FakeArm 验安全链限速仍逐拍生效。
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from realstack.apps.run import assemble_loop
from realstack.config.loader import load_profile
from realstack.config.schema import InterventionCfg, TeleopCfg
from realstack.core.clock import FakeClock
from realstack.core.errors import HardwareReadError
from realstack.core.events import InterventionEvent, ListSink
from realstack.core.types import ArmState, JointTarget, Source, Stamped, TargetSample
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.hw.nero.can_sniffer import NeroLeaderArm
from realstack.policy.arbiter import Arbiter
from realstack.policy.dispatch import ThreadDispatcher
from realstack.policy.executors.sync import SyncExecutor
from realstack.policy.fake_client import FakePolicyClient
from realstack.policy.sources import STARVED, HoldSource, PolicySource
from realstack.core.errors import ConfigError
from realstack.policy.teleop import TeleopSource, arbiter_teleop_kwargs, teleop_source_from_profile
from realstack.safety.state import SafetyMode, SafetyState

DT = 1.0 / 30.0
DEG = math.pi / 180.0


# ---------------------------------------------------------------- 替身
class FakeLeader:
    def __init__(self, q, grip=0.05):
        self.q = np.asarray(q, np.float64)
        self.grip = grip
        self.fail: str | None = None
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.fail:
            raise HardwareReadError(self.fail)
        return Stamped(ArmState(q=self.q.copy(), gripper=self.grip, status={}), t_capture=0.0, t_receive=0.0,
                       seq=self.reads)


class FakeSniffer:
    """NeroLeaderArm 的嗅探器替身: age 由测试控制 (主臂帧突然停止 = age 增长)。"""

    def __init__(self, q, grip=0.05):
        self.q, self.grip, self.age_s = np.asarray(q, np.float64), grip, 0.0

    def leader(self):
        return Stamped(ArmState(q=self.q.copy(), gripper=self.grip, status={}), t_capture=0.0, t_receive=0.0, seq=1)

    def age(self, which):
        return self.age_s


class ScriptPolicy:
    """策略来源替身: 每拍按脚本返回 (TargetSample 的 q 值 / STARVED / None); 记录 reset 与调用拍号。"""

    name = Source.POLICY

    def __init__(self, script=None, q=None, grip=0.02):
        self.script = dict(script or {})
        self.q = np.zeros(7) if q is None else np.asarray(q, np.float64)
        self.grip = grip
        self.resets = 0
        self.calls: list[int] = []

    def reset(self):
        self.resets += 1

    def next_target(self, tick, snap):
        self.calls.append(tick)
        v = self.script.get(tick, "q")
        if v is STARVED or v is None:
            return v
        return TargetSample(tick=tick, target=JointTarget(q=self.q.copy(), gripper=self.grip), source=Source.POLICY,
                            step=None, model_action=None)


def _snap(q, tick=0, grip=0.05):
    """从臂快照; 夹爪默认 = FakeLeader 默认夹爪 (夹爪已对齐, P3-R2 检查通过)。"""
    return SimpleNamespace(tick=tick, arm=SimpleNamespace(value=ArmState(q=np.asarray(q, np.float64), gripper=grip,
                                                                          status={})))


def _ev(sink, kind):
    return [e for e in sink.events if e.kind == kind]


def _arb(leader, policy=None, clock=None, **kw):
    clock = clock or FakeClock()
    sink = ListSink()
    state = SafetyState(sink, clock)
    tel = TeleopSource(leader, sink, clock=clock)
    pol = policy or ScriptPolicy()
    arb = Arbiter({Source.POLICY: pol, Source.TELEOP: tel, Source.HOLD: HoldSource()}, Source.POLICY, state,
                  hold_after=3, sink=sink, dt=DT, **kw)
    return arb, sink, state, tel, pol


def _send(arb, s):
    arb.note_sent(s.target)
    return s


# ---------------------------------------------------------------- TeleopSource
def test_teleop_source_forwards_leader_joints_and_gripper():
    q = np.arange(7) * 0.1
    tel = TeleopSource(FakeLeader(q, grip=0.033), ListSink())
    assert tel.name is Source.TELEOP
    s = tel.next_target(4, _snap(np.zeros(7)))
    assert s.source is Source.TELEOP and s.tick == 4 and s.step is None and s.model_action is None
    np.testing.assert_array_equal(s.target.q, q)
    assert s.target.gripper == 0.033
    assert tel.leader_error(_snap(q + np.r_[0, 0, 0.2, 0, 0, -0.3, 0])) == pytest.approx(0.3)


def test_teleop_lost_once_per_loss_episode_and_returns_none():
    leader = FakeLeader(np.zeros(7))
    sink = ListSink()
    tel = TeleopSource(leader, sink)
    leader.fail = "stale"
    assert [tel.next_target(k, _snap(np.zeros(7))) for k in range(5)] == [None] * 5
    assert len(_ev(sink, "teleop_lost")) == 1 and "stale" in _ev(sink, "teleop_lost")[0].data["error"]
    tel.reset()  # resume 时 reset 不重开丢失段 (仍丢失则不重复报)
    assert tel.next_target(5, _snap(np.zeros(7))) is None
    assert len(_ev(sink, "teleop_lost")) == 1
    leader.fail = None
    assert tel.next_target(6, _snap(np.zeros(7))) is not None
    assert len(_ev(sink, "teleop_recovered")) == 1
    leader.fail = "stale again"
    tel.next_target(7, _snap(np.zeros(7)))
    assert len(_ev(sink, "teleop_lost")) == 2  # 新的一段丢失


# ---------------------------------------------------------------- 对齐 (Review Focus 3)
def test_takeover_misaligned_10deg_rejected_force_switches():
    follower = np.zeros(7)
    leader = FakeLeader(follower + np.r_[0, 0, 0, 10 * DEG, 0, 0, 0])
    arb, sink, state, tel, pol = _arb(leader)
    snap = _snap(follower)
    _send(arb, arb.select(0, snap))
    assert arb.switch(Source.TELEOP, blend_s=0.5, align_tol_rad=5 * DEG, snap=snap) is False
    assert arb.active is Source.POLICY
    mis = _ev(sink, "teleop_misaligned")
    assert len(mis) == 1 and mis[0].data["err_deg"] == pytest.approx(10.0) and mis[0].data["tol_deg"] == pytest.approx(5.0)
    assert not _ev(sink, "source_switch")
    assert arb.select(1, snap).source is Source.POLICY  # 什么都没变
    assert arb.switch(Source.TELEOP, blend_s=0.0, align_tol_rad=5 * DEG, force=True, snap=snap) is True
    assert arb.active is Source.TELEOP
    sw = _ev(sink, "source_switch")
    assert len(sw) == 1 and sw[0].data["from"] == "policy" and sw[0].data["to"] == "teleop" and sw[0].data["blend_s"] == 0.0
    assert sw[0].data["forced"] is True


def test_takeover_within_tol_switches_and_unreadable_leader_rejected():
    leader = FakeLeader(np.r_[3 * DEG, 0, 0, 0, 0, 0, 0])
    arb, sink, state, tel, pol = _arb(leader)
    snap = _snap(np.zeros(7))
    leader.fail = "never received"
    assert arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=snap) is False
    assert _ev(sink, "teleop_misaligned")[0].data["err_deg"] is None
    leader.fail = None
    assert arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=snap) is True


# ---------------------------------------------------------------- 混合过渡
def test_blend_05s_at_30hz_is_exact_linear_interp_for_15_ticks_then_teleop():
    q_from = np.r_[0.1, -0.2, 0.3, 0.0, 0.5, 0.0, -0.1]
    q_lead = q_from + np.r_[0.04, 0.0, -0.02, 0.03, 0.0, 0.01, 0.0]
    leader = FakeLeader(q_lead, grip=0.07)
    pol = ScriptPolicy(q=q_from, grip=0.01)
    arb, sink, state, tel, _ = _arb(leader, policy=pol)
    snap = _snap(q_from)
    _send(arb, arb.select(0, snap))  # 最后下发 = q_from (策略)
    assert arb.switch(Source.TELEOP, blend_s=0.5, align_tol_rad=5 * DEG, snap=snap) is True
    out = [_send(arb, arb.select(k, snap)) for k in range(1, 18)]
    for k in range(1, 16):
        s = out[k - 1]
        w = k / 15.0
        assert s.source is Source.BLEND
        np.testing.assert_array_equal(s.target.q, (1 - w) * q_from + w * q_lead)
        assert s.target.gripper == 0.07  # 夹爪不混合: 直接取目标来源 (同 P2-R4 blend_gripper=False)
    assert all(s.source is Source.TELEOP for s in out[15:])
    np.testing.assert_array_equal(out[15].target.q, q_lead)
    sw = _ev(sink, "source_switch")[0].data
    assert sw["blend_s"] == 0.5 and sw["blend_ticks"] == 15


def test_blend_from_is_last_sent_not_measured():
    q_sent = np.full(7, 0.2)
    leader = FakeLeader(np.full(7, 0.25))
    arb, *_ = _arb(leader, policy=ScriptPolicy(q=q_sent))
    _send(arb, arb.select(0, _snap(q_sent)))
    snap_drift = _snap(np.full(7, 0.23))  # 实测已偏离最后下发 (臂在追目标)
    assert arb.switch(Source.TELEOP, blend_s=0.1, align_tol_rad=5 * DEG, snap=snap_drift)
    s = arb.select(1, snap_drift)
    np.testing.assert_allclose(s.target.q, (2 / 3) * q_sent + (1 / 3) * np.full(7, 0.25))


def test_leader_lost_during_blend_aborts_to_hold_frozen_last_sent():
    q0 = np.zeros(7)
    leader = FakeLeader(np.full(7, 2 * DEG))
    arb, sink, state, tel, pol = _arb(leader, policy=ScriptPolicy(q=q0))
    snap = _snap(q0)
    _send(arb, arb.select(0, snap))
    arb.switch(Source.TELEOP, blend_s=0.5, align_tol_rad=5 * DEG, snap=snap)
    b1 = _send(arb, arb.select(1, snap))
    b2 = _send(arb, arb.select(2, snap))
    assert b2.source is Source.BLEND
    leader.fail = "stale"
    h = [_send(arb, arb.select(k, snap)) for k in range(3, 6)]
    assert all(s.source is Source.HOLD for s in h)
    for s in h:
        np.testing.assert_array_equal(s.target.q, b2.target.q)  # 冻结 = 最后下发 (混合中途值)
    assert len(_ev(sink, "teleop_lost")) == 1 and len(_ev(sink, "blend_aborted")) == 1
    assert state.mode is SafetyMode.HOLD  # 连续 3 拍无目标 -> 安全 HOLD (Review Focus 2)
    leader.fail = None
    assert arb.select(6, snap).source is Source.HOLD  # 不自动恢复转发
    assert b1.source is Source.BLEND


def test_stale_leader_via_nero_leader_arm_goes_hold_with_teleop_lost():
    q0 = np.zeros(7)
    sn = FakeSniffer(q0 + 1 * DEG)
    arb, sink, state, tel, pol = _arb(NeroLeaderArm(sn, stale_s=0.1), policy=ScriptPolicy(q=q0))
    snap = _snap(q0)
    _send(arb, arb.select(0, snap))
    assert arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=snap)
    s1 = _send(arb, arb.select(1, snap))
    assert s1.source is Source.TELEOP
    sn.age_s = 0.5  # 主臂帧突然停止 (断电 / 线松)
    for k in range(2, 6):
        s = _send(arb, arb.select(k, snap))
        assert s.source is Source.HOLD
        np.testing.assert_array_equal(s.target.q, s1.target.q)  # 不再转发最后的主臂读数, 冻结最后下发
    assert len(_ev(sink, "teleop_lost")) == 1
    assert state.mode is SafetyMode.HOLD


# ---------------------------------------------------------------- 整环: 混合过渡仍过安全链限速
class _Logger:
    def __init__(self):
        self.events, self.ticks = [], []

    def emit(self, ev):
        self.events.append(ev)

    def add_frame(self, high, wrist):
        pass

    def log_tick(self, rec):
        self.ticks.append(rec)

    def close(self, status, error=None, extra=None):
        pass


class Script:
    def __init__(self, script):
        self.script, self.n = script, 0

    def poll(self):
        evs = self.script.get(self.n, [])
        self.n += 1
        return [InterventionEvent(t=0.0, key="", action=a, data=dict(d)) for a, d in evs]


def _loop(chunks, script, leader_q_fn, client=None, overrides=(), leader_grip=0.05):
    clock = FakeClock()
    prof = load_profile("bench_ref", list(overrides))
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    client = client or FakePolicyClient(chunks, clock=clock)
    rec = _Logger()
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock, record=rec,
                         intervention=Script(script), probe=False)
    leader = FakeLeader(leader_q_fn(arm.read().q), grip=leader_grip)
    arb = loop.parts.arbiter
    arb.sources[Source.TELEOP] = teleop_source_from_profile(leader, prof, rec, clock=clock)
    return loop, arm, client, rec, leader


def _chunk(deg=1.0, rows=8, grip_mm=40.0):
    c = np.zeros((rows, 8), np.float32)
    c[:, 0] = deg
    c[:, 7] = grip_mm
    return c


def test_loop_blend_big_jump_is_still_rate_limited_8deg_per_tick():
    jump = np.r_[40 * DEG, 0, -30 * DEG, 0, 0, 0, 0]
    script = {3: [("takeover", {"force": True})]}
    loop, arm, client, rec, leader = _loop([_chunk(0.0)], script, lambda q: q + jump)
    loop.parts.arbiter.teleop_blend_s = 0.1  # 3 拍走 40° -> 未限速时每拍 13.3°
    loop.run(max_steps=20)
    sent = np.array([c[1] for c in arm.commands if c[0] == "move_j"])
    steps = np.abs(np.diff(sent, axis=0)).max(axis=1)
    assert steps.max() <= 8 * DEG * (1 + 1e-9)
    srcs = [r.source for r in rec.ticks]
    assert srcs[:3] == ["policy"] * 3 and srcs[3:6] == ["blend"] * 3 and srcs[6] == "teleop"
    assert any("rate_limit:j1" in r.safety_changes for r in rec.ticks[3:6])
    np.testing.assert_allclose(sent[-1], leader.q, atol=1e-9)  # 限速后最终追上主臂


def test_loop_handback_resets_policy_and_requests_new_chunk_next_tick():
    chunks = [_chunk(1.0), _chunk(2.0), _chunk(3.0)]
    script = {3: [("takeover", {"force": True})], 10: [("handback", {})]}
    loop, arm, client, rec, leader = _loop(chunks, script, lambda q: q)
    loop.parts.arbiter.teleop_blend_s = 0.0
    loop.run(max_steps=16)
    assert [r.tick for r in client.requests] == [0, 10]  # 接管期间不推理; handback 当拍发新请求
    srcs = [r.source for r in rec.ticks]
    assert srcs[:3] == ["policy"] * 3 and srcs[3:10] == ["teleop"] * 7 and srcs[10:] == ["policy"] * 6
    assert (rec.ticks[10].chunk_id, rec.ticks[10].chunk_index) == (1, 0)  # 新块从第 0 步, 不续用接管前的旧块


# ---------------------------------------------------------------- handback 与饥饿 / 死分发器
def test_handback_holds_from_target_while_starved_then_blends():
    q_t = np.full(7, 0.1)
    q_p = np.full(7, 0.13)
    leader = FakeLeader(q_t)
    pol = ScriptPolicy(script={2: STARVED, 3: STARVED, 4: STARVED}, q=q_p)
    arb, sink, state, tel, _ = _arb(leader, policy=pol, )
    snap = _snap(q_t)
    arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=snap)
    s1 = _send(arb, arb.select(1, snap))
    assert s1.source is Source.TELEOP
    resets = pol.resets
    assert arb.switch(Source.POLICY, blend_s=0.1, snap=snap) is True
    assert pol.resets == resets + 1  # handback reset 策略来源 (旧块作废)
    for k in (2, 3, 4):
        s = _send(arb, arb.select(k, snap))
        assert s.source is Source.HOLD and arb.starved_tick == k
        np.testing.assert_array_equal(s.target.q, q_t)  # 饥饿期保持 from (不前进混合权重)
        assert s.target.gripper == 0.05
    bl = [_send(arb, arb.select(k, snap)) for k in (5, 6, 7)]
    for i, s in enumerate(bl, start=1):
        assert s.source is Source.BLEND
        np.testing.assert_allclose(s.target.q, (1 - i / 3) * q_t + (i / 3) * q_p)
        assert s.target.gripper == 0.02
    assert arb.select(8, snap).source is Source.POLICY
    assert not [e for e in sink.events if e.kind == "fault"]


def test_handback_with_dead_dispatcher_stays_dead_and_holds():
    clock = FakeClock()
    sink = ListSink()
    disp = ThreadDispatcher(FakePolicyClient([_chunk()], clock=clock), clock, timeout_s=1.0)
    disp.dead = True  # worker_stuck 之后
    contract = SimpleNamespace(encode=lambda snap, p, c: {}, decode=lambda a: [])
    pol = PolicySource(None, contract, SyncExecutor(8), "p", clock, sink, dispatcher=disp)
    state = SafetyState(sink, clock)
    tel = TeleopSource(FakeLeader(np.zeros(7)), sink, clock=clock)
    arb = Arbiter({Source.POLICY: pol, Source.TELEOP: tel}, Source.TELEOP, state, sink=sink, dt=DT)
    snap = _snap(np.zeros(7))
    _send(arb, arb.select(0, snap))
    try:
        assert arb.switch(Source.POLICY, blend_s=0.5, snap=snap) is True
        out = [_send(arb, arb.select(k, snap)) for k in range(1, 5)]
    finally:
        disp.close()
    assert disp.dead is True
    assert all(s.source is Source.HOLD for s in out)  # 不复活: 分发器失效 -> 无目标 -> 故障 -> HOLD (同今天)
    assert state.mode is SafetyMode.HOLD
    assert len(_ev(sink, "blend_aborted")) == 1


# ---------------------------------------------------------------- 安全态交互
def test_switch_in_fault_rejected():
    arb, sink, state, tel, pol = _arb(FakeLeader(np.zeros(7)))
    state.fault("x")
    assert arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=_snap(np.zeros(7))) is False
    assert arb.active is Source.POLICY
    assert _ev(sink, "source_switch_rejected")[0].data["reason"] == "safety_fault"
    assert arb.select(0, _snap(np.zeros(7))).source is Source.HOLD


def test_switch_in_hold_is_queued_until_resume_and_never_bypasses_hold():
    q0 = np.zeros(7)
    leader = FakeLeader(q0 + 1 * DEG)
    arb, sink, state, tel, pol = _arb(leader, policy=ScriptPolicy(q=q0))
    snap = _snap(q0)
    _send(arb, arb.select(0, snap))
    state.hold("operator")
    assert arb.switch(Source.TELEOP, blend_s=0.0, align_tol_rad=5 * DEG, snap=snap) is False
    assert len(_ev(sink, "source_switch_queued")) == 1
    assert arb.active is Source.POLICY
    for k in range(1, 4):
        assert _send(arb, arb.select(k, snap)).source is Source.HOLD  # 仍在 HOLD: 主臂不下发
    state.resume()
    arb.reset()  # = 控制循环 _on_resume
    s = arb.select(4, snap)
    assert s.source is Source.TELEOP and arb.active is Source.TELEOP
    assert pol.calls == [0]  # resume 后策略没有偷跑一拍


def test_queued_takeover_misaligned_at_resume_returns_to_hold():
    q0 = np.zeros(7)
    leader = FakeLeader(q0 + 1 * DEG)
    arb, sink, state, tel, pol = _arb(leader, policy=ScriptPolicy(q=q0))
    snap = _snap(q0)
    _send(arb, arb.select(0, snap))
    state.hold("operator")
    arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=snap)
    leader.q = q0 + 20 * DEG  # 排队后操作员把主臂挪远了
    state.resume()
    arb.reset()
    s = arb.select(1, snap)
    assert s.source is Source.HOLD and state.mode is SafetyMode.HOLD
    assert arb.active is Source.POLICY and pol.calls == [0]
    assert len(_ev(sink, "teleop_misaligned")) == 1


def test_queued_switch_dropped_on_fault():
    arb, sink, state, tel, pol = _arb(FakeLeader(np.zeros(7)))
    snap = _snap(np.zeros(7))
    state.hold("operator")
    arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=snap)
    state.fault("boom")
    arb.select(0, snap)
    state.clear()
    state.resume()
    arb.reset()
    assert arb.select(1, snap).source is Source.POLICY
    assert len(_ev(sink, "source_switch_dropped")) == 1


def test_resume_while_teleop_active_rechecks_alignment_and_blends():
    q0 = np.zeros(7)
    leader = FakeLeader(q0 + 1 * DEG)
    arb, sink, state, tel, pol = _arb(leader, policy=ScriptPolicy(q=q0), teleop_blend_s=0.1)
    snap = _snap(q0)
    arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=snap)
    _send(arb, arb.select(0, snap))
    state.hold("operator")
    _send(arb, arb.select(1, snap))
    leader.q = q0 + 3 * DEG
    state.resume()
    arb.reset()
    out = [arb.select(k, snap).source for k in range(2, 6)]
    assert out == [Source.BLEND] * 3 + [Source.TELEOP]
    leader.q = q0 + 30 * DEG
    state.hold("operator")
    arb.select(6, snap)
    state.resume()
    arb.reset()
    assert arb.select(7, snap).source is Source.HOLD and state.mode is SafetyMode.HOLD  # 主臂离太远: 不恢复转发


# ---------------------------------------------------------------- 干预映射 / 配置
def test_takeover_without_teleop_source_is_rejected_not_crash():
    sink = ListSink()
    state = SafetyState(sink, FakeClock())
    arb = Arbiter({Source.POLICY: ScriptPolicy()}, Source.POLICY, state, sink=sink)
    arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 0, _snap(np.zeros(7)))
    assert arb.active is Source.POLICY
    assert _ev(sink, "source_switch_rejected")[0].data["reason"] == "teleop_not_configured"
    arb.on_intervention(InterventionEvent(t=0.0, key="z", action="hold"), 0, _snap(np.zeros(7)))  # 其他动作忽略


def test_takeover_uses_default_5deg_tol_and_handback_maps_to_policy():
    q0 = np.zeros(7)
    leader = FakeLeader(q0 + 6 * DEG)
    arb, sink, state, tel, pol = _arb(leader)
    snap = _snap(q0)
    arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 0, snap)
    assert arb.active is Source.POLICY and len(_ev(sink, "teleop_misaligned")) == 1
    leader.q = q0 + 4 * DEG
    arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 1, snap)
    assert arb.active is Source.TELEOP
    assert _ev(sink, "source_switch")[-1].data["blend_s"] == 0.5
    arb.on_intervention(InterventionEvent(t=0.0, key="b", action="handback"), 2, snap)
    assert arb.active is Source.POLICY and pol.resets == 1


def test_teleop_cfg_defaults_and_keymap():
    c = TeleopCfg()
    assert (c.enabled, c.blend_s, c.align_tol_deg) == (False, 0.5, 5.0)
    assert (c.align_tol_gripper_mm, c.leader_gripper_scale, c.pending_ttl_s) == (10.0, 1.0, 10.0)
    assert load_profile("bench_ref").teleop == TeleopCfg()
    km = InterventionCfg().keymap
    assert tuple(km["t"]) == ("takeover", {}) and tuple(km["b"]) == ("handback", {})
    with pytest.raises(Exception):
        TeleopCfg(blend_s=-1.0)
    with pytest.raises(Exception):
        TeleopCfg(align_tol_deg=0.0)


# ================================================================ fix round 1
def test_takeover_refused_when_follower_closed_and_leader_open_p3r2():
    q0 = np.zeros(7)
    leader = FakeLeader(q0, grip=0.08)  # 主臂夹爪张开
    arb, sink, state, tel, pol = _arb(leader)
    snap = _snap(q0, grip=0.0)          # 从臂夹爪闭合 (夹着海绵)
    arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 0, snap)
    assert arb.active is Source.POLICY
    mis = _ev(sink, "teleop_misaligned")
    assert len(mis) == 1 and mis[0].data["grip_err_mm"] == pytest.approx(80.0)
    assert mis[0].data["err_deg"] == pytest.approx(0.0) and mis[0].data["tol_grip_mm"] == pytest.approx(10.0)
    arb.on_intervention(InterventionEvent(t=0.0, key="T", action="takeover", data={"force": True}), 1, snap)
    assert arb.active is Source.TELEOP  # force 覆盖


def test_takeover_refused_when_follower_gripper_unknown():
    arb, sink, *_ = _arb(FakeLeader(np.zeros(7)))
    arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 0, _snap(np.zeros(7), grip=None))
    assert arb.active is Source.POLICY and _ev(sink, "teleop_misaligned")[0].data["grip_err_mm"] is None


def test_resume_realign_checks_gripper_too():
    q0 = np.zeros(7)
    leader = FakeLeader(q0, grip=0.05)
    arb, sink, state, tel, pol = _arb(leader, policy=ScriptPolicy(q=q0), teleop_blend_s=0.0)
    snap = _snap(q0)
    arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 0, snap)
    assert arb.active is Source.TELEOP
    _send(arb, arb.select(0, snap))
    state.hold("operator")
    arb.select(1, snap)
    leader.grip = 0.0  # HOLD 期间主臂夹爪被捏合
    state.resume()
    arb.reset()
    assert arb.select(2, snap).source is Source.HOLD and state.mode is SafetyMode.HOLD
    assert _ev(sink, "teleop_misaligned")[-1].data["grip_err_mm"] == pytest.approx(50.0)


def test_leader_gripper_scale_and_clip_to_safety_limits():
    tel = TeleopSource(FakeLeader(np.zeros(7), grip=0.1), ListSink(), gripper_scale=0.76, gripper_limits_m=(0.0, 0.08))
    assert tel.next_target(0, _snap(np.zeros(7))).target.gripper == pytest.approx(0.076)
    assert tel.gripper_error(_snap(np.zeros(7), grip=0.07)) == pytest.approx(0.006)  # 对齐检查也用换算后的值
    tel2 = TeleopSource(FakeLeader(np.zeros(7), grip=0.1), ListSink(), gripper_scale=2.0, gripper_limits_m=(0.0, 0.08))
    assert tel2.next_target(0, _snap(np.zeros(7))).target.gripper == 0.08  # 裁到安全链夹爪限位
    tel3 = teleop_source_from_profile(FakeLeader(np.zeros(7), grip=0.05),
                                      load_profile("bench_ref", ["teleop.leader_gripper_scale=0.5"]), ListSink())
    assert tel3.next_target(0, _snap(np.zeros(7))).target.gripper == pytest.approx(0.025)
    with pytest.raises(ValueError):
        TeleopSource(FakeLeader(np.zeros(7)), ListSink(), gripper_scale=0.0)


def test_shapers_pass_teleop_and_blend_to_teleop_bit_identical():
    shapers = "policy.shapers=[gripper_latch,hover_force_close,intervention_bias]"
    jump = np.r_[0, 0, 0, 0, 0, 0, 2 * DEG]
    script = {1: [("bias:j7:+", {}), ("force_close", {})],
              3: [("takeover", {"force": True})]}
    loop, arm, client, rec, leader = _loop([_chunk(0.0)], script, lambda q: q + jump, overrides=[shapers],
                                           leader_grip=0.004)  # 低于 latch 阈值, 且 force_close/bias 已挂起
    assert [type(s).__name__ for s in loop.parts.shapers] == ["GripperLatch", "HoverForceClose", "InterventionBias"]
    loop.parts.arbiter.teleop_blend_s = 0.1
    loop.run(max_steps=14)
    srcs = [r.source for r in rec.ticks]
    assert srcs[3:6] == ["blend"] * 3 and set(srcs[6:]) == {"teleop"}
    frm = rec.ticks[2].safe_q
    for i, r in enumerate(rec.ticks[3:6], start=1):  # BLEND 朝 TELEOP: 修饰器不动
        w = i / 3
        np.testing.assert_array_equal(r.target_q, (1 - w) * frm + w * leader.q)
        assert r.target_grip == 0.004
    for r in rec.ticks[6:]:
        np.testing.assert_array_equal(r.target_q, leader.q)
        assert r.target_grip == 0.004
    # 对照: 同样的修饰器在策略拍确实生效 (bias / force_close 改了策略目标)
    assert rec.ticks[2].target_grip != rec.ticks[0].target_grip or not np.array_equal(rec.ticks[2].target_q,
                                                                                      rec.ticks[0].target_q)


def test_queued_switch_drops_force_and_rechecks_at_resume():
    q0 = np.zeros(7)
    leader = FakeLeader(q0 + 20 * DEG)
    arb, sink, state, tel, pol = _arb(leader, policy=ScriptPolicy(q=q0))
    snap = _snap(q0)
    _send(arb, arb.select(0, snap))
    state.hold("operator")
    assert arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, force=True, snap=snap) is False
    assert _ev(sink, "source_switch_queued")[0].data["force_dropped"] is True
    state.resume()
    arb.reset()
    assert arb.select(1, snap).source is Source.HOLD and state.mode is SafetyMode.HOLD
    assert arb.active is Source.POLICY and len(_ev(sink, "teleop_misaligned")) == 1


def test_queued_switch_expires_after_ttl():
    clock = FakeClock()
    arb, sink, state, tel, pol = _arb(FakeLeader(np.zeros(7)), clock=clock, pending_ttl_s=10.0)
    snap = _snap(np.zeros(7))
    state.hold("operator")
    arb.switch(Source.TELEOP, align_tol_rad=5 * DEG, snap=snap)
    clock.sleep_until(9.0)
    arb.select(0, snap)
    assert not _ev(sink, "source_switch_expired")
    clock.sleep_until(10.5)
    arb.select(1, snap)
    exp = _ev(sink, "source_switch_expired")
    assert len(exp) == 1 and exp[0].data["to"] == "teleop"
    state.resume()
    arb.reset()
    assert arb.select(2, snap).source is Source.POLICY


def test_handback_waiting_emitted_once_with_console_line(capsys):
    q = np.full(7, 0.1)
    pol = ScriptPolicy(script={2: STARVED, 3: STARVED}, q=q)
    arb, sink, state, tel, _ = _arb(FakeLeader(q), policy=pol)
    snap = _snap(q)
    arb.switch(Source.TELEOP, snap=snap)
    _send(arb, arb.select(1, snap))
    arb.switch(Source.POLICY, blend_s=0.0, snap=snap)
    for k in (2, 3, 4):
        _send(arb, arb.select(k, snap))
    assert len(_ev(sink, "handback_waiting")) == 1
    assert "handback" in capsys.readouterr().out


def test_rejected_switch_prints_console_line(capsys):
    sink = ListSink()
    arb = Arbiter({Source.POLICY: ScriptPolicy()}, Source.POLICY, SafetyState(sink, FakeClock()), sink=sink)
    arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 0, _snap(np.zeros(7)))
    assert "teleop_not_configured" in capsys.readouterr().out
    arb2, *_ = _arb(FakeLeader(np.full(7, 30 * DEG)))
    arb2.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 0, _snap(np.zeros(7)))
    assert "未对齐" in capsys.readouterr().out


def test_switch_to_hold_rejected():
    arb, sink, *_ = _arb(FakeLeader(np.zeros(7)))
    assert arb.switch(Source.HOLD) is False
    assert arb.active is Source.POLICY
    assert _ev(sink, "source_switch_rejected")[0].data["reason"] == "hold_not_switchable"


def test_dt_required_for_blend_and_derived_from_profile_hz():
    sink = ListSink()
    state = SafetyState(sink, FakeClock())
    tel = TeleopSource(FakeLeader(np.zeros(7)), sink)
    with pytest.raises(ConfigError):
        Arbiter({Source.POLICY: ScriptPolicy(), Source.TELEOP: tel}, Source.POLICY, state)
    arb = Arbiter({Source.POLICY: ScriptPolicy()}, Source.POLICY, state)
    arb.sources[Source.TELEOP] = tel
    with pytest.raises(ConfigError):
        arb.switch(Source.TELEOP, blend_s=0.5)
    kw = arbiter_teleop_kwargs(load_profile("bench_ref", ["control.hz=15"]))
    assert kw["dt"] == pytest.approx(1 / 15) and kw["teleop_align_tol_grip_m"] == pytest.approx(0.010)


# ---------------------------------------------------------------- final fix wave #2: 接管期间修饰器状态不残留
def test_hover_active_before_takeover_does_not_force_close_after_handback():
    """hover 触发 (闭爪) -> takeover -> handback: 交还后 on_resume (P2-R2) 清掉 active, 不再强制闭爪。"""
    shapers = "policy.shapers=[hover_force_close]"
    params = "policy.shaper_params.hover_force_close={trigger_s: 0.2}"  # 6 拍静止张爪即触发
    chunks = [_chunk(0.0, grip_mm=40.0)] * 4
    script = {6: [("takeover", {"force": True})], 12: [("handback", {})]}
    loop, arm, client, rec, leader = _loop(chunks, script, lambda q: q, overrides=[shapers, params])
    loop.parts.arbiter.teleop_blend_s = 0.0
    loop.run(max_steps=15)
    hover = loop.parts.shapers[0]
    assert rec.ticks[5].target_grip == 0.0                   # 接管前已触发强制闭爪
    srcs = [r.source for r in rec.ticks]
    assert srcs[12:] == ["policy"] * 3
    assert [r.target_grip for r in rec.ticks[12:15]] == [pytest.approx(0.040)] * 3   # 交还后不闭爪 (计数从 0 起)
    assert not hover.active
    assert any(e.kind == "shaper" and e.data["what"] == "resume" and e.data["name"] == "hover_force_close"
               for e in rec.events)


def test_hover_descend_in_progress_cancelled_by_handback():
    tgt = [0.0, 8.0, 0.0, 30.0, 0.0, 0.0, 20.0, 15.0]  # deg / mm, 关节限位内
    shapers = "policy.shapers=[hover_force_close]"
    params = f"policy.shaper_params.hover_force_close={{trigger_s: 0.1, descend_target: {tgt}}}"
    chunks = [_chunk(0.0, grip_mm=40.0)] * 4
    script = {7: [("takeover", {"force": True})], 12: [("handback", {})]}
    loop, arm, client, rec, leader = _loop(chunks, script, lambda q: q, overrides=[shapers, params])
    loop.parts.arbiter.teleop_blend_s = 0.0
    loop.run(max_steps=15)
    assert np.abs(rec.ticks[6].target_q).max() > 0.0        # 接管前正在下扎
    for r in rec.ticks[12:15]:                                # 交还后跟策略 (全 0), 不继续朝 descend_target
        np.testing.assert_allclose(r.target_q, 0.0, atol=1e-12)
        assert r.target_grip == pytest.approx(0.040)


def test_gripper_latch_cancelled_by_handback():
    shapers = "policy.shapers=[gripper_latch]"
    chunks = [_chunk(0.0, grip_mm=10.0), _chunk(0.0, grip_mm=40.0), _chunk(0.0, grip_mm=40.0)]  # 10 mm > release 8 mm: 不提前释放
    script = {5: [("takeover", {"force": True})], 10: [("handback", {})]}
    loop, arm, client, rec, leader = _loop(chunks, script, lambda q: q, overrides=[shapers])
    loop.parts.arbiter.teleop_blend_s = 0.0
    loop.run(max_steps=13)
    assert rec.ticks[4].target_grip == pytest.approx(0.010)  # 接管前 latch 已锁
    assert [r.target_grip for r in rec.ticks[10:13]] == [pytest.approx(0.040)] * 3  # 交还后不再锁在 10 mm


def test_bias_pressed_during_teleop_applies_after_handback_with_ramp():
    """P2-R2: 接管期间按的偏置键 = 操作员意图, 交还后保留并按 ramp (默认 3°/拍) 叠上, 不跳变。"""
    shapers = "policy.shapers=[intervention_bias]"
    chunks = [_chunk(0.0)] * 3
    script = {3: [("takeover", {"force": True})], 5: [("bias:j7:+", {})], 8: [("handback", {})]}
    loop, arm, client, rec, leader = _loop(chunks, script, lambda q: q, overrides=[shapers])
    loop.parts.arbiter.teleop_blend_s = 0.0
    loop.run(max_steps=12)
    for r in rec.ticks[3:8]:
        assert r.source == "teleop"
        np.testing.assert_array_equal(r.target_q, leader.q)   # 接管中不叠偏置
    j7 = [r.target_q[6] for r in rec.ticks[8:11]]
    assert j7 == [pytest.approx(3 * DEG), pytest.approx(5 * DEG), pytest.approx(5 * DEG)]


# ================================================================ 11-22 夹爪对齐参考 = 最后下发命令
def test_grip_ref_command_aligns_against_last_sent_not_reading():
    """夹着充电头: 模型命令 7 mm, 实测 19 mm。command 模式下主臂扳机在 7 mm 即可接管 (命令不跳);
    reading 模式 (旧) 下同样的主臂会被拒 (差 12 mm > 10 mm)。"""
    q0 = np.zeros(7)
    for mode, ok in (("command", True), ("reading", False)):
        leader = FakeLeader(q0, grip=0.007)
        arb, sink, state, tel, pol = _arb(leader, policy=ScriptPolicy(q=q0, grip=0.007), teleop_align_grip_ref=mode)
        snap = _snap(q0, grip=0.019)
        _send(arb, arb.select(0, snap))
        assert arb.grip_align_ref() == (pytest.approx(0.007) if mode == "command" else None)
        arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 1, snap)
        assert (arb.active is Source.TELEOP) is ok, mode


def test_grip_ref_command_falls_back_to_reading_before_first_send():
    arb, sink, *_ = _arb(FakeLeader(np.zeros(7), grip=0.05), teleop_align_grip_ref="command")
    assert arb.grip_align_ref() is None   # 没下发过 -> 用实测 (_snap 默认 0.05, 对齐)
    arb.on_intervention(InterventionEvent(t=0.0, key="t", action="takeover"), 0, _snap(np.zeros(7)))
    assert arb.active is Source.TELEOP
    with pytest.raises(ConfigError):
        _arb(FakeLeader(np.zeros(7)), teleop_align_grip_ref="bogus")

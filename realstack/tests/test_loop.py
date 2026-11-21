"""ControlLoop 单元测试 (FakeArm + FakeCamera + FakePolicyClient + FakeClock)。

对标: openpi runtime.Runtime / LeRobot record_loop 的行为 (定拍, 一块用满再推理); 差异: 无。
"""
from functools import partial
import math

import numpy as np
import pytest

from realstack.apps.run import assemble_loop
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.core.events import InterventionEvent
from realstack.eval.record import RunRecord
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.policy.fake_client import FakePolicyClient as _FakePolicyClient
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyMode
from realstack.safety.watchdog import Watchdog

# D27 严格 (11-16): 这里的假 server 扮演已部署的 agilex_b8 服务, 必须在 metadata 里声明 wire_units
FakePolicyClient = partial(_FakePolicyClient, wire_units="deg_mm")

H = 8


class ListLogger:
    """内存 TickLogger。"""

    def __init__(self):
        self.events, self.ticks, self.frames, self.closed = [], [], 0, None

    def emit(self, ev):
        self.events.append(ev)

    def add_frame(self, high, wrist):
        self.frames += 1

    def log_tick(self, rec):
        self.ticks.append(rec)

    def close(self, status, error=None, extra=None):
        self.closed = (status, error)
        self.extra = extra


class ScriptedIntervention:
    def __init__(self, script: dict):
        self.script, self.n = script, 0

    def poll(self):
        evs = self.script.get(self.n, [])
        self.n += 1
        return [InterventionEvent(t=0.0, key="", action=a) for a in evs]


def _chunk(deg=1.0, rows=H, grip_mm=40.0):
    c = np.zeros((rows, 8), np.float32)
    c[:, 0] = deg
    c[:, 7] = grip_mm
    return c


def _make(client_chunks, record=None, intervention=None, clock=None, client=None):
    clock = clock or FakeClock()
    prof = load_profile("bench_ref")
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    client = client or FakePolicyClient(client_chunks, clock=clock)
    rec = record if record is not None else ListLogger()
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock,
                         record=rec, intervention=intervention, probe=False)
    return loop, arm, client, rec


def _move_j(arm):
    return [c[1] for c in arm.commands if c[0] == "move_j"]


def test_infer_count_is_ceil_ticks_over_horizon():
    loop, arm, client, rec = _make([_chunk()])
    assert loop.run(max_steps=30) == "ok"
    assert len(client.requests) == math.ceil(30 / H)
    assert len(_move_j(arm)) == 30
    assert len(rec.ticks) == 30 and rec.frames == 30
    assert rec.closed == ("ok", None)
    assert [r.source for r in rec.ticks] == ["policy"] * 30


def _drift_after(arm, start_read: int, step_rad: float = 0.01):
    """从第 start_read 次 read 起, 实测 q 每次读都多漂 step_rad (模拟 HOLD 期间臂被推/下垂)。"""
    orig, n = arm.read, {"k": 0}

    def read():
        st = orig()
        n["k"] += 1
        extra = max(0, n["k"] - start_read) * step_rad
        return type(st)(q=st.q + extra, gripper=st.gripper, status=st.status)

    arm.read = read


def test_hold_sends_frozen_last_sent_target_r17():
    loop, arm, client, rec = _make([_chunk(5.0, grip_mm=12.0)], intervention=ScriptedIntervention({10: ["hold"]}))
    _drift_after(arm, start_read=11)  # 启动读 1 次 + tick0..9 各 1 次 -> HOLD 期间实测一直在漂
    assert loop.run(max_steps=20) == "hold"
    sent = _move_j(arm)
    grips = [c[1] for c in loop.parts.motion.gripper.commands if c[0] == "write"]
    last_policy_q, last_policy_g = rec.ticks[9].safe_q, rec.ticks[9].safe_grip
    hold = rec.ticks[10:]
    assert all(r.source == "hold" and r.safety_mode == "HOLD" for r in hold)
    assert not np.allclose(hold[-1].state_q, hold[0].state_q)  # 实测确实漂了
    for k, r in enumerate(hold, start=10):
        np.testing.assert_array_equal(sent[k], last_policy_q)   # 下发 = 冻结的最后下发目标, 不跟实测
        np.testing.assert_array_equal(r.safe_q, last_policy_q)
        np.testing.assert_array_equal(r.target_q, last_policy_q)
        assert r.safe_grip == last_policy_g
    assert last_policy_g == pytest.approx(0.012)
    assert all(g == pytest.approx(0.012) for g in grips[-10:])  # 夹爪保持最后命令, 不松
    assert len(client.requests) == 2  # HOLD 期间不推理


def test_hold_refreezes_on_new_entry_after_resume_r17():
    chunks = [_chunk(5.0, grip_mm=12.0)] + [_chunk(9.0, grip_mm=30.0)] * 5
    script = ScriptedIntervention({4: ["hold"], 7: ["resume"], 14: ["hold"]})
    loop, arm, client, rec = _make(chunks, intervention=script)
    _drift_after(arm, start_read=1)
    loop.run(max_steps=20)
    sent = _move_j(arm)
    first, second = rec.ticks[3].safe_q, rec.ticks[13].safe_q
    assert not np.allclose(first, second)
    for k in range(4, 7):
        np.testing.assert_array_equal(sent[k], first)
    for k in range(14, 20):
        np.testing.assert_array_equal(sent[k], second)
    assert rec.ticks[15].safe_grip == rec.ticks[13].safe_grip == pytest.approx(0.030)


def test_hold_with_nothing_sent_freezes_first_measured_pose_r17():
    loop, arm, client, rec = _make([_chunk()], intervention=ScriptedIntervention({0: ["hold"]}))
    _drift_after(arm, start_read=1)
    loop.run(max_steps=6)
    q0 = rec.ticks[0].state_q
    assert not np.allclose(rec.ticks[-1].state_q, q0)
    for r in rec.ticks:
        np.testing.assert_array_equal(r.safe_q, q0)


def test_policy_exception_holds_one_tick_then_recovers():
    good = _chunk(1.0)

    def cb(req):
        if req.tick == 8:
            raise RuntimeError("server hiccup")
        return good

    loop, arm, client, rec = _make(cb)
    loop.run(max_steps=20)
    assert rec.ticks[8].source == "hold"
    assert rec.ticks[9].source == "policy" and rec.ticks[9].chunk_index == 0
    np.testing.assert_array_equal(rec.ticks[8].safe_q, rec.ticks[7].safe_q)  # R17: 回退拍保持最后下发目标
    errs = [e for e in rec.events if e.kind == "policy_error"]
    assert len(errs) == 1 and errs[0].tick == 8
    assert loop.parts.safety_state.mode is SafetyMode.RUNNING
    assert [r.tick for r in client.requests] == [0, 8, 9, 17]


def test_nan_action_is_policy_error_and_hold_r8():
    c = _chunk(1.0)
    c[3, 2] = np.nan
    loop, arm, client, rec = _make([c, _chunk(2.0)])
    loop.run(max_steps=10)
    # NaN 块在 ActionChunk 构造处被拒 -> 该拍 HOLD 来源 + policy_error + source 计数; 下一拍重新请求
    assert rec.ticks[0].source == "hold"
    assert rec.ticks[1].source == "policy" and rec.ticks[1].chunk_index == 0
    assert any(e.kind == "policy_error" and e.tick == 0 for e in rec.events)
    assert any(e.kind == "fault" and e.data["name"] == "source" for e in rec.events)
    assert loop.parts.safety_state.mode is SafetyMode.RUNNING
    assert [r.tick for r in client.requests] == [0, 1, 9]


def test_decode_contract_error_three_ticks_holds():
    loop, arm, client, rec = _make([np.zeros((H, 6), np.float32)])  # 维度 < 8 -> decode ContractError
    loop.run(max_steps=5)
    assert all(r.source == "hold" for r in rec.ticks)
    assert [e.data["stage"] for e in rec.events if e.kind == "policy_error"][:3] == ["decode"] * 3
    assert rec.ticks[2].safety_mode == "HOLD"


def test_short_second_chunk_faults_and_stops_move_j():
    loop, arm, client, rec = _make([_chunk(1.0), _chunk(1.0, rows=5)])
    assert loop.run(max_steps=20) == "fault"  # R16: 进过 FAULT -> fault
    assert loop.parts.safety_state.mode is SafetyMode.FAULT
    assert len(_move_j(arm)) == 8
    assert all(r.safety_mode == "FAULT" for r in rec.ticks[8:])
    assert rec.closed == ("fault", None)
    assert rec.extra == {"final_safety_mode": "FAULT", "worst_safety_mode": "FAULT"}


def test_fault_run_meta_in_run_record_r16(tmp_path):
    import json
    clock = FakeClock()
    rr = RunRecord(tmp_path, "f", {}, video=False, fps=30.0, clock=clock)
    loop, arm, client, _ = _make([_chunk(1.0), _chunk(1.0, rows=5)], record=rr, clock=clock)
    assert loop.run(max_steps=20) == "fault"
    meta = json.loads((rr.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["end_status"] == "fault"
    assert meta["final_safety_mode"] == "FAULT" and meta["worst_safety_mode"] == "FAULT"


def test_fault_cleared_and_resumed_is_still_fault_r16():
    script = ScriptedIntervention({12: ["clear", "resume"]})
    loop, arm, client, rec = _make([_chunk(1.0), _chunk(1.0, rows=5), _chunk(2.0)], intervention=script)
    assert loop.run(max_steps=20) == "fault"
    assert rec.extra == {"final_safety_mode": "RUNNING", "worst_safety_mode": "FAULT"}


def test_run_ending_in_hold_is_hold_r16():
    loop, arm, client, rec = _make([_chunk()], intervention=ScriptedIntervention({5: ["hold"]}))
    assert loop.run(max_steps=10) == "hold"
    assert rec.closed == ("hold", None)
    assert rec.extra == {"final_safety_mode": "HOLD", "worst_safety_mode": "HOLD"}


def test_hold_then_resume_ends_ok_r16():
    loop, arm, client, rec = _make([_chunk()], intervention=ScriptedIntervention({3: ["hold"], 6: ["resume"]}))
    assert loop.run(max_steps=12) == "ok"
    assert rec.extra == {"final_safety_mode": "RUNNING", "worst_safety_mode": "HOLD"}


def test_keyboard_interrupt_closes_record(tmp_path):
    clock = FakeClock()

    def cb(req):
        if req.tick >= 8:
            raise KeyboardInterrupt
        return _chunk()

    rr = RunRecord(tmp_path, "t", {}, video=False, fps=30.0, clock=clock)
    loop, arm, client, _ = _make(cb, record=rr, clock=clock)
    assert loop.run(max_steps=50) == "interrupted"
    import json
    meta = json.loads((rr.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["end_status"] == "interrupted" and meta["n_ticks"] == 8
    assert (rr.dir / "telemetry.npz").exists()


def test_other_exception_is_error_and_reraised():
    loop, arm, client, rec = _make([_chunk()])
    loop.parts.motion.set_target = lambda t: (_ for _ in ()).throw(ValueError("boom"))
    with pytest.raises(ValueError):
        loop.run(max_steps=5)
    assert rec.closed[0] == "error" and "boom" in rec.closed[1]


def test_arm_read_fails_three_ticks_holds():
    loop, arm, client, rec = _make([_chunk()])
    arm.fail_reads = 3
    loop.run(max_steps=6)
    assert [r.source for r in rec.ticks[:2]] == ["policy", "policy"]
    assert rec.ticks[2].safety_mode == "HOLD" and rec.ticks[2].source == "hold"
    assert all(r.source == "hold" for r in rec.ticks[2:])


def test_resume_resets_counters_and_watchdog(monkeypatch):
    calls = {"fc": [], "wd": 0}
    orig_reset = FaultCounter.reset

    def spy_reset(self):
        calls["fc"].append(self.name)
        orig_reset(self)

    def spy_wd(self):
        calls["wd"] += 1
        self.feed()

    monkeypatch.setattr(FaultCounter, "reset", spy_reset)
    monkeypatch.setattr(Watchdog, "reset", spy_wd)
    loop, arm, client, rec = _make([_chunk()], intervention=ScriptedIntervention({3: ["hold"], 6: ["resume"]}))
    loop.run(max_steps=12)
    assert sorted(calls["fc"]) == sorted(["arm", "cam_high", "cam_wrist", "write", "source"])
    assert calls["wd"] == 2  # run() 开始 1 次 + resume 1 次
    assert [r.source for r in rec.ticks[3:6]] == ["hold"] * 3
    assert rec.ticks[6].source == "policy" and rec.ticks[6].chunk_index == 0  # resume 后重新请求新块
    assert any(e.kind == "intervention" for e in rec.events)


def test_overrun_resets_next_tick():
    clock = FakeClock()
    slow = FakePolicyClient([_chunk()], latency_s=0.5, clock=clock)
    loop, arm, client, rec = _make(None, clock=clock, client=slow)
    loop.run(max_steps=10)
    ts = [r.t for r in rec.ticks]
    # tick 0 推理 0.5 s 超时 -> next_tick = now, tick1 立即开始; 之后按 1/30 定拍
    assert ts[1] == pytest.approx(0.5)
    assert ts[2] == pytest.approx(0.5 + 1 / 30)


def test_fault_clear_resume_in_one_poll_resets_and_requests_fresh_chunk(monkeypatch):
    calls = []
    orig = FaultCounter.reset
    monkeypatch.setattr(FaultCounter, "reset", lambda self: (calls.append(self.name), orig(self))[1])
    script = ScriptedIntervention({12: ["clear", "resume"]})
    loop, arm, client, rec = _make([_chunk(1.0), _chunk(1.0, rows=5), _chunk(2.0)], intervention=script)
    exec_resets = []
    ex = loop.parts.arbiter.sources[next(s for s in loop.parts.arbiter.sources if s.value == "policy")].executor
    orig_ex_reset = ex.reset
    ex.reset = lambda: (exec_resets.append(1), orig_ex_reset())[1]
    loop.run(max_steps=20)
    assert all(r.safety_mode == "FAULT" for r in rec.ticks[8:12])
    assert sorted(calls) == sorted(["arm", "cam_high", "cam_wrist", "write", "source"])
    assert exec_resets == [1]
    assert [r.tick for r in client.requests] == [0, 8, 12]
    assert rec.ticks[12].source == "policy" and rec.ticks[12].chunk_index == 0
    assert loop.parts.safety_state.mode is SafetyMode.RUNNING
    assert len(_move_j(arm)) == 8 + (20 - 12)


def test_safety_exception_logs_nan_safe_and_does_not_send():
    from realstack.core.errors import SafetyFault
    loop, arm, client, rec = _make([_chunk()])
    orig = loop.parts.safety.apply

    def apply(target, measured=None, dt_measured=None):
        if loop.parts.safety_state.tick == 3:
            raise SafetyFault("boom")
        return orig(target, measured=measured, dt_measured=dt_measured)

    loop.parts.safety.apply = apply
    loop.run(max_steps=6)
    r = rec.ticks[3]
    assert np.all(np.isnan(r.safe_q)) and r.safe_grip is None
    assert r.safety_mode == "FAULT" and any(c.startswith("safety_fault:") for c in r.safety_changes)
    assert len(_move_j(arm)) == 3


def test_first_tick_baseline_is_post_probe_snapshot_r19():
    """回 home 不等 + 探针期间臂在走: 首拍安全链基线必须是探针之后的新快照, 不是 home 指令刚发出时的位姿。"""
    clock = FakeClock()
    prof = load_profile("bench_ref")
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    moved = np.full(7, 0.2)

    def cb(req):
        if len(client.requests) == 1:      # 探针那次推理期间臂走到了 moved
            arm._q = moved.copy()
            arm._target = moved.copy()
        return _chunk()

    client = FakePolicyClient(cb, clock=clock)
    rec = ListLogger()
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock, record=rec,
                         probe=True)
    seen = []
    orig = loop.parts.safety.apply

    def apply(target, measured=None, dt_measured=None):
        seen.append(None if loop.parts.safety.prev is None else np.array(loop.parts.safety.prev.q))
        return orig(target, measured=measured, dt_measured=dt_measured)

    loop.parts.safety.apply = apply
    loop.run(max_steps=1)
    np.testing.assert_array_equal(seen[0], moved)
    assert any(e.kind == "safety_baseline" for e in rec.events)


def test_hold_ticks_record_zero_infer_ms_not_stale():
    clock = FakeClock()
    slow = FakePolicyClient([_chunk()], latency_s=0.02, clock=clock)
    loop, arm, client, rec = _make(None, clock=clock, client=slow,
                                   intervention=ScriptedIntervention({9: ["hold"]}))
    loop.run(max_steps=14)
    assert rec.ticks[8].infer_ms == pytest.approx(20.0)   # tick 8 真推理了
    assert all(r.infer_ms == 0.0 for r in rec.ticks[9:])  # HOLD 拍没推理, 不记 tick 8 的陈旧值

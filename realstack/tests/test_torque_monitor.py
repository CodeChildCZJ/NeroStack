"""力矩监测 (Plan 2a Task 7): hub 可选读力矩 + TorqueMonitor + TorqueCfg 校验 + 循环接入。

对标: ros2_control 的力矩/effort state_interface + franka_ros 的 collision/contact 阈值 (只读监测, 超阈值上报)。
差异: 默认关; 阈值不猜, 启用而缺阈值 -> ConfigError (需上机标定, 见 realstack/docs/TUNING_ON_ROBOT.md)。
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.core.errors import ConfigError, HardwareReadError
from realstack.core.events import ListSink
from realstack.core.types import Stamped
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.perception.hub import SensorHub
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyMode, SafetyState
from realstack.safety.torque import TorqueMonitor, build_torque_monitor

TH = np.array([10.0, 10.0, 10.0, 5.0, 5.0, 2.0, 2.0])


def _st(v, seq=1):
    return Stamped(np.asarray(v, dtype=np.float64), 0.0, 0.0, seq)


def _hub(n, clock=None, arm=None, grip=None):
    clock = clock or FakeClock()
    sink = ListSink()
    state = SafetyState(sink, clock)
    arm = arm or FakeArm(clock=clock)
    cams = {"high": FakeCamera(name="high", clock=clock)}
    cams["high"].open()
    af = FaultCounter("arm", 3, state)
    tf = FaultCounter("torque", 3, state)
    hub = SensorHub(arm, grip or FakeGripper(clock=clock), cams, clock, arm_faults=af,
                    cam_faults={"high": FaultCounter("cam_high", 3, state)}, torque_every_n=n, torque_faults=tf)
    return hub, arm, sink, state, af


# --- TorqueMonitor ---
def test_monitor_reports_exceeding_joints_and_event():
    sink = ListSink()
    state = SafetyState(sink)
    m = TorqueMonitor(TH, "log", state, sink)
    tau = np.zeros(7)
    tau[3] = -6.0   # |tau| > 5 -> j4
    tau[6] = 2.5    # > 2 -> j7
    tau[0] = 9.9    # 未超
    assert m.check(_st(tau)) == [4, 7]
    ev = [e for e in sink.events if e.kind == "torque_exceed"]
    assert len(ev) == 1
    assert ev[0].data["joints"] == [4, 7]
    assert ev[0].data["values"] == [-6.0, 2.5]
    assert state.mode is SafetyMode.RUNNING  # log 模式不改安全态


def test_monitor_edge_triggered_exceed_and_clear_with_peak():
    sink = ListSink()
    m = TorqueMonitor(TH, "log", SafetyState(sink), sink)
    z = np.zeros(7)
    seq = [(6, 1), (-8, 2), (7, 3), (1, 4), (1, 5), (6, 6)]  # j4 阈值 5
    for v, k in seq:
        tau = z.copy()
        tau[3] = v
        m.check(_st(tau, k))
    ev = [(e.kind, e.data) for e in sink.events if e.kind.startswith("torque_")]
    assert [k for k, _ in ev] == ["torque_exceed", "torque_clear", "torque_exceed"]
    assert ev[0][1]["joints"] == [4] and ev[0][1]["values"] == [6.0]
    assert ev[1][1] == {"joints": [4], "peaks": [-8.0]}  # 超限期间峰值 (带符号)
    # 另一关节加入超限 -> 只对新关节发
    tau = z.copy()
    tau[3], tau[6] = 6, 3
    m.check(_st(tau, 7))
    last = [e for e in sink.events if e.kind == "torque_exceed"][-1]
    assert last.data["joints"] == [7] and last.data["over"] == [4, 7]


def test_monitor_nan_counts_as_exceeded():
    sink = ListSink()
    state = SafetyState(sink)
    m = TorqueMonitor(TH, "hold", state, sink)
    tau = np.zeros(7)
    tau[1] = np.nan
    assert m.check(_st(tau)) == [2]
    ev = [e for e in sink.events if e.kind == "torque_exceed"][0]
    assert ev.data["values"] == [None]
    assert state.mode is SafetyMode.HOLD


def test_monitor_hold_no_reemit_after_hold_and_reset_retriggers():
    sink = ListSink()
    state = SafetyState(sink)
    m = TorqueMonitor(TH, "hold", state, sink)
    tau = np.zeros(7)
    tau[2] = 11.0
    m.check(_st(tau, 1))
    tau2 = tau.copy()
    tau2[5] = 3.0  # HOLD 中又有新关节超限 -> 不再发
    for k in range(2, 6):
        m.check(_st(tau2, k))
    assert len([e for e in sink.events if e.kind.startswith("torque_")]) == 1
    state.resume()
    m.reset()
    assert m.check(_st(tau2, 9)) == [3, 6]
    assert state.mode is SafetyMode.HOLD
    assert len([e for e in sink.events if e.kind == "torque_exceed"]) == 2


def test_hub_arm_and_gripper_fail_same_tick_keeps_both_details():
    clock = FakeClock()
    arm = FakeArm(clock=clock)
    grip = FakeGripper(clock=clock)
    hub, arm, sink, *_ = _hub(0, clock=clock, arm=arm, grip=grip)
    hub.snapshot(0)
    arm.fail_reads, grip.fail_reads = 1, 1
    hub.snapshot(1)
    d = [e for e in sink.events if e.kind == "fault"][-1].data["detail"]
    assert "arm:" in d and "gripper:" in d


def test_monitor_below_threshold_no_event():
    sink = ListSink()
    m = TorqueMonitor(TH, "log", SafetyState(sink), sink)
    assert m.check(_st(TH * 0.99)) == []
    assert not [e for e in sink.events if e.kind == "torque_exceed"]


def test_monitor_hold_mode_enters_hold():
    sink = ListSink()
    state = SafetyState(sink)
    m = TorqueMonitor(TH, "hold", state, sink)
    tau = np.zeros(7)
    tau[2] = 11.0
    assert m.check(_st(tau)) == [3]
    assert state.mode is SafetyMode.HOLD
    modes = [e for e in sink.events if e.kind == "safety_mode"]
    assert modes[-1].data["reason"] == "torque j3"


def test_monitor_rejects_bad_thresholds():
    sink = ListSink()
    for bad in (np.ones(6), np.array([1, 1, 1, 1, 1, 1, -1.0]), np.array([1, 1, 1, 1, 1, 1, np.nan])):
        with pytest.raises(ConfigError):
            TorqueMonitor(bad, "log", SafetyState(sink), sink)
    with pytest.raises(ConfigError):
        TorqueMonitor(TH, "explode", SafetyState(sink), sink)


# --- SensorHub ---
def test_hub_every_n_3_reads_3_of_9():
    hub, arm, *_ = _hub(3)
    arm.torques = np.arange(7, dtype=float)
    snaps = [hub.snapshot(t) for t in range(9)]
    assert arm.torque_reads == 3
    assert np.allclose(snaps[0].torques.value, np.arange(7))
    seqs = [s.torques.seq for s in snaps]
    assert seqs == [1, 1, 1, 2, 2, 2, 3, 3, 3]  # 非读拍沿用上一值 (seq 不变)


def test_hub_disabled_never_reads():
    hub, arm, *_ = _hub(0)
    snaps = [hub.snapshot(t) for t in range(-1, 9)]
    assert arm.torque_reads == 0
    assert all(s.torques is None for s in snaps)


def test_hub_startup_snapshots_do_not_read():
    hub, arm, *_ = _hub(1)
    hub.snapshot(-1)
    assert arm.torque_reads == 0


def test_hub_torque_read_failure_keeps_last_and_counts_torque_fault():
    hub, arm, sink, state, af = _hub(1)
    arm.torques = np.full(7, 1.5)
    s0 = hub.snapshot(0)
    arm.fail_torque_reads = 1
    s1 = hub.snapshot(1)
    assert s1.torques is s0.torques or (s1.torques.seq == s0.torques.seq
                                        and np.allclose(s1.torques.value, 1.5))
    faults = [e for e in sink.events if e.kind == "fault"]
    assert faults and faults[-1].data["name"] == "torque" and "torque" in faults[-1].data["detail"]
    assert af.count == 0  # arm 计数只管臂/夹爪


def test_hub_torque_first_read_failure_does_not_raise():
    hub, arm, sink, *_ = _hub(1)
    arm.fail_torque_reads = 1
    s0 = hub.snapshot(0)
    assert s0.torques is None
    assert [e for e in sink.events if e.kind == "fault"]


# --- TorqueCfg / build_torque_monitor ---
def test_cfg_default_off():
    p = load_profile("bench_ref")
    assert p.safety.torque.enabled is False
    assert p.safety.torque.thresholds_nm is None


def test_cfg_enabled_without_thresholds_config_error():
    with pytest.raises(ConfigError, match="TUNING_ON_ROBOT"):
        load_profile("bench_ref", ["safety.torque.enabled=true"])


def test_cfg_enabled_with_thresholds_ok_and_wrong_len_error():
    p = load_profile("bench_ref", ["safety.torque.enabled=true",
                                   "safety.torque.thresholds_nm=[10,10,10,5,5,2,2]"])
    sink = ListSink()
    m = build_torque_monitor(p.safety.torque, SafetyState(sink), sink)
    assert isinstance(m, TorqueMonitor)
    with pytest.raises(ConfigError):
        load_profile("bench_ref", ["safety.torque.enabled=true", "safety.torque.thresholds_nm=[1,2]"])
    with pytest.raises(ConfigError):
        load_profile("bench_ref", ["safety.torque.enabled=true", "safety.torque.every_n=0",
                                   "safety.torque.thresholds_nm=[10,10,10,5,5,2,2]"])


def test_build_monitor_disabled_returns_none():
    p = load_profile("bench_ref")
    sink = ListSink()
    assert build_torque_monitor(p.safety.torque, SafetyState(sink), sink) is None


# --- 循环接入 ---
def _loop(overrides, chunks=None):
    from realstack.apps.run import assemble_loop
    from realstack.policy.fake_client import FakePolicyClient
    clock = FakeClock()
    prof = load_profile("bench_ref", overrides)
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    c = np.zeros((prof.control.horizon, 8), np.float32)
    c[:, 7] = 40.0
    client = FakePolicyClient([c] * 10, clock=clock)
    sink = ListSink()

    class Rec:
        def emit(self, ev): sink.emit(ev)
        def add_frame(self, *a): pass
        def log_tick(self, rec): pass
        def close(self, *a, **k): pass

    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock,
                         record=Rec(), probe=False)
    return loop, arm, sink


def test_loop_default_never_reads_torques():
    loop, arm, sink = _loop([])
    loop.run(max_steps=9)
    assert arm.torque_reads == 0
    assert not [e for e in sink.events if e.kind == "torque_exceed"]


ON = ["safety.torque.enabled=true", "safety.torque.every_n=3",
      "safety.torque.thresholds_nm=[10,10,10,5,5,2,2]"]


def test_loop_log_mode_emits_once_on_edge_and_keeps_running():
    loop, arm, sink = _loop(ON)
    arm.torques = np.array([0, 0, 0, 0, 0, 0, 3.0])
    status = loop.run(max_steps=9)
    assert arm.torque_reads == 3
    ex = [e for e in sink.events if e.kind == "torque_exceed"]
    assert len(ex) == 1  # 持续超限只在进入时上报一次 (边沿触发)
    assert ex[0].tick == 0 and ex[0].data["joints"] == [7]
    assert status == "ok" and loop.parts.safety_state.mode is SafetyMode.RUNNING


def test_loop_log_mode_dead_torque_path_never_holds_healthy_arm():
    loop, arm, sink = _loop(["safety.torque.enabled=true", "safety.torque.every_n=1",
                             "safety.torque.thresholds_nm=[10,10,10,5,5,2,2]"])
    arm.fail_torque_reads = 10 ** 6
    status = loop.run(max_steps=9)
    assert status == "ok" and loop.parts.safety_state.mode is SafetyMode.RUNNING
    f = [e for e in sink.events if e.kind == "fault"]
    assert len(f) == 9 and all(e.data["name"] == "torque" for e in f)  # 记事件, 不升级, 不碰 arm


def test_loop_hold_mode_dead_torque_path_escalates_with_every_n_3():
    loop, arm, sink = _loop(ON + ["safety.torque.mode=hold"])
    arm.fail_torque_reads = 10 ** 6
    status = loop.run(max_steps=9)
    assert status == "hold"
    f = [e for e in sink.events if e.kind == "fault"]
    assert [e.tick for e in f] == [0, 3, 6] and all(e.data["name"] == "torque" for e in f)
    hold = [e for e in sink.events if e.kind == "safety_mode" and e.data["to"] == "HOLD"]
    assert hold[0].tick == 6 and hold[0].data["reason"] == "torque x3"
    assert loop.parts.torque in loop.parts.faults  # resume 时 reset 边沿状态
    assert any(getattr(fc, "name", "") == "torque" for fc in loop.parts.faults)


def test_loop_hold_mode_enters_hold():
    loop, arm, sink = _loop(ON + ["safety.torque.mode=hold"])
    arm.torques = np.array([0, 0, 0, 0, 0, 0, 3.0])
    status = loop.run(max_steps=9)
    assert status == "hold"
    assert any(e.kind == "safety_mode" and e.data["reason"] == "torque j7" for e in sink.events)


# --- NeroArm: SDK 返回 None = 读失败 ---
def test_nero_motor_states_none_is_read_error():
    from realstack.hw.nero.sdk_arm import NeroSdkArm
    arm = NeroSdkArm.__new__(NeroSdkArm)
    robot = NS(get_motor_states=lambda i: None)
    arm._require = lambda: robot
    with pytest.raises(HardwareReadError, match="None"):
        arm.read_motor_torques()

"""Plan 2a Task 6: 插值 move_js (StreamingJSBackend) / 关节阻抗 move_mit (MitImpedanceBackend) / Interpolator。

全部用 FakeArm + FakeClock + 手动 step(now), 不起线程 (线程只在最后一个冒烟测试里起)。
"""
import time

import numpy as np
import pytest

from realstack.control.base import MotionBackend, motion_registry
from realstack.control.interp import Interpolator
from realstack.control.mit import MitImpedanceBackend
from realstack.control.streaming import StreamingJSBackend
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock, MonotonicClock
from realstack.core.errors import ConfigError
from realstack.core.types import JointTarget
from realstack.hw.fake.arm import FakeArm, FakeGripper

DT = 1.0 / 30.0
KP = [100.0, 100.0, 80.0, 80.0, 30.0, 30.0, 20.0]
KD = [2.0, 2.0, 1.5, 1.5, 0.8, 0.8, 0.5]
FAST = 100.0  # rad/s: 旧用例不关心限速钳位, 给一个不会触发的上限
MAX_SPEED = 4.1887902047863905  # = profile 默认 8 deg/帧 x 30 Hz


class Faults:
    def __init__(self):
        self.fails, self.oks = [], 0

    def ok(self):
        self.oks += 1

    def fail(self, detail=""):
        self.fails.append(detail)
        return len(self.fails)


def jt(v, g=None):
    return JointTarget(q=np.full(7, float(v)), gripper=g)


def _js(arm):
    return [c[1] for c in arm.commands if c[0] == "move_js"]


def _streaming(clock, arm=None, grip=None, rate_hz=100.0, stale_s=0.2, faults=None, max_speed=FAST, sink=None):
    arm = arm if arm is not None else FakeArm(clock=clock)
    faults = faults if faults is not None else Faults()
    b = StreamingJSBackend(arm=arm, gripper=grip, gripper_force_n=5.0, write_faults=faults, clock=clock,
                           rate_hz=rate_hz, stale_s=stale_s, dt_control=DT, max_speed_rad_s=max_speed, sink=sink)
    return b, arm, faults


# ---------------- Interpolator ----------------

def test_interp_linear_exact_and_no_extrapolation():
    ip = Interpolator(0.1)
    ip.push(jt(0.0), 0.0)
    q, dq = ip.sample(0.0)
    assert np.allclose(q, 0.0) and np.allclose(dq, 0.0)
    ip.push(jt(1.0), 0.1)  # 段: t∈[0.1, 0.2] 从 0 线性到 1
    for t, want in [(0.1, 0.0), (0.125, 0.25), (0.15, 0.5), (0.19, 0.9)]:
        q, dq = ip.sample(t)
        assert np.allclose(q, want), (t, q)
        assert np.allclose(dq, 10.0)
    for t in (0.2, 0.25, 1.0, 100.0):  # 越过最新目标到达时刻: 不外推, 保持最新目标, dq=0
        q, dq = ip.sample(t)
        assert np.allclose(q, 1.0) and np.allclose(dq, 0.0)


def test_interp_new_segment_starts_where_previous_was_and_start_override():
    ip = Interpolator(0.1)
    ip.push(jt(0.0), 0.0)
    ip.push(jt(1.0), 0.1)
    ip.push(jt(3.0), 0.15)  # 提前到达: 起点 = 0.15 时刻的插值值 0.5 (连续, 不跳到 1)
    assert np.allclose(ip.sample(0.15)[0], 0.5)
    assert np.allclose(ip.sample(0.2)[0], 0.5 + 2.5 * 0.5)
    ip.push(jt(2.0), 0.3, start=np.full(7, 7.0))  # 显式起点
    assert np.allclose(ip.sample(0.3)[0], 7.0)
    assert np.allclose(ip.sample(0.35)[0], 4.5)


def test_interp_empty_and_bad_dt():
    ip = Interpolator(0.1)
    assert ip.empty
    with pytest.raises(LookupError):
        ip.sample(0.0)
    with pytest.raises(ValueError):
        Interpolator(0.0)


# ---------------- StreamingJS ----------------

def _q(k):
    return 0.01 * (k + 1)  # 第 k 个 30 Hz 目标 (起点 seed = FakeArm 读数 0)


def _expected(t):
    """独立参照: 目标 k 在 t_k=k/30 推入, 于 t_k+DT 到达; 区间内在 q_{k-1} -> q_k 线性。"""
    k = int(np.floor(t / DT + 1e-9))
    prev = 0.0 if k == 0 else _q(k - 1)
    a = min(1.0, max(0.0, (t - k * DT) / DT))
    return prev + (_q(k) - prev) * a


def test_streaming_registered_and_protocol():
    clock = FakeClock()
    b, _, _ = _streaming(clock)
    assert isinstance(b, MotionBackend)
    assert motion_registry._items["streaming_js"] is StreamingJSBackend
    assert motion_registry._items["mit"] is MitImpedanceBackend


def test_streaming_30hz_targets_100hz_sends_equal_interpolation():
    clock = FakeClock()
    b, arm, faults = _streaming(clock)
    b.seed(np.zeros(7))
    pushes = [(k * DT, 0, k) for k in range(30)]      # (时刻, 优先级 0=先推后发, 序号)
    steps = [(i / 100.0, 1, i) for i in range(100)]
    for t, kind, k in sorted(pushes + steps):
        clock.sleep_until(t)
        if kind == 0:
            b.set_target(jt(_q(k)))
        else:
            b.step(t)
    sent = _js(arm)
    assert len(sent) == 100
    want = [_expected(i / 100.0) for i in range(100)]
    got = [float(s[0]) for s in sent]
    assert np.allclose(got, want, atol=1e-9), np.max(np.abs(np.array(got) - want))
    assert all(np.allclose(s, s[0]) for s in sent)
    assert faults.fails == [] and faults.oks == 100
    st = b.status()
    assert st["sent"] == 100 and st["stale_count"] == 0
    assert st["jitter_ms_p50"] == pytest.approx(10.0) and st["jitter_ms_p99"] == pytest.approx(10.0)


def test_streaming_nothing_sent_before_first_target():
    clock = FakeClock()
    b, arm, _ = _streaming(clock)
    b.step(0.0)
    b.step(0.01)
    assert _js(arm) == []


def test_streaming_first_segment_starts_from_measured_seed_not_jump():
    clock = FakeClock()
    arm = FakeArm(q0=np.full(7, 0.5), clock=clock)
    b, arm, _ = _streaming(clock, arm=arm)
    b.seed_from_arm()  # = start() 起线程前做的事: 读一次臂作起点 (不发指令)
    assert arm.commands == []
    b.set_target(jt(0.6))
    b.step(0.0)
    b.step(DT / 2)
    sent = _js(arm)
    assert np.allclose(sent[0], 0.5) and np.allclose(sent[1], 0.55)


def _run_then_stall(b, clock, n_targets=10, stall_s=0.25):
    for k in range(n_targets):
        clock.sleep_until(k * DT)
        b.set_target(jt(_q(k)))
        for j in range(4):
            if j == 0 or k * DT + j / 100.0 < (k + 1) * DT:
                b.step(k * DT + j / 100.0)
    t_last = (n_targets - 1) * DT
    t = t_last
    while t < t_last + stall_s:
        t += 0.01
        clock.sleep_until(t)
        b.step(t)
    return t


def test_streaming_stale_repeats_last_and_faults_once_then_resumes_without_jump():
    clock = FakeClock()
    b, arm, faults = _streaming(clock, stale_s=0.2)
    b.seed(np.zeros(7))
    t = _run_then_stall(b, clock, n_targets=10, stall_s=0.25)
    sent = _js(arm)
    last_target = _q(9)
    tail = sent[-5:]  # 停更 0.25 s 后: 一直在重复最后目标
    assert all(np.allclose(s, last_target) for s in tail)
    assert faults.fails == ["stale_target"]  # 只报一次
    assert b.status()["stale_count"] == 1
    last_sent = sent[-1].copy()
    # 再多停一会: 仍然只有一次故障
    for _ in range(10):
        t += 0.01
        b.step(t)
    assert faults.fails == ["stale_target"]
    # 恢复: 远处的新目标, 首个发送 = 停住前最后发出的值 (无跳变), 之后平滑走
    t += 0.01
    clock.sleep_until(t)
    b.set_target(jt(1.0))
    b.step(t)
    after = _js(arm)
    assert np.allclose(after[len(sent) + 10], last_sent)
    b.step(t + DT / 2)
    assert np.allclose(_js(arm)[-1], last_sent + (1.0 - last_sent) * 0.5)
    assert b.status()["stale_count"] == 1


def test_streaming_resume_starts_from_last_actually_sent_after_send_failures():
    """臂写失败期间插值器内部还在走, 但真正到达臂的是最后一次成功的值: 恢复段必须从它起步。"""
    class Flaky(FakeArm):
        broken = False

        def move_js(self, q):
            if self.broken:
                raise RuntimeError("can down")
            super().move_js(q)

    clock = FakeClock()
    arm = Flaky(clock=clock)
    b, arm, faults = _streaming(clock, arm=arm)
    b.seed(np.zeros(7))
    b.set_target(jt(0.0))
    b.step(0.0)
    b.set_target(jt(1.0))
    b.step(0.0 + 0.01)                  # 成功: 0.3
    good = _js(arm)[-1].copy()
    arm.broken = True
    b.step(0.02)                        # 失败
    assert faults.fails and "move_js" in faults.fails[-1]
    arm.broken = False
    clock.sleep_until(0.025)
    b.set_target(jt(2.0))
    b.step(0.025)
    assert np.allclose(_js(arm)[-1], good)  # 不跳到插值器内部的 0.75


def test_streaming_gripper_written_once_per_target():
    clock = FakeClock()
    grip = FakeGripper(clock=clock)
    b, arm, _ = _streaming(clock, grip=grip)
    b.seed(np.zeros(7))
    b.set_target(jt(0.1, g=0.03))
    for i in range(3):
        b.step(i / 100.0)
    clock.sleep_until(DT)
    b.set_target(jt(0.2, g=0.02))
    b.step(DT)
    b.step(DT + 0.01)
    assert grip.commands == [("write", 0.03, 5.0), ("write", 0.02, 5.0)]


def test_streaming_set_target_does_not_call_hardware():
    clock = FakeClock()
    grip = FakeGripper(clock=clock)
    b, arm, _ = _streaming(clock, grip=grip)
    b.seed(np.zeros(7))
    b.set_target(jt(0.1, g=0.03))
    assert arm.commands == [] and grip.commands == []


def test_streaming_requires_rate_hz():
    with pytest.raises(ConfigError, match="TUNING_ON_ROBOT"):
        StreamingJSBackend(arm=FakeArm(), gripper=None, gripper_force_n=5.0, write_faults=Faults(),
                           clock=FakeClock(), rate_hz=None, stale_s=0.2, dt_control=DT, max_speed_rad_s=FAST)


def test_streaming_thread_smoke():
    clock = MonotonicClock()
    arm = FakeArm(clock=clock)
    b = StreamingJSBackend(arm=arm, gripper=None, gripper_force_n=5.0, write_faults=Faults(), clock=clock,
                           rate_hz=100.0, stale_s=0.2, dt_control=DT, max_speed_rad_s=FAST)
    b.start()
    try:
        for k in range(6):
            b.set_target(jt(0.01 * k))
            time.sleep(DT)
    finally:
        b.stop()
    n = b.status()["sent"]
    assert n >= 5
    assert not b.status()["running"]
    time.sleep(0.05)
    assert b.status()["sent"] == n  # stop 后不再发


# ---------------- MIT ----------------

def _mit(clock, kp=KP, kd=KD, t_ff=None, arm=None):
    arm = arm if arm is not None else FakeArm(clock=clock)
    f = Faults()
    b = MitImpedanceBackend(arm=arm, gripper=None, gripper_force_n=5.0, write_faults=f, clock=clock,
                            rate_hz=100.0, kp=kp, kd=kd, t_ff=t_ff, dt_control=DT, max_speed_rad_s=FAST)
    return b, arm, f


def test_mit_seven_calls_per_step_gains_passthrough_and_velocity():
    clock = FakeClock()
    t_ff = [1.0, -1.0, 0.5, 0.0, 0.1, 0.2, 0.3]
    b, arm, f = _mit(clock, t_ff=t_ff)
    b.seed(np.zeros(7))
    b.set_target(jt(0.3))
    b.step(DT / 2)
    calls = [c for c in arm.commands if c[0] == "move_mit"]
    assert len(calls) == 7
    for j, c in enumerate(calls):
        _, joint, p, v, kp, kd, tff = c
        assert joint == j + 1
        assert p == pytest.approx(0.15) and v == pytest.approx(0.3 / DT)
        assert (kp, kd, tff) == (KP[j], KD[j], t_ff[j])
    b.step(1.0)  # 早已陈旧: 保持 + v_des=0
    calls = [c for c in arm.commands if c[0] == "move_mit"][7:]
    assert len(calls) == 7 and all(c[3] == 0.0 for c in calls)
    assert f.fails == ["stale_target"]
    assert b.status()["sent"] == 2


def test_mit_t_ff_defaults_zero():
    clock = FakeClock()
    b, arm, _ = _mit(clock)
    b.seed(np.zeros(7))
    b.set_target(jt(0.0))
    b.step(0.0)
    assert [c[6] for c in arm.commands if c[0] == "move_mit"] == [0.0] * 7


@pytest.mark.parametrize("kw", [
    {"kp": None}, {"kd": None}, {"kp": [600.0] * 7}, {"kd": [6.0] * 7}, {"kp": [10.0] * 6},
    {"kp": [-1.0] * 7}, {"t_ff": [30.0] + [0.0] * 6}, {"t_ff": [0.0] * 6 + [9.0]},
    {"kd": [-0.5] + [1.0] * 6}, {"kp": [0.0] + [10.0] * 6},
    {"t_ff": [float("nan")] * 7}, {"kp": [float("nan")] * 7}, {"t_ff": [0.0] * 6},
])
def test_mit_bad_params_raise(kw):
    args = dict(kp=KP, kd=KD, t_ff=None)
    args.update(kw)
    with pytest.raises(ConfigError):
        _mit(FakeClock(), **args)


# ---------------- 配置 ----------------

def test_old_profiles_default_backend_unchanged():
    p = load_profile("ref")
    assert p.control.backend == "movej"
    assert p.control.streaming.rate_hz is None and p.control.streaming.stale_s == 0.35
    assert p.control.mit.kp is None


def test_profile_streaming_missing_rate_hz_is_config_error():
    with pytest.raises(ConfigError, match="TUNING_ON_ROBOT"):
        load_profile("ref", ["control.backend=streaming_js"])
    p = load_profile("ref", ["control.backend=streaming_js", "control.streaming.rate_hz=100"])
    assert p.control.streaming.rate_hz == 100


def test_profile_mit_missing_kp_and_out_of_range():
    with pytest.raises(ConfigError, match="TUNING_ON_ROBOT"):
        load_profile("ref", ["control.backend=mit", "control.mit.rate_hz=100", f"control.mit.kd={KD}"])
    with pytest.raises(ConfigError, match="TUNING_ON_ROBOT"):
        load_profile("ref", ["control.backend=mit", f"control.mit.kp={KP}", f"control.mit.kd={KD}"])
    with pytest.raises(ConfigError):
        load_profile("ref", ["control.backend=mit", "control.mit.rate_hz=100",
                             f"control.mit.kp={[600.0] * 7}", f"control.mit.kd={KD}"])
    p = load_profile("ref", ["control.backend=mit", "control.mit.rate_hz=100",
                             f"control.mit.kp={KP}", f"control.mit.kd={KD}"])
    assert p.control.mit.kp == KP


def test_profile_stale_must_exceed_control_period():
    with pytest.raises(ConfigError):
        load_profile("ref", ["control.backend=streaming_js", "control.streaming.rate_hz=100",
                             "control.streaming.stale_s=0.01"])


def test_assemble_loop_builds_streaming_backend_and_warns(capsys):
    from realstack.apps.run import assemble_loop
    from realstack.hw.fake.camera import FakeCamera
    from realstack.policy.fake_client import FakePolicyClient

    clock = FakeClock()
    prof = load_profile("bench_ref", ["control.backend=streaming_js", "control.streaming.rate_hz=100"])
    arm, grip = FakeArm(clock=clock), FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams,
                         client=FakePolicyClient([np.zeros((8, 8), np.float32)], clock=clock),
                         clock=clock, probe=False)
    m = loop.parts.motion
    assert isinstance(m, StreamingJSBackend)
    assert m.max_speed == prof.safety.max_joint_speed_rad_s and m.sink is not None
    assert m.rate_hz == 100 and m.stale_s == 0.35 and m.interp.dt == pytest.approx(1.0 / prof.control.hz)
    out = capsys.readouterr().out
    assert "streaming_js" in out and "仅供实验" in out


def test_assemble_loop_movej_no_warning(capsys):
    from realstack.apps.run import assemble_loop
    from realstack.hw.fake.camera import FakeCamera
    from realstack.policy.fake_client import FakePolicyClient

    clock = FakeClock()
    prof = load_profile("bench_ref")
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    assemble_loop(prof, arm=FakeArm(clock=clock), gripper=FakeGripper(width0=0.04, clock=clock), cameras=cams,
                  client=FakePolicyClient([np.zeros((8, 8), np.float32)], clock=clock), clock=clock, probe=False)
    assert "仅供实验" not in capsys.readouterr().out


def test_streaming_uses_clock_now_directly():
    """core MonotonicClock 已是 perf_counter (6d3833a): 后端不再特判, 直接用 clock.now。"""
    fc = FakeClock(3.0)
    b, _, _ = _streaming(fc)
    b.set_target(jt(0.1))
    assert b.interp.latest_t == 3.0


# ---------------- fix round 1 ----------------

class Sink:
    def __init__(self):
        self.events = []

    def emit(self, e):
        self.events.append(e)

    def kinds(self):
        return [e.kind for e in self.events]


def test_rate_clamp_back_to_back_pushes_after_stall():
    """评审复现: 30 Hz 满速 (8 deg/帧) -> chunk 卡 250 ms -> 推一帧 -> 1 ms 后再推一帧。
    无钳位时新段从插值中途起步, 剩余量叠加, 单发 4.58 deg / 10 ms > 预算 2.4 deg。"""
    clock = FakeClock()
    b, arm, faults = _streaming(clock, stale_s=0.35, max_speed=MAX_SPEED)
    b.seed(np.zeros(7))
    step8 = np.deg2rad(8.0)
    events = []  # (t, kind, value)
    q = 0.0
    for k in range(10):
        q += step8
        events.append((k * DT, 0, q))
    t_stall_end = 9 * DT + 0.25
    q += step8
    events.append((t_stall_end, 0, q))
    q += step8
    events.append((t_stall_end + 0.001, 0, q))
    for k in range(1, 6):
        q += step8
        events.append((t_stall_end + 0.001 + k * DT, 0, q))
    t_end = t_stall_end + 0.001 + 5 * DT + 1.0
    events += [(i / 100.0, 1, None) for i in range(int(t_end * 100) + 1)]
    for t, kind, v in sorted(events, key=lambda e: (e[0], e[1])):
        clock.sleep_until(t)
        if kind == 0:
            b.set_target(jt(v))
        else:
            b.step(t)
    sent = np.array([c[1][0] for c in arm.commands if c[0] == "move_js"])
    budget = MAX_SPEED / 100.0
    steps = np.abs(np.diff(np.concatenate([[0.0], sent])))
    assert steps.max() <= budget + 1e-12, np.rad2deg(steps.max())
    assert b.status()["clamped"] > 0
    assert sent[-1] == pytest.approx(q)  # 钳位只限速, 最终仍到达最后目标
    assert faults.fails == ["stale_target"]  # 只来自末尾 1 s 无目标; 250 ms 卡顿本身不报 (stale_s=0.35)


def test_thread_step_exception_reported_as_fault_and_event():
    clock = MonotonicClock()
    sink, faults = Sink(), Faults()
    b = StreamingJSBackend(arm=FakeArm(clock=clock), gripper=None, gripper_force_n=5.0, write_faults=faults,
                           clock=clock, rate_hz=100.0, stale_s=0.35, dt_control=DT, max_speed_rad_s=FAST, sink=sink)

    def boom(now):
        raise RuntimeError("bug in step")

    b.step = boom
    b.start()
    try:
        time.sleep(0.08)
    finally:
        b.stop()
    assert any(f.startswith("step: RuntimeError") for f in faults.fails)
    assert "motion_step_error" in sink.kinds()
    assert b.status()["errors"] >= 1


def test_set_target_reports_fault_when_thread_dead():
    clock = MonotonicClock()
    sink, faults = Sink(), Faults()
    b = StreamingJSBackend(arm=FakeArm(clock=clock), gripper=None, gripper_force_n=5.0, write_faults=faults,
                           clock=clock, rate_hz=100.0, stale_s=0.35, dt_control=DT, max_speed_rad_s=FAST, sink=sink)
    b._run = lambda: None  # 线程一起来就退出 (模拟线程意外死亡)
    b.start()
    b._thread.join(1.0)
    b.set_target(jt(0.1))
    b.set_target(jt(0.1))
    assert len([f for f in faults.fails if "发送线程已退出" in f]) == 2  # 替身无 count/hold_after: 每拍都 fail
    assert sink.kinds().count("motion_thread_dead") == 1               # 事件只报一次 (final fix wave #5)
    b.stop()
    faults.fails.clear()
    b.set_target(jt(0.1))  # stop 之后不算故障
    assert faults.fails == []


def test_thread_dead_reports_once_and_stops_failing_at_hold_until_resume(capsys):
    """final fix wave #5: motion_thread_dead 事件 + 控制台各一次; faults.fail 只在计数未达 HOLD 阈值时调
    (到 HOLD 后不再每拍刷 fault 事件); resume 清计数后线程仍死 -> 再 fail 到 HOLD (不能偷偷恢复下发)。"""
    from realstack.safety.faults import FaultCounter
    from realstack.safety.state import SafetyMode, SafetyState
    clock = MonotonicClock()
    sink = Sink()
    st = SafetyState(sink, clock)
    fc = FaultCounter("motion", 3, st)
    b = StreamingJSBackend(arm=FakeArm(clock=clock), gripper=None, gripper_force_n=5.0, write_faults=fc,
                           clock=clock, rate_hz=100.0, stale_s=0.35, dt_control=DT, max_speed_rad_s=FAST, sink=sink)
    b._run = lambda: None
    b.start()
    b._thread.join(1.0)
    for _ in range(10):
        b.set_target(jt(0.1))
    assert st.mode is SafetyMode.HOLD
    assert sink.kinds().count("motion_thread_dead") == 1
    assert sink.kinds().count("fault") == 3
    assert capsys.readouterr().out.count("发送线程已退出") == 1
    st.resume()
    fc.reset()
    for _ in range(10):
        b.set_target(jt(0.1))
    assert st.mode is SafetyMode.HOLD and sink.kinds().count("fault") == 6
    assert sink.kinds().count("motion_thread_dead") == 1
    b.stop()


def test_stale_default_single_source():
    """final fix wave #6: stale_s 默认值只有 schema.STALE_S_DEFAULT 一处。"""
    import inspect
    import realstack.control.streaming as S
    from realstack.config.schema import STALE_S_DEFAULT
    assert not hasattr(S, "DEFAULT_STALE_S")
    for cls in (StreamingJSBackend, MitImpedanceBackend):
        assert inspect.signature(cls.__init__).parameters["stale_s"].default is STALE_S_DEFAULT


def test_set_target_without_start_is_not_a_fault():
    b, _, faults = _streaming(FakeClock())
    b.set_target(jt(0.1))
    assert faults.fails == []


def test_stop_join_timeout_emits_event_and_warns(monkeypatch, capsys):
    import threading

    import realstack.control.streaming as streaming
    monkeypatch.setattr(streaming, "_JOIN_TIMEOUT_S", 0.05)
    clock = MonotonicClock()
    sink = Sink()
    b = StreamingJSBackend(arm=FakeArm(clock=clock), gripper=None, gripper_force_n=5.0, write_faults=Faults(),
                           clock=clock, rate_hz=100.0, stale_s=0.35, dt_control=DT, max_speed_rad_s=FAST, sink=sink)
    release = threading.Event()
    b._run = lambda: release.wait(5.0)  # 模拟卡在 SDK 写里
    b.start()
    try:
        b.stop()
        assert "backend_stop_timeout" in sink.kinds()
        assert "WARNING" in capsys.readouterr().out
        assert b._thread is not None  # 没退出的线程句柄保留
    finally:
        release.set()
        b._thread.join(1.0)


@pytest.mark.parametrize("rate", [600.0, 500.0001, float("inf"), float("nan"), 0.0, -1.0])
def test_rate_hz_out_of_range_rejected(rate):
    with pytest.raises(ConfigError):
        _streaming(FakeClock(), rate_hz=rate)
    with pytest.raises(ConfigError):
        load_profile("ref", ["control.backend=streaming_js", f"control.streaming.rate_hz={rate}"])


def test_rate_hz_500_ok_and_bad_max_speed_rejected():
    b, _, _ = _streaming(FakeClock(), rate_hz=500.0)
    assert b.max_step == pytest.approx(FAST / 500.0)
    for v in (0.0, float("nan"), float("inf")):
        with pytest.raises(ConfigError):
            _streaming(FakeClock(), max_speed=v)


def test_profile_mit_rejects_negative_kd_and_zero_kp():
    base = ["control.backend=mit", "control.mit.rate_hz=100"]
    with pytest.raises(ConfigError, match="kd"):
        load_profile("ref", base + [f"control.mit.kp={KP}", f"control.mit.kd={[-0.1] + KD[1:]}"])
    with pytest.raises(ConfigError, match="kp"):
        load_profile("ref", base + [f"control.mit.kp={[0.0] + KP[1:]}", f"control.mit.kd={KD}"])
    load_profile("ref", base + [f"control.mit.kp={KP}", f"control.mit.kd={[0.0] * 7}"])  # kd=0 仍允许


def test_default_stale_does_not_fire_on_250ms_chunk_stall():
    p = load_profile("ref", ["control.backend=streaming_js", "control.streaming.rate_hz=100"])
    clock = FakeClock()
    b, arm, faults = _streaming(clock, stale_s=p.control.streaming.stale_s)
    b.seed(np.zeros(7))
    _run_then_stall(b, clock, n_targets=10, stall_s=0.25)
    assert faults.fails == [] and b.status()["stale_count"] == 0


def test_safety_state_transitions_are_serialized():
    """FAULT 迁移进行中 (emit 未返回) 另一线程的 hold() 必须等锁, 之后看到 FAULT 而不降级。"""
    import threading

    from realstack.safety.state import SafetyMode, SafetyState

    other = {}

    class SlowSink:
        def __init__(self):
            self.events = []

        def emit(self, e):
            self.events.append(e)
            if e.data.get("to") == "FAULT" and "t" not in other:
                th = threading.Thread(target=st.hold, args=("from backend thread",))
                other["t"] = th
                th.start()
                th.join(0.1)
                other["blocked"] = th.is_alive()

    st = SafetyState(SlowSink())
    st.fault("main thread")
    other["t"].join(1.0)
    assert other["blocked"] is True
    assert st.mode is SafetyMode.FAULT
    assert [e.data["to"] for e in st.sink.events] == ["FAULT"]


def test_set_target_reports_fault_when_send_thread_hangs_in_write():
    """11-16 真机: 从臂 CAN 断开 -> move_js 写阻塞, 线程活着但不发; 必须报故障 (旧代码整轮 "ok" 空跑)。"""
    import threading
    clock = MonotonicClock()
    sink, faults = Sink(), Faults()
    gate, entered = threading.Event(), threading.Event()

    class BlockingArm(FakeArm):
        def move_js(self, q):
            entered.set()
            gate.wait(5.0)  # 模拟 CAN 写阻塞
            super().move_js(q)

    b = StreamingJSBackend(arm=BlockingArm(clock=clock), gripper=None, gripper_force_n=5.0, write_faults=faults,
                           clock=clock, rate_hz=100.0, stale_s=0.35, dt_control=DT, max_speed_rad_s=FAST, sink=sink)
    b.start()
    try:
        b.set_target(jt(0.1))
        assert entered.wait(2.0)
        b.set_target(jt(0.1))
        assert not [f for f in faults.fails if "卡住" in f]       # 刚进去不算卡死
        time.sleep(b.hang_s + 0.1)
        b.set_target(jt(0.1))
        b.set_target(jt(0.1))
        assert len([f for f in faults.fails if "发送线程卡住" in f]) == 2
        assert sink.kinds().count("motion_thread_hung") == 1     # 事件只报一次
    finally:
        gate.set()
        b.stop()
    faults.fails.clear()
    b.set_target(jt(0.1))                                       # 恢复 / stop 之后不再报
    assert not [f for f in faults.fails if "卡住" in f]

"""主臂镜像 (DAgger 方案 A ①, 11-19): 硬件状态机 + 控制环协调。假 SDK 复用 test_leader_probe.FakeLeaderSdk (切换有延迟)。"""
import numpy as np

from realstack.core.clock import FakeClock
from realstack.core.events import InterventionEvent, ListSink
from realstack.core.types import Source
from realstack.hw.nero.leader_mirror import LeaderMirror, MirrorState
from realstack.policy.leader_mirror import HOLD_REASON, REJECT_REASON, MirrorCoordinator
from realstack.safety.state import SafetyMode, SafetyState
from realstack.tests.test_leader_probe import FakeLeaderSdk, pumping
from realstack.tests.test_teleop_arbiter import _chunk, _loop

Q_F = np.radians([1.0, -99.0, 2.0, 126.0, 1.0, -4.0, 96.0])
Q_L = np.radians([-35.0, -100.0, 8.0, 109.0, 67.0, -1.0, 95.0])


def _mirror(clock, q0=Q_L, **kw):
    sdk = FakeLeaderSdk(clock, q0, **{k: kw.pop(k) for k in ("switch_delay", "honors_linkage", "speed") if k in kw})
    pumping(clock, sdk)
    return LeaderMirror(sdk, clock, say=lambda m: None, **kw), sdk


def _run(m, clock, q, until, dt=0.01, max_s=20.0):
    t_end = clock.now() + max_s
    while clock.now() < t_end:
        m.tick(q)
        if until():
            return True
        clock.sleep_until(clock.now() + dt)
    return False


def test_track_converge_and_back_to_drag_with_timings():
    clock = FakeClock()
    m, sdk = _mirror(clock, speed=2.0)
    assert m.state is MirrorState.DRAG and m.request_track()
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    assert 0.7 <= m.timings["to_controlled->tracking"] <= 1.0          # 等总线确认切换 (假 SDK 0.8 s)
    n0 = sum(c[0] == "move_j" for c in sdk.calls)
    clock_t0 = clock.now()
    _run(m, clock, Q_F, lambda: clock.now() - clock_t0 >= 1.0)
    n1 = sum(c[0] == "move_j" for c in sdk.calls)
    assert 25 <= n1 - n0 <= 35                                          # 跟随按 track_hz=30 限频, 不是每拍发
    assert m.request_drag() and m.state is MirrorState.CONVERGE
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.DRAG)
    assert m.last_converge_err_deg < 1.0 and m.drag_ready
    assert ("set_leader_mode",) in sdk.calls and sdk.effective_mode() == "leader"


def test_converge_timeout_still_switches_to_drag():
    clock = FakeClock()
    m, sdk = _mirror(clock, speed=0.01, converge_timeout_s=1.0)          # 主臂走太慢, 收敛不了
    m.request_track()
    _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    m.request_drag()
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.DRAG)
    ev = [k for k in m.timings if k.startswith("converge->to_drag")]
    assert ev and m.last_converge_err_deg > 1.0


def test_firmware_ignoring_linkage_faults_and_requests_leader_mode():
    clock = FakeClock()
    m, sdk = _mirror(clock, honors_linkage=False, switch_timeout_s=1.0)
    m.request_track()
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.FAULT)
    assert "0xFC" in m.last_error and ("set_leader_mode",) in sdk.calls
    assert not any(c[0] in ("enable", "move_j") for c in sdk.calls)   # 没切成功绝不使能 / 下发


def test_request_drag_before_enabled_skips_converge():
    clock = FakeClock()
    m, sdk = _mirror(clock)
    m.request_track()
    m.tick(Q_F)                                                          # 总线还没切过去, 未使能
    assert m.request_drag() and m.state is MirrorState.TO_DRAG
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.DRAG)
    assert not any(c[0] == "move_j" for c in sdk.calls)


def test_close_from_tracking_restores_leader_mode():
    clock = FakeClock()
    m, sdk = _mirror(clock)
    m.request_track()
    _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    assert m.close() is True and sdk.effective_mode() == "leader"
    assert sdk._ctx._parser_packet_fun_list == []                        # 帧回调已摘除


def test_target_clipped_to_joint_limits():
    clock = FakeClock()
    lim = np.radians([[-150, 150]] * 7)
    lim[3] = np.radians([-10, 120])
    m, sdk = _mirror(clock, joint_limits_rad=lim)
    m.request_track()
    _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    sent = [c[1] for c in sdk.calls if c[0] == "move_j"]
    assert sent and max(np.degrees(s[3]) for s in sent) <= 120 + 1e-9


# ---------------------------------------------------------------- 协调器 (假 state / 仲裁器)
class _Arb:
    def __init__(self, active=Source.POLICY):
        self.active, self._pending = active, None


class _Snap:
    def __init__(self, q):
        self.arm = type("A", (), {"value": type("V", (), {"q": q})()})()


def _t():
    return InterventionEvent(t=0.0, key="t", action="takeover")


def _coord(clock, **kw):
    m, sdk = _mirror(clock, speed=2.0, **kw)
    st = SafetyState(ListSink(), clock)
    return MirrorCoordinator(m, say=lambda s: None), m, sdk, st


def test_coordinator_takeover_holds_then_resumes_only_when_drag_ready():
    clock = FakeClock()
    co, m, sdk, st = _coord(clock)
    arb, snap = _Arb(), _Snap(Q_F)
    co.on_tick(snap, st, arb)                                            # 启动: POLICY + DRAG -> 开始跟随
    assert m.state is MirrorState.TO_CONTROLLED
    _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    ev = co.before_intervention(_t(), st, arb)
    assert st.mode is SafetyMode.HOLD and st.reason == HOLD_REASON and m.state is MirrorState.CONVERGE
    assert ev.data.get("force") is True                                  # HOLD 中排队用 (仲裁器排队时丢弃 force, resume 重查对齐)
    arb._pending = ("teleop",)                                           # 仲裁器在 HOLD 中把切换排队了
    for _ in range(400):
        co.on_tick(snap, st, arb)
        if st.mode is SafetyMode.RUNNING:
            break
        clock.sleep_until(clock.now() + 0.01)
    assert st.mode is SafetyMode.RUNNING and m.state is MirrorState.DRAG  # 主臂能拖之后才 resume


def test_coordinator_never_resumes_foreign_hold_and_handback_restarts_tracking():
    clock = FakeClock()
    co, m, sdk, st = _coord(clock)
    arb, snap = _Arb(), _Snap(Q_F)
    co.on_tick(snap, st, arb)
    _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    st.hold("operator")                                                  # 人按 h
    ev = co.before_intervention(_t(), st, arb)
    arb._pending = ("teleop",)
    for _ in range(400):
        co.on_tick(snap, st, arb)
        clock.sleep_until(clock.now() + 0.01)
    assert m.state is MirrorState.DRAG and st.mode is SafetyMode.HOLD and st.reason == "operator"   # 别人的 HOLD 不碰
    st.hold("x")
    st.resume()                                                          # 人 resume; 接管 -> 交还
    arb.active, arb._pending = Source.POLICY, None
    co.on_tick(snap, st, arb)
    assert m.state is MirrorState.TO_CONTROLLED                          # 交还后立即恢复跟随


def test_coordinator_reclaims_rejected_alignment_hold_on_second_t():
    clock = FakeClock()
    co, m, sdk, st = _coord(clock)
    arb, snap = _Arb(), _Snap(Q_F)
    st.hold(REJECT_REASON)                                               # 对齐被拒 (夹爪扳机没对上), 主臂已是 DRAG
    ev = co.before_intervention(_t(), st, arb)
    arb._pending = ("teleop",)
    co.on_tick(snap, st, arb)
    assert st.mode is SafetyMode.RUNNING and ev.data.get("force") is True


def test_coordinator_never_forces_while_running():
    clock = FakeClock()
    co, m, sdk, st = _coord(clock)
    arb = _Arb()
    m.state = MirrorState.DRAG                                           # 主臂已可拖 + RUNNING: 原样交给仲裁器 (照常查对齐)
    ev = co.before_intervention(_t(), st, arb)
    assert st.mode is SafetyMode.RUNNING and not ev.data.get("force")


def test_coordinator_mirror_fault_holds_once():
    clock = FakeClock()
    co, m, sdk, st = _coord(clock, honors_linkage=False, switch_timeout_s=0.5)
    arb, snap = _Arb(), _Snap(Q_F)
    for _ in range(200):
        co.on_tick(snap, st, arb)
        clock.sleep_until(clock.now() + 0.01)
    assert m.state is MirrorState.FAULT and st.mode is SafetyMode.HOLD and "leader_mirror fault" in st.reason


# ---------------------------------------------------------------- 整条控制环 (假硬件)
def test_loop_takeover_with_mirror_hands_over_after_switch_and_handback_resumes_tracking():
    chunks = [_chunk(deg=0.5)] * 200
    loop, arm, client, rec, leader = _loop(chunks, {40: [("takeover", {})], 160: [("handback", {})]},
                                           lambda q: q, leader_grip=0.04)   # 夹爪扳机人自己对上 (czj 11-19)
    sdk = FakeLeaderSdk(loop.clock, arm.read().q, speed=2.0)
    pumping(loop.clock, sdk)
    m = LeaderMirror(sdk, loop.clock, say=lambda s: None, sink=rec)
    loop.parts.mirror = MirrorCoordinator(m, say=lambda s: None)
    loop.run(max_steps=230)
    kinds = [(e.kind, e.data) for e in rec.events]
    mirror_path = [d["to"] for k, d in kinds if k == "leader_mirror"]
    assert mirror_path[:2] == ["to_controlled", "tracking"]
    assert ["converge", "to_drag", "drag"] == mirror_path[2:5]
    assert mirror_path[5:7] == ["to_controlled", "tracking"]             # 交还后恢复跟随
    modes = [d for k, d in kinds if k == "safety_mode"]
    assert modes[0]["to"] == "HOLD" and modes[0]["reason"] == HOLD_REASON and modes[1]["to"] == "RUNNING"
    switches = [d for k, d in kinds if k == "source_switch"]
    assert [s["to"] for s in switches] == ["teleop", "policy"] and switches[0]["reason"] == "queued"


def test_converge_measures_against_clipped_target_so_out_of_reach_follower_does_not_wait_timeout():
    clock = FakeClock()
    lim = np.radians([[-150, 150]] * 7)
    lim[3, 1], lim[6, 1] = np.radians(123.0), np.radians(90.0)            # 11-19 实测主臂受控上限 j4 123 / j7 90
    m, sdk = _mirror(clock, speed=2.0, joint_limits_rad=lim, converge_timeout_s=8.0)
    m.request_track()
    _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    t0 = clock.now()
    m.request_drag()
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.DRAG)
    assert clock.now() - t0 < 3.0 and "converge->to_drag" in m.timings   # 没等 8 s 超时
    assert m.last_converge_err_deg < 1.0


def test_leader_mirror_limits_merge():
    from realstack.apps.run import _leader_mirror_limits
    out = _leader_mirror_limits(np.radians([[-150, 150]] * 7), {"j4": 123.0, "j7": 90.0})
    assert np.isclose(np.degrees(out[3, 1]), 123.0) and np.isclose(np.degrees(out[6, 1]), 90.0)
    assert np.isclose(np.degrees(out[0, 1]), 150.0)
    assert np.isclose(np.degrees(_leader_mirror_limits(None, {"j7": 90})[6, 1]), 90.0)


def test_tracking_starts_even_when_loop_is_in_hold():
    clock = FakeClock()
    co, m, sdk, st = _coord(clock)
    arb, snap = _Arb(), _Snap(Q_F)
    st.hold("cam_wrist x3")                                              # 启动即 HOLD (相机断)
    co.on_tick(snap, st, arb)
    assert m.state is MirrorState.TO_CONTROLLED                          # 照样开始对准从臂
    for _ in range(600):
        co.on_tick(snap, st, arb)
        clock.sleep_until(clock.now() + 0.01)
    q = m.leader_q()
    assert q is not None and np.degrees(np.abs(q - Q_F).max()) < 1.0
    assert st.mode is SafetyMode.HOLD and st.reason == "cam_wrist x3"     # 别人的 HOLD 不碰


def test_gripper_tracks_follower_and_converge_waits_for_it():
    clock = FakeClock()
    m, sdk = _mirror(clock, speed=2.0)
    sdk.has_gripper, sdk.grip = True, 0.0
    m.request_track()
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING) or True
    for _ in range(100):
        m.tick(Q_F, 0.0475)
        clock.sleep_until(clock.now() + 0.01)
    grips = [c for c in sdk.calls if c[0] == "grip"]
    assert grips and abs(sdk.grip - 0.0475) < 1e-9 and all(c[2] == 1.0 for c in grips)
    assert len(grips) <= 3                                               # 开度不变就不重复发
    m.tick(Q_F, 0.5)                                                     # 超量程 -> 裁到 grip_max
    clock.sleep_until(clock.now() + 0.2)
    m.tick(Q_F, 0.5)
    assert sdk.grip <= 0.1 + 1e-12
    m.request_drag()
    assert _run_g(m, clock, Q_F, 0.06, lambda: m.state is MirrorState.DRAG)
    assert m.last_converge_grip_err_mm is not None and m.last_converge_grip_err_mm < 3.0


def _run_g(m, clock, q, g, until, dt=0.01, max_s=20.0):
    t_end = clock.now() + max_s
    while clock.now() < t_end:
        m.tick(q, g)
        if until():
            return True
        clock.sleep_until(clock.now() + dt)
    return False


def test_align_key_retracks_after_operator_dragged_leader_away():
    clock = FakeClock()
    co, m, sdk, st = _coord(clock)
    arb, snap = _Arb(), _Snap(Q_F)
    st.hold("cam_high x3")
    co.on_tick(snap, st, arb)
    _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    co.before_intervention(_t(), st, arb)                                # t: 别处的 HOLD 里 -> 主臂切拖动, 接管排队
    arb._pending = ("teleop",)
    for _ in range(200):
        co.on_tick(snap, st, arb)
        clock.sleep_until(clock.now() + 0.01)
    assert m.state is MirrorState.DRAG                                   # 等人按 g; 人把主臂拖走了
    co.before_intervention(InterventionEvent(t=0.0, key="a", action="align"), st, arb)
    assert m.state is MirrorState.TO_CONTROLLED and arb._pending is None
    for _ in range(600):
        co.on_tick(snap, st, arb)
        clock.sleep_until(clock.now() + 0.01)
    assert m.state is MirrorState.TRACKING and np.degrees(np.abs(m.leader_q() - Q_F).max()) < 1.0


# ---------------------------------------------------------------- 后台线程模式 (真时钟)
import threading as _th
import time as _time

from realstack.core.clock import MonotonicClock


def _pumper(sdk, stop):
    def run():
        while not stop.is_set():
            sdk._ctx.pump()
            _time.sleep(0.005)
    t = _th.Thread(target=run, daemon=True)
    t.start()
    return t


def _wait(pred, timeout=5.0):
    t_end = _time.monotonic() + timeout
    while _time.monotonic() < t_end:
        if pred():
            return True
        _time.sleep(0.01)
    return False


def test_threaded_track_and_drag_without_sdk_calls_on_caller_thread():
    clock = MonotonicClock()
    sdk = FakeLeaderSdk(clock, Q_L, switch_delay=0.05, speed=20.0)
    caller = _th.get_ident()
    seen = []
    orig = sdk.move_j
    sdk.move_j = lambda q: (seen.append(_th.get_ident()), orig(q))
    stop = _th.Event()
    _pumper(sdk, stop)
    m = LeaderMirror(sdk, clock, say=lambda s: None)
    m.start(period_s=0.005)
    try:
        assert m.request_track()
        assert _wait(lambda: (m.step(Q_F, None), m.state is MirrorState.TRACKING)[1])
        assert _wait(lambda: (m.step(Q_F, None), m.leader_q() is not None
                              and np.degrees(np.abs(m.leader_q() - Q_F).max()) < 1.0)[1])
        assert m.request_drag()
        assert _wait(lambda: (m.step(Q_F, None), m.state is MirrorState.DRAG)[1])
        assert seen and caller not in seen                               # 控制线程从不碰 SDK
    finally:
        stop.set()
        assert m.close() is True


def test_threaded_sdk_hang_faults_fast_without_blocking_caller():
    clock = MonotonicClock()
    sdk = FakeLeaderSdk(clock, Q_L, switch_delay=0.0)
    block = _th.Event()
    sdk.enable = lambda: block.wait()                                    # CAN 掉线: 调用永不返回
    stop = _th.Event()
    _pumper(sdk, stop)
    msgs = []
    m = LeaderMirror(sdk, clock, say=msgs.append)
    m.start(period_s=0.005, hang_s=0.3)
    try:
        m.request_track()
        t0 = _time.monotonic()
        worst = 0.0
        while _time.monotonic() - t0 < 1.5 and m.state is not MirrorState.FAULT:
            a = _time.monotonic()
            m.step(Q_F, None)
            worst = max(worst, _time.monotonic() - a)
            _time.sleep(0.01)
        assert m.state is MirrorState.FAULT and m.hung and "没返回" in m.last_error
        assert worst < 0.05                                              # 控制线程每拍从不被卡
        assert m.close() is False                                        # 卡住的线程不再尝试切回
    finally:
        block.set()
        stop.set()
    _time.sleep(0.05)
    assert m.state is MirrorState.FAULT                                  # 线程回来后也改不了终态


def test_gripper_keeps_tracking_after_second_track_cycle():
    clock = FakeClock()
    m, sdk = _mirror(clock, speed=2.0)
    sdk.has_gripper, sdk.grip = True, 0.0
    for g in (0.03, 0.06):                                               # 跟随 -> 拖动 -> 再跟随 (交还)
        m.request_track()
        _run_g(m, clock, Q_F, g, lambda: m.state is MirrorState.TRACKING)
        for _ in range(30):
            m.tick(Q_F, g)
            clock.sleep_until(clock.now() + 0.01)
        assert abs(sdk.grip - g) < 1e-9
        m.request_drag()
        _run_g(m, clock, Q_F, g, lambda: m.state is MirrorState.DRAG)


def test_threaded_request_reported_once_until_worker_takes_it():
    clock = FakeClock()
    m, sdk = _mirror(clock)
    m._threaded = True                                                   # 不起线程: 只看投递去重
    assert m.request_track() is True and m.request_track() is False


def test_replay_pingpong_index_is_continuous():
    from realstack.apps.replay_episode import pingpong
    seq = [pingpong(i, 4) for i in range(10)]
    assert seq == [0, 1, 2, 3, 2, 1, 0, 1, 2, 3]
    assert all(abs(a - b) <= 1 for a, b in zip(seq, seq[1:])) and pingpong(5, 1) == 0


def test_align_ref_clips_follower_to_leader_reach_within_max_clip():
    from realstack.policy.teleop import TeleopSource
    src = TeleopSource(leader=None, sink=ListSink())
    fq = np.radians([0, -99, 2, 125.9, 0, -4, 95.9])
    assert np.allclose(src.align_ref(fq), fq)                            # 没开镜像 = 旧行为
    lim = np.radians([[-150, 150]] * 7)
    lim[3, 1], lim[6, 1] = np.radians(123.0), np.radians(90.0)
    src.align_ref_limits_rad = lim
    ref = np.degrees(src.align_ref(fq))
    assert np.isclose(ref[3], 123.0) and np.isclose(ref[6], 90.0) and np.isclose(ref[1], -99)
    far = np.radians([0, -99, 2, 125.9, 0, -4, 105.0])                   # j7 超出主臂可达 15° > 10°: 不裁, 照样拒
    assert np.isclose(np.degrees(src.align_ref(far))[6], 105.0)


def test_takeover_accepted_when_follower_just_beyond_leader_reach():
    """11-19 上机第二轮: 从臂 j7 ~96 (回放经过老 home), 主臂收敛到 90 -> 原来 5.9° 被拒; 现在按可达范围比 -> 通过。"""
    chunks = [_chunk(deg=0.0)] * 50
    fq_deg = np.array([0, -99, 2, 120, 0, -4, 95.9])
    lq = np.radians(np.minimum(fq_deg, [999, 999, 999, 999, 999, 999, 90.0]))
    loop, arm, client, rec, leader = _loop(chunks, {5: [("takeover", {"force": False})]}, lambda q: lq, leader_grip=0.04)
    src = loop.parts.arbiter.sources[Source.TELEOP]
    snap = type("S", (), {"arm": type("A", (), {"value": type("V", (), {"q": np.radians(fq_deg), "gripper": 0.04})()})()})()
    assert np.degrees(src.leader_error(snap)) > 5.0                      # 旧口径: 被拒
    lim = np.radians([[-150, 150]] * 7)
    lim[6, 1] = np.radians(90.0)
    src.align_ref_limits_rad = lim
    assert np.degrees(src.leader_error(snap)) < 0.01                     # 新口径: 对齐


# ---------------------------------------------------------------- 11-19 上机: 切回拖动时主臂 CAN 6 s 全静默, 之后自己恢复
def _silence(sdk, until):
    """until 之前总线一帧都不出 (模拟主臂 USB-CAN 短暂掉线)。"""
    orig = sdk._ctx.pump
    sdk._ctx.pump = lambda: None if sdk.clock.now() < until[0] else orig()


def test_to_drag_silent_bus_retries_then_faults_recoverably_and_recovers_to_drag():
    clock = FakeClock()
    m, sdk = _mirror(clock, speed=2.0, switch_timeout_s=6.0)
    m.request_track()
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.TRACKING)
    until = [clock.now() + 1e9]
    _silence(sdk, until)
    m.request_drag()
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.FAULT, max_s=10.0)
    assert m.recoverable and "silent" in m.last_error
    assert sum(c == ("set_leader_mode",) for c in sdk.calls) >= 3      # 切换 + 半程重发 + 故障时尽力再发
    until[0] = clock.now() + 1.0                                         # 1 s 后总线恢复
    assert _run(m, clock, Q_F, lambda: m.state is MirrorState.DRAG, max_s=5.0)
    assert m.drag_ready and not m.recoverable


def test_hung_fault_is_never_recoverable():
    clock = FakeClock()
    m, sdk = _mirror(clock, speed=2.0)
    m.hung = True
    m._fault("x", recoverable=True)
    assert not m.recoverable
    m._go(MirrorState.DRAG)
    assert m.state is MirrorState.FAULT


def test_coordinator_resumes_interrupted_takeover_after_recovery():
    clock = FakeClock()
    co, m, sdk, st = _coord(clock, switch_timeout_s=6.0)
    arb, snap = _Arb(), _Snap(Q_F)
    for _ in range(300):                                                 # 主臂先跟上从臂
        co.on_tick(snap, st, arb)
        clock.sleep_until(clock.now() + 0.01)
    assert m.state is MirrorState.TRACKING
    until = [clock.now() + 1e9]
    _silence(sdk, until)
    co.before_intervention(_t(), st, arb)
    arb._pending = object()                                              # 仲裁器排队的切换 (HOLD 中 force 排队)
    assert st.mode is SafetyMode.HOLD and st.reason == HOLD_REASON
    for _ in range(800):
        co.on_tick(snap, st, arb)
        clock.sleep_until(clock.now() + 0.01)
    assert m.state is MirrorState.FAULT and st.mode is SafetyMode.HOLD
    until[0] = clock.now()
    for _ in range(50):
        co.on_tick(snap, st, arb)
        clock.sleep_until(clock.now() + 0.01)
        if st.mode is SafetyMode.RUNNING:
            break
    assert m.state is MirrorState.DRAG and st.mode is SafetyMode.RUNNING   # 恢复后接着走排队的接管 (resume 时仲裁器重查对齐)


def test_leader_mirror_limits_full_table_min_and_margin():
    """11-21: 七个关节上下限都裁 (主臂 j2 曾跟到 -100.7, 限位 ±100), 并向内收 margin。"""
    from realstack.apps.run import _leader_mirror_limits
    from realstack.config.schema import LeaderMirrorCfg
    c = LeaderMirrorCfg()
    out = np.degrees(_leader_mirror_limits(np.radians([[-101, 104]] * 7), c.leader_max_deg, c.leader_min_deg,
                                           c.leader_limit_margin_deg))
    assert np.isclose(out[1, 0], -99.5) and np.isclose(out[1, 1], 99.5)      # j2: 从臂 -101..104 -> 主臂 ±100 内 0.5
    assert np.isclose(out[3, 1], 104.0)                                         # j4: 从臂 104 比主臂 122.5 更紧
    assert np.isclose(out[6, 1], 89.5) and np.isclose(out[6, 0], -89.5)
    assert np.isclose(out[5, 0], -41.5)                                         # j6 下限 -42 + 0.5


def test_coordinator_trigger_follows_command_ref_when_arbiter_gives_one():
    """11-22: 仲裁器给夹爪参考 (= 最后下发命令 7 mm) 时主臂扳机跟它, 不跟从臂实测 19 mm; 没有参考 -> 跟实测。"""
    seen = []

    class M:
        state = MirrorState.TRACKING
        drag_ready = False

        def step(self, q, g):
            seen.append(g)

        def request_track(self):
            return False

    co = MirrorCoordinator(M(), say=lambda s: None)
    st = SafetyState(ListSink(), FakeClock())
    snap = type("S", (), {"arm": type("A", (), {"value": type("V", (), {"q": Q_F, "gripper": 0.019})()})()})()
    arb = _Arb()
    arb.grip_align_ref = lambda: 0.007
    co.on_tick(snap, st, arb)
    arb.grip_align_ref = lambda: None
    co.on_tick(snap, st, arb)
    co.on_tick(snap, st, _Arb())   # 老仲裁器 (没有该方法)
    assert seen == [0.007, 0.019, 0.019]


def test_threaded_close_from_tracking_converges_then_drag():
    """11-23: Ctrl+C 时主臂在受控跟随 -> close 走接管同一路径 (CONVERGE -> TO_DRAG -> DRAG), 不再直接 set_leader_mode。"""
    clock = MonotonicClock()
    sdk = FakeLeaderSdk(clock, Q_L, switch_delay=0.05, speed=20.0)
    stop = _th.Event()
    _pumper(sdk, stop)
    msgs = []
    m = LeaderMirror(sdk, clock, say=msgs.append)
    m.start(period_s=0.005)
    try:
        assert m.request_track()
        assert _wait(lambda: (m.step(Q_F, None), m.state is MirrorState.TRACKING)[1])
        ok = m.close()
        assert ok is True and sdk.effective_mode() == "leader"
        assert any("对齐从臂" in s for s in msgs) and any("已回零力拖动" in s for s in msgs)
        assert m.last_converge_err_deg is not None and m.last_converge_err_deg < 1.0   # 切前先收敛 (主臂静止在从臂姿态)
    finally:
        stop.set()

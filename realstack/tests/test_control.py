import math

import numpy as np

from realstack.control.base import MotionBackend, motion_registry
from realstack.control.home import HomeMover
from realstack.control.movej import MoveJBackend
from realstack.core.clock import FakeClock
from realstack.core.types import JointTarget
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyMode, SafetyState


class _Sink:
    def __init__(self):
        self.events = []

    def emit(self, e):
        self.events.append(e)


class CpvArm(FakeArm):
    """move_cpv 真正驱动目标; frozen 轴不动。"""
    frozen: set = set()

    def move_cpv(self, joint, pos):
        super().move_cpv(joint, pos)
        if joint not in self.frozen:
            self._step()
            self._target[joint - 1] = pos


def _faults(n=3):
    st = SafetyState(_Sink(), FakeClock())
    return FaultCounter("write", n, st), st


def test_movej_passes_target_exactly():
    arm, grip = FakeArm(), FakeGripper()
    f, _ = _faults()
    b = MoveJBackend(arm, grip, 5.0, f)
    assert isinstance(b, MotionBackend) and "movej" in motion_registry._items
    q = np.linspace(-1, 1, 7)
    b.start()
    b.set_target(JointTarget(q=q, gripper=0.03))
    assert np.array_equal(arm.commands[0][1], q)
    assert grip.commands == [("write", 0.03, 5.0)]
    assert b.status()["n_targets"] == 1


def test_movej_no_gripper():
    arm = FakeArm()
    f, _ = _faults()
    MoveJBackend(arm, None, 5.0, f).set_target(JointTarget(q=np.zeros(7), gripper=0.02))
    assert len(arm.commands) == 1


def test_movej_three_failures_hold():
    class Bad(FakeArm):
        def move_j(self, q):
            raise RuntimeError("can busy")
    f, st = _faults(3)
    b = MoveJBackend(Bad(), FakeGripper(), 5.0, f)
    for _ in range(2):
        b.set_target(JointTarget(q=np.zeros(7), gripper=0.0))
    assert st.mode is SafetyMode.RUNNING
    b.set_target(JointTarget(q=np.zeros(7), gripper=0.0))  # 不抛异常
    assert st.mode is SafetyMode.HOLD


def test_home_reached():
    clk = FakeClock()
    arm = CpvArm(clock=clk, tau=0.2)
    qh = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7])
    r = HomeMover(arm, FakeGripper(clock=clk), 5.0, clk).go(qh, 0.04)
    assert r.reached and r.max_err_rad < math.radians(1.0)


def test_home_frozen_joint_times_out():
    clk = FakeClock()
    arm = CpvArm(clock=clk, tau=0.2)
    arm.frozen = {4}
    qh = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7])
    r = HomeMover(arm, None, 5.0, clk, timeout_s=3.0).go(qh, 0.0)
    assert not r.reached
    assert int(np.argmax(r.per_joint_err)) == 3  # j4
    assert clk.now() >= 3.0


def test_send_only_sequence():
    arm, grip = FakeArm(), FakeGripper()
    clk = FakeClock()
    q = np.arange(7) * 0.1
    HomeMover(arm, grip, 5.0, clk).send_only(q, 0.04)
    assert [(c[0], c[1]) for c in arm.commands] == [("move_cpv", j) for j in range(1, 8)]
    assert [c[2] for c in arm.commands] == list(q)
    assert grip.commands == [("write", 0.04, 5.0)]
    assert clk.now() == 0.0


def test_movej_both_fail_in_one_frame_counts_once():
    class BadArm(FakeArm):
        def move_j(self, q):
            raise RuntimeError("arm")

    class BadGrip(FakeGripper):
        def write(self, *a, **k):
            raise RuntimeError("grip")

    f, st = _faults(3)
    b = MoveJBackend(BadArm(), BadGrip(), 5.0, f)
    b.start()
    t = JointTarget(q=np.zeros(7), gripper=0.03)
    b.set_target(t); b.set_target(t)
    assert st.mode is SafetyMode.RUNNING and f.count == 2
    b.set_target(t)
    assert st.mode is SafetyMode.HOLD


class DropFirstCpvArm(CpvArm):
    """第一次给 drop 里的关节发 cpv 时丢帧 (= 上机 11-11 j6 一动不动)。"""
    def __init__(self, drop, **kw):
        super().__init__(**kw)
        self.drop = set(drop)

    def move_cpv(self, joint, pos):
        if joint in self.drop:
            self.drop.discard(joint)
            self.commands.append(("move_cpv_dropped", joint, pos))
            return
        super().move_cpv(joint, pos)


def test_home_resends_cpv_to_stalled_joint_after_dropped_frame():
    clk = FakeClock()
    arm = DropFirstCpvArm({6}, clock=clk, tau=0.2)
    qh = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7])
    hm = HomeMover(arm, None, 5.0, clk, timeout_s=10.0)
    r = hm.go(qh, 0.0)
    assert r.reached, r.per_joint_err
    sent = [c[1] for c in arm.commands if c[0] == "move_cpv"]
    assert sent.count(6) >= 1 and hm.resends >= 1
    assert all(sent.count(j) == 1 for j in (1, 2, 3, 4, 5, 7))   # 在动 / 已到位的关节不重发


class _LossyGripper(FakeGripper):
    """前 n 次 write 丢掉 (模拟 CAN 单帧夹爪指令丢失); block_at 以下合不上 (夹着东西)。"""
    def __init__(self, drop=0, block_at=None, **kw):
        super().__init__(**kw)
        self.drop, self.block_at = drop, block_at

    def write(self, width_m, force_n):
        if self.drop > 0:
            self.drop -= 1
            self.commands.append(("dropped", float(width_m), float(force_n)))
            return
        if self.block_at is not None:
            width_m = max(width_m, self.block_at)
        super().write(width_m, force_n)


def test_home_gripper_lost_frame_is_resent():
    """11-11 上机: home 偶发夹爪不闭 = 单帧指令丢失; 现在读回发现没动就重发。"""
    clk = FakeClock()
    arm = CpvArm(clock=clk, tau=0.2)
    g = _LossyGripper(drop=1, width0=0.076, clock=clk)
    hm = HomeMover(arm, g, 5.0, clk)
    hm.go(np.zeros(7), 0.0005)
    assert hm.grip_status[0] == "reached" and hm.grip_resends == 1


def test_home_gripper_blocked_by_object_is_not_resent():
    clk = FakeClock()
    arm = CpvArm(clock=clk, tau=0.2)
    g = _LossyGripper(block_at=0.045, width0=0.076, clock=clk)
    hm = HomeMover(arm, g, 5.0, clk)
    hm.go(np.zeros(7), 0.0005)
    st, w = hm.grip_status
    assert st == "blocked" and abs(w - 0.045) < 1e-3 and hm.grip_resends == 0


def test_home_gripper_dead_reports_no_move():
    clk = FakeClock()
    arm = CpvArm(clock=clk, tau=0.2)
    g = _LossyGripper(drop=99, width0=0.076, clock=clk)
    hm = HomeMover(arm, g, 5.0, clk)
    r = hm.go(np.zeros(7), 0.0005)
    assert r.reached and hm.grip_status[0] == "no_move"


def test_home_go_release_opens_first_then_moves_then_closes():
    """11-11 czj: 回 home 前先张开夹爪放下东西, 到位后再闭; 关节移动全程夹爪保持张开。"""
    clk = FakeClock()
    log = []

    class A(CpvArm):
        def move_cpv(self, joint, pos):
            log.append(("cpv", joint))
            super().move_cpv(joint, pos)

    class G(FakeGripper):
        def write(self, w, f):
            log.append(("grip", round(w, 4)))
            super().write(w, f)
    arm, g = A(clock=clk, tau=0.2), G(width0=0.045, clock=clk)
    hm = HomeMover(arm, g, 5.0, clk)
    r = hm.go_release(np.zeros(7), 0.0005, 0.076)
    assert r.reached and hm.open_status[0] == "reached" and hm.grip_status[0] == "reached"
    first_cpv = next(i for i, e in enumerate(log) if e[0] == "cpv")
    grips = [(i, e[1]) for i, e in enumerate(log) if e[0] == "grip"]
    assert grips[0] == (0, 0.076)                                    # 第一件事: 张开
    assert all(w == 0.076 for i, w in grips if i < max(i for i, e in enumerate(log) if e[0] == "cpv"))
    assert grips[-1][1] == 0.0005 and grips[-1][0] > first_cpv      # 最后: 闭合


def test_do_home_uses_half_speed_and_restores(capsys):
    """11-11 czj: home / recover 回 SAFE_HOME 慢一半 (= speed_percent // 2), 结束恢复 speed_percent。"""
    from realstack.apps.ops import do_home
    from realstack.config.loader import load_profile
    clk = FakeClock()
    speeds = []

    class A(CpvArm):
        def set_speed_percent(self, p):
            speeds.append(p)
    prof = load_profile("collect_software_fast")
    do_home(prof, A(clock=clk, tau=0.2), FakeGripper(clock=clk), clk)
    assert speeds == [15, 30]                      # collect_software_fast 30% (11-19 czj) -> 回 home 15%, 结束恢复
    assert load_profile("b3_sync").hardware.home_speed == 15

"""leader-probe (主臂 零力拖动<->受控 切换探针) 假 SDK 演练: 每条路径 (完成 / 中止 / 固件不认 / 限位外) 都要把主臂切回主臂模式。"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.apps.leader_probe import LeaderProbe, ProbeCfg, leader_probe_main, observe
from realstack.core.clock import FakeClock
from realstack.core.types import ArmState


class FakeCtx:
    def __init__(self, robot):
        self.robot = robot
        self._parser_packet_fun_list = []

    def register_parser_packet_fun(self, cb):  # 注册即按当前 (生效的) 模式灌一窗帧
        self._parser_packet_fun_list.append(cb)
        self._emit_to([cb])

    def _emit_to(self, cbs):
        ids = [0x251, 0x252] if self.robot.effective_mode() == "controlled" else [0x155, 0x156]
        for _ in range(10):
            for a in ids:
                for cb in cbs:
                    cb(NS(arbitration_id=a))

    def pump(self):  # 常驻回调 (主臂镜像的总线监测) 用: 按当前模式给所有已注册回调各灌一批
        self._emit_to(list(self._parser_packet_fun_list))


def pumping(clock, sdk):
    """让 FakeClock 每次 sleep_until 后都按主臂当前模式出一批帧 (模拟总线持续出帧)。返回同一个 clock。"""
    orig = clock.sleep_until

    def sleep_until(t):
        orig(t)
        sdk._ctx.pump()
    clock.sleep_until = sleep_until
    return clock


class FakeLeaderSdk:
    OPTIONS = NS(MOTION_MODE=NS(J="j"), EFFECTOR=NS(AGX_GRIPPER="agx_gripper"))

    def __init__(self, clock, q0, switch_delay=0.8, honors_linkage=True, speed=0.5):
        self.clock, self.q = clock, np.asarray(q0, float)
        self._ctx = FakeCtx(self)
        self.mode, self.mode_at = "leader", -1e9
        self.switch_delay, self.honors_linkage, self.speed = switch_delay, honors_linkage, speed
        self.enabled, self.move = False, None
        self.calls = []

    def effective_mode(self):
        return self.mode if self.clock.now() >= self.mode_at + self.switch_delay else self._prev

    def _set(self, mode):
        self._prev = self.effective_mode() if hasattr(self, "_prev") else "leader"
        self.mode, self.mode_at = mode, self.clock.now()

    def _cur_q(self):
        if self.move is None:
            return self.q
        t0, q0, tgt = self.move
        d = tgt - q0
        n = np.abs(d).max()
        f = 1.0 if n == 0 else min(1.0, self.speed * (self.clock.now() - t0) / n)
        return q0 + f * d

    def get_firmware(self, timeout=1.0):
        return NS(msg={"software_version": "1.121"})

    def get_arm_status(self):
        return NS(msg="ok")

    def get_leader_joint_angles(self):
        return NS(msg=list(self._cur_q())) if self.effective_mode() == "leader" else None

    def get_joint_angles(self):
        return NS(msg=list(self._cur_q())) if self.effective_mode() == "controlled" else None

    def _set_leader_follower_config(self, linkage_config=0x00):
        self.calls.append(("linkage", linkage_config))        # 0x00 = 协议 "无效": 真机实测不切 (11-19)

    def set_normal_mode(self):
        self.calls.append(("set_normal_mode",))

    def set_follower_mode(self):
        self.calls.append(("linkage", 0xFC))
        if self.honors_linkage:
            self._set("controlled")

    def set_leader_mode(self):
        self.calls.append(("set_leader_mode",))
        self.q, self.move, self.enabled = self._cur_q(), None, False
        self._set("leader")

    def enable(self):
        self.calls.append(("enable",))
        self.enabled = self.effective_mode() == "controlled"
        return self.enabled

    def set_speed_percent(self, p):
        self.calls.append(("speed", p))

    def set_motion_mode(self, m):
        self.calls.append(("motion_mode", m))

    def init_effector(self, kind):
        if not getattr(self, "has_gripper", False):
            raise RuntimeError("no effector")
        if getattr(self, "_eff_inited", False):   # = pyAgxArm: 同一实例只能 init 一次
            raise RuntimeError("effector already initialized: agx_gripper")
        self._eff_inited = True
        sdk = self

        class _Eff:
            def get_gripper_status(self):
                return NS(msg=NS(value=sdk.grip)) if sdk.effective_mode() == "controlled" else None

            def move_gripper_m(self, value, force):
                sdk.calls.append(("grip", value, force))
                sdk.grip = value
        return _Eff()

    def move_j(self, q):
        assert self.enabled and self.effective_mode() == "controlled", "受控且使能后才能 move_j"
        self.calls.append(("move_j", list(q)))
        self.move = (self.clock.now(), self._cur_q().copy(), np.asarray(q, float))


class FakeFollower:
    robot = None

    def __init__(self, q):
        self.q = np.asarray(q, float)

    def read(self):
        return ArmState(q=self.q.copy(), gripper=None, status={})

    def release(self):
        pass


Q_LEADER = np.radians([-35.0, -100.0, 8.0, 109.0, 67.0, -1.0, 95.0])
Q_FOLLOWER = np.radians([1.0, -99.0, 2.0, 126.0, 1.0, -4.0, 96.0])
LIM = np.radians([[-150, 150]] * 7)


def _probe(confirm=None, cfg=None, lim=LIM, **kw):
    clock = FakeClock()
    leader = FakeLeaderSdk(clock, Q_LEADER, **kw)
    msgs = []
    p = LeaderProbe(leader, FakeFollower(Q_FOLLOWER), clock, cfg or ProbeCfg(hold_s=0.5, after_s=0.5),
                    joint_limits_rad=lim, confirm=confirm or (lambda s: True), say=msgs.append)
    return p, leader, msgs


def test_full_run_switches_aligns_and_returns_to_leader_mode():
    p, leader, _ = _probe()
    rep = p.run()
    assert rep.status == "ok", rep.msg
    s = rep.steps
    assert s["0"]["bus"]["ctrl"] > 0 and max(s["0"]["diff_deg"]) > 60
    assert 0.7 <= s["1"]["switch_s"] <= 1.2                    # 切换延迟被测出来 (假 SDK 0.8 s)
    assert max(s["3"]["final_err_deg"]) < 0.5                  # 对齐到从臂
    assert s["4"]["switch_s"] is not None and rep.leader_mode_restored is True
    assert leader.effective_mode() == "leader"
    kinds = [c[0] for c in leader.calls]
    assert kinds.index("linkage") < kinds.index("enable") < kinds.index("move_j") < kinds.index("set_leader_mode")


def test_operator_abort_after_leaving_leader_mode_restores_it():
    seen = []

    def confirm(prompt):
        seen.append(prompt)
        return not prompt.startswith("[3]")                    # 在第 3 步 (对齐) 前按 q
    p, leader, msgs = _probe(confirm=confirm)
    rep = p.run()
    assert rep.status == "abort" and "第 3 步" in rep.msg
    assert ("set_leader_mode",) in leader.calls and rep.leader_mode_restored is True
    assert leader.effective_mode() == "leader" and not any(c[0] == "move_j" and np.allclose(c[1], Q_FOLLOWER) for c in leader.calls)


def test_firmware_ignoring_linkage_aborts_at_step1_and_still_sends_restore():
    p, leader, msgs = _probe(honors_linkage=False, cfg=ProbeCfg(switch_timeout_s=1.0))
    rep = p.run()
    assert rep.status == "abort" and "0xFC" in rep.msg
    assert ("set_leader_mode",) in leader.calls and rep.leader_mode_restored is True
    assert not any(c[0] == "enable" for c in leader.calls)      # 没切成功就绝不使能


def test_not_in_leader_mode_at_start_aborts_without_touching_arm():
    p, leader, _ = _probe()
    leader.mode = leader._prev = "controlled"
    rep = p.run()
    assert rep.status == "abort" and "没有主臂控制帧" in rep.msg
    assert leader.calls == []                                   # 第 0 步只读, 什么都没发


def test_alignment_target_outside_joint_limits_is_refused():
    lim = LIM.copy()
    lim[3] = np.radians([-10, 120])                             # 从臂 j4=126 在限位外
    p, leader, _ = _probe(lim=lim)
    rep = p.run()
    assert rep.status == "abort" and "限位" in rep.msg
    assert not any(c[0] == "move_j" and np.allclose(c[1], Q_FOLLOWER) for c in leader.calls)
    assert rep.leader_mode_restored is True


def test_cli_with_injected_fakes_writes_report(tmp_path):
    clock = FakeClock()
    leader = FakeLeaderSdk(clock, Q_LEADER)
    rc = leader_probe_main(["--hold-s", "0.3"], leader_factory=lambda p: leader,
                           follower_factory=lambda p: (FakeFollower(Q_FOLLOWER), LIM), clock=clock,
                           confirm=lambda s: True, out_root=tmp_path)
    assert rc == 0
    reports = list(tmp_path.glob("leader_probe/*/report.json"))
    assert len(reports) == 1 and '"status": "ok"' in reports[0].read_text(encoding="utf-8")


def test_observe_counts_and_unregisters():
    clock = FakeClock()
    leader = FakeLeaderSdk(clock, Q_LEADER)
    c = observe(leader, clock)
    assert c["ctrl"] > 0 and c["fb"] == 0 and leader._ctx._parser_packet_fun_list == []

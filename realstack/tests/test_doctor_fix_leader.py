"""doctor --fix-leader 的子进程脚本 (_FIX) 用假 pyAgxArm 跑: 关节超出主臂限位时先收回再切 (11-21 上机真实故障)。"""
import math
import sys
import types

from realstack.apps import doctor


class _Msg:
    def __init__(self, msg):
        self.msg = msg


class _Lim:
    def __init__(self, lo, hi):
        self.min_angle_limit, self.max_angle_limit = math.radians(lo), math.radians(hi)


LEADER_LIM = [(-155, 155), (-100, 100), (-158, 158), (-58, 123), (-158, 158), (-42, 55), (-90, 90)]


class FakeLeader:
    def __init__(self, q_deg, refuse_when_over=True):
        self.q = [math.radians(x) for x in q_deg]
        self.refuse = refuse_when_over
        self.leader = False
        self.moves = 0
        self.OPTIONS = types.SimpleNamespace(MOTION_MODE=types.SimpleNamespace(J="J"))

    def connect(self): pass
    def enable(self): return True
    def set_speed_percent(self, p): self.speed = p
    def set_motion_mode(self, m): pass
    def get_joint_angle_vel_limits(self, j, timeout=1.0): return _Msg(_Lim(*LEADER_LIM[j - 1]))
    def get_joint_angles(self): return _Msg(list(self.q))

    def move_j(self, tgt):
        self.moves += 1
        self.q = list(tgt)

    def over(self):
        return any(not (math.radians(lo) <= x <= math.radians(hi)) for x, (lo, hi) in zip(self.q, LEADER_LIM))

    def set_leader_mode(self):
        self.leader = not (self.refuse and self.over())

    def get_leader_joint_angles(self): return _Msg(self.q) if self.leader else None


def _run_fix(monkeypatch, capsys, arm):
    fake = types.ModuleType("pyAgxArm")
    fake.AgxArmFactory = types.SimpleNamespace(create_arm=lambda cfg: arm)
    fake.ArmModel = types.SimpleNamespace(NERO="NERO")
    fake.NeroFW = types.SimpleNamespace(V112="V112")
    fake.create_agx_arm_config = lambda **k: k
    monkeypatch.setitem(sys.modules, "pyAgxArm", fake)
    monkeypatch.setattr(sys, "argv", ["x", "0"])
    monkeypatch.setattr("time.sleep", lambda s: None)
    exec(compile(doctor._FIX, "<fix>", "exec"), {"__name__": "__main__"})
    return capsys.readouterr().out


def test_fix_leader_pulls_over_limit_joints_back_then_switches(monkeypatch, capsys):
    arm = FakeLeader([3.2, -100.8, -7.4, 125.7, -0.7, -12.4, 97.2])     # 11-21 实测读数
    out = _run_fix(monkeypatch, capsys, arm)
    assert "OVER_LIMIT=" in out and "j2" in out and "j4" in out and "j7" in out
    assert arm.speed == 10 and arm.moves >= 1
    q = [math.degrees(x) for x in arm.q]
    assert abs(q[1] + 97.0) < 1e-6 and abs(q[3] - 120.0) < 1e-6 and abs(q[6] - 87.0) < 1e-6
    assert abs(q[0] - 3.2) < 1e-6 and abs(q[2] + 7.4) < 1e-6                  # 没超限的关节不动
    assert "LEADER_BACK=True" in out
    assert doctor._tagged(out, "OVER_LIMIT").startswith("j2")


def test_fix_leader_within_limits_does_not_move(monkeypatch, capsys):
    arm = FakeLeader([0, 10, 0, 100, 0, 0, 40])
    out = _run_fix(monkeypatch, capsys, arm)
    assert arm.moves == 0 and "OVER_LIMIT" not in out and "LEADER_BACK=True" in out

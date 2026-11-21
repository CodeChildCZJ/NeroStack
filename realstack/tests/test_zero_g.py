"""zero-g (MIT + 重力前馈逐档降刚度) 的假臂测试: 正常走完 / 前馈方向反 / 阻尼方向反 / 模型偏差下坠 /
按键结束 / Ctrl+C / 读失败 / 起始姿态拒绝 / 前馈截幅 / 换档不弹回 / CLI 演练落盘。

对标: ros2_control mock 驱动的上机脚本回归测试; 动力学用 hw/fake/mit_arm.py 的逐关节二阶仿真。
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from realstack.apps import gravity_check as gc
from realstack.apps import zero_g as zgm
from realstack.config.calib import load_joint_limits
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.hw.fake.arm import FakeGripper
from realstack.hw.fake.mit_arm import DEFAULT_VISCOUS, FakeMitArm

# 真机谐波减速器摩擦大 (上机 25x 刚度下进 MIT 不振铃); 默认假臂粘滞小, 25x 测试用这个
REAL_VISCOUS = tuple(20.0 * x for x in DEFAULT_VISCOUS)

PROFILE = load_profile(gc.DEFAULT_PROFILE)
LIMITS = load_joint_limits(PROFILE.safety.joint_limits_file)
P03 = {p.name: p for p in gc.load_poses()}["p03"].q


def _grav(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([0.0, -8.0 * math.sin(q[1] + 0.2), 0.4 * math.sin(q[2]),
                     -3.5 * math.cos(q[1] + q[3] - 1.2), 0.0, 0.05 * math.sin(q[5]), -0.15])


class _Model:
    def __init__(self, scale=1.0):
        self.scale = scale

    def torque(self, q):
        return self.scale * _grav(q)


class Keys:
    """每次被问返回 None, 直到攒够 wait 次 (= wait 拍 10 ms), 再吐下一个脚本按键。"""

    def __init__(self, seq, wait=150):
        self.seq, self.wait, self.n = list(seq), wait, 0

    def __call__(self):
        self.n += 1
        if self.n >= self.wait and self.seq:
            self.n = 0
            k = self.seq.pop(0)
            if isinstance(k, BaseException):
                raise k
            return k
        return None


def _mk(model_scale=1.0, true_scale=1.0, keys=None, auto=True, q0=P03, **arm_kw):
    clock = FakeClock()
    arm = FakeMitArm(q0=np.asarray(q0), gravity_fn=lambda q: true_scale * _grav(q), clock=clock, **arm_kw)
    cfg = zgm.ZeroGCfg(auto=auto, auto_stage_s=1.0)
    out = []
    zg = zgm.ZeroG(arm, _Model(model_scale), cfg, clock, LIMITS, keys or (lambda: None), say=out.append)
    return zg, arm, out


def _locked(arm):
    tail = [c[0] for c in arm.commands[-7:]]
    return tail == ["move_cpv"] * 7 and arm.mode == "pos"


def test_happy_path_reaches_zero_g_and_locks():
    zg, arm, out = _mk()
    res = zg.run(lambda p: True)
    assert res.status == "ok", (res.msg, out[-5:])
    assert res.stage_reached == 0.0
    assert res.checks["ff"]["verdict"] == "ok"
    judged = {d["joint"] for d in res.checks["ff"]["judged"]}
    assert 2 in judged and 4 in judged
    assert res.checks["damping"]["verdict"] == "ok"
    assert _locked(arm)
    assert min(zg.log["stage"]) == 0.0
    # 零重力档 (kp=0) 模型准 -> 不漂: 最后 1 s 位移很小
    q = np.asarray(zg.log["q"])
    assert np.max(np.abs(np.degrees(q[-50] - q[-1]))) < 0.5


def test_flipped_ff_sign_aborts_before_lowering_kp():
    zg, arm, out = _mk(ff_sign=-1.0)
    res = zg.run(lambda p: True)
    assert res.status == "abort" and "前馈方向" in res.msg
    assert res.checks["ff"]["verdict"] == "flipped"
    assert min(zg.log["stage"]) == 1.0          # 从没降过刚度
    assert _locked(arm)


def test_flipped_damping_aborts_before_lowering_kp():
    zg, arm, out = _mk(v_sign=-1.0)
    res = zg.run(lambda p: True)
    assert res.status == "abort", res.msg
    assert min(zg.log["stage"]) == 1.0
    assert _locked(arm)


def test_model_too_light_drifts_down_and_guard_locks():
    zg, arm, out = _mk(true_scale=1.4)
    zg.cfg.auto_stage_s = 6.0
    res = zg.run(lambda p: True)
    assert res.status == "abort", res.msg
    assert ("高度" in res.msg) or ("速度" in res.msg) or ("限位" in res.msg)
    assert _locked(arm)


def test_q_key_quits_and_locks():
    zg, arm, out = _mk(auto=False, keys=Keys(["\r", "q"]))
    res = zg.run(lambda p: True)
    assert res.status == "quit"
    assert res.stage_reached == pytest.approx(0.3 * zg.base_scale)
    assert _locked(arm)


def test_ctrl_c_locks():
    zg, arm, out = _mk(auto=False, keys=Keys(["\r", KeyboardInterrupt()]))
    res = zg.run(lambda p: True)
    assert res.status == "interrupted"
    assert _locked(arm)


def test_cancel_before_mit_sends_nothing():
    zg, arm, out = _mk()
    res = zg.run(lambda p: False)
    assert res.status == "quit"
    assert not [c for c in arm.commands if c[0] == "move_mit"]


def test_read_failures_abort_and_lock():
    zg, arm, out = _mk(auto=False, keys=Keys([], wait=10 ** 9))
    orig = zg.tick
    n = {"k": 0}

    def tick():
        n["k"] += 1
        if n["k"] == 50:
            arm.fail_reads = 20
        orig()
    zg.tick = tick
    res = zg.run(lambda p: True)
    assert res.status == "abort" and "读关节失败" in res.msg
    assert _locked(arm)


def test_refuses_low_start_pose():
    low = np.radians([0, 90, 0, 0, 0, 0, 0])   # 前伸平放, 法兰很低
    zg, arm, out = _mk(q0=low)
    res = zg.run(lambda p: True)
    assert res.status == "refused"
    assert not [c for c in arm.commands if c[0] == "move_mit"]


def test_ff_clipped_to_cap():
    zg, arm, out = _mk()
    zg.cap = np.array([3.0, 2.0, 5.0, 7.0, 2.0, 2.0, 2.0])
    zg.cfg.check_hold_s = 0.5
    zg.run(lambda p: True)
    ff = np.asarray(zg.log["ff"])
    assert np.max(np.abs(ff[:, 1])) <= 2.0 + 1e-9
    assert zg.clipped[1] > 0


def test_stage_change_resets_anchor_no_snap_back():
    zg, arm, out = _mk(auto=False, keys=Keys([chr(13), chr(13), "b", "q"], wait=300))
    zg.cfg.stages = (1.0, 0.5, 0.0)   # 回档到 50%: 够硬, 能验证不弹回
    pushes = {"k": 0}
    orig = zg.tick

    def tick():
        pushes["k"] += 1
        # 零重力档里人把 j1 推开 10 deg 左右
        arm.push[0] = 1.0 if zg.kp_scale == 0.0 and zg.stage_label == "零重力" and pushes["k"] % 100 < 30 else 0.0
        orig()
    zg.tick = tick
    res = zg.run(lambda p: True)
    assert res.status == "quit"
    # 回上一档 (5%) 时 anchor = 回档瞬间读数, 之后 j1 不应被拉回进入零重力前的位置
    kp = np.asarray(zg.log["stage"])
    q = np.asarray(zg.log["q"])
    i_back = int(np.flatnonzero((kp[1:] > 0) & (kp[:-1] == 0))[0]) + 1
    assert abs(math.degrees(q[-1, 0] - q[i_back, 0])) < 1.0


def test_cli_fake_rehearsal_writes_log(tmp_path):
    clock = FakeClock()

    def sess(profile):
        arm = FakeMitArm(q0=np.asarray(P03), gravity_fn=_grav, clock=clock)
        return gc._DirectSession(arm, FakeGripper(width0=0.05, clock=clock))
    rc = zgm.zero_g_main(["--here", "--auto", "--out", str(tmp_path)], session_factory=sess, clock=clock,
                         say=lambda s: None, model=_Model())
    assert rc == 0
    doc = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert doc["status"] == "ok"
    assert (tmp_path / "log.npz").exists()


def test_bad_stages_rejected():
    assert zgm.zero_g_main(["--here", "--stages", "0.1,0.5"], say=lambda s: None, model=_Model()) == 2


def test_kp_eff_estimated_and_kd_keys():
    zg, arm, out = _mk(auto=False, keys=Keys([chr(13), "+", "+", "-", "q"]))
    res = zg.run(lambda p: True)
    assert res.status == "quit"
    # 假臂 kp 就是名义值 -> 估计比例 ~1
    assert 0.7 < res.checks["ff"]["kp_eff_ratio"] < 1.4
    assert abs(zg.kd_user - 1.0 / 1.5) < 1e-9          # + 封顶 1.0, 再 - 一次
    assert np.allclose(zg.kd, zg.kd_hi * math.sqrt(0.3 * zg.base_scale) / 1.5)  # Enter 后到 x0.3 档


def test_small_sag_still_judged():
    """上机 11-11: 固件刚度 ~30x, 下垂只有 0.1 deg 也要能判方向 (旧门槛 0.3 deg -> inconclusive)。"""
    zg, arm, out = _mk(auto=True, kp_gain=30.0, viscous=REAL_VISCOUS)
    res = zg.run(lambda p: True)
    assert res.checks["ff"]["verdict"] == "ok", res.checks["ff"]
    assert res.checks["ff"]["judged"]


def test_firmware_gain_25x_runs_through_without_speed_abort():
    """上机 11-11: 固件 kp/kd ~25x; 旧瞬时 1.5 deg 阶跃把 j2 冲到 132 deg/s。现在先降刚度 + 斜坡移目标。"""
    zg, arm, out = _mk(kp_gain=25.0, kd_gain=25.0, viscous=REAL_VISCOUS)
    zg.arm.I = zg.arm.I * 1.0
    res = zg.run(lambda p: True)
    assert res.status == "ok", (res.msg, out[-6:])
    assert 15 < res.checks["ff"]["kp_eff_ratio"] < 35
    assert res.checks["damping"]["verdict"] == "ok"
    v = np.degrees(np.asarray(zg.log["v"]))
    assert np.max(np.abs(v)) < 60


def test_firmware_gain_25x_flipped_damping_aborts():
    zg, arm, out = _mk(kp_gain=25.0, kd_gain=25.0, v_sign=-1.0, viscous=REAL_VISCOUS)
    res = zg.run(lambda p: True)
    assert res.status == "abort", res.msg
    assert min(np.asarray(zg.log["stage"])) >= 0.01   # 没进入用户分档 (自检档 ~4% 是最低)
    assert _locked(arm)


def test_chatter_guard_locks():
    """上机 11-11: j1 力矩逐拍 ±55 N m 振荡 -> 必须自动锁住。"""
    zg, arm, out = _mk(auto=False, keys=Keys([], wait=10 ** 9))
    orig = arm.read_motor_torques
    n = {"k": 0}

    def noisy():
        n["k"] += 1
        tau = orig()
        if n["k"] > 600:
            tau[0] += 5.0 if n["k"] % 2 else -5.0
        return tau
    arm.read_motor_torques = noisy
    res = zg.run(lambda p: True)
    assert res.status == "abort" and "j1 电机振荡" in res.msg
    assert _locked(arm)


def test_ladder_relative_to_base_with_25x_firmware():
    zg, arm, out = _mk(kp_gain=25.0, kd_gain=25.0, viscous=REAL_VISCOUS)
    res = zg.run(lambda p: True)
    assert res.status == "ok", res.msg
    kp = np.asarray(zg.log["kp"])[:, 1]
    after = np.asarray(zg.log["stage"])
    # 自检之后不再回到名义 100% (kp=150)
    i_chk = int(np.flatnonzero(after <= zg.base_scale + 1e-9)[0])   # 降到基准档之后
    assert np.max(kp[i_chk:]) <= 150.0 * zg.base_scale + 1e-6
    assert zg.base_scale < 0.1


def test_windowed_velocity_ignores_reading_staircase_but_catches_sustained_overspeed():
    """11-19: 11-11 的速度中止全是逐拍差分假尖峰 (读数台阶 / 3-10 ms 间隔); 50 ms 窗口抗台阶, 真超速仍报。"""
    import math
    from realstack.apps.zero_g import WindowedVelocity
    w = WindowedVelocity(0.05)
    t, q, vs = 0.0, 0.0, []
    for k in range(60):                     # 真速 45 deg/s, 但读数每 4 拍才更新一次 (台阶), 拍间隔 4-10 ms 交替
        t += 0.004 if k % 2 else 0.010
        if k % 4 == 0:
            q = math.radians(45.0) * t
        vs.append(abs(w.push(t, [q] * 7)[0]))
    assert max(vs[10:]) < math.radians(90.0)           # 逐拍差分会到 ~150 deg/s; 窗口后 < 2 倍真速
    w2 = WindowedVelocity(0.05)
    t = 0.0
    for k in range(30):                     # 真超速 250 deg/s 持续 -> 必须报出来
        t += 0.01
        v = abs(w2.push(t, [math.radians(250.0) * t] * 7)[0])
    assert v > math.radians(200.0)

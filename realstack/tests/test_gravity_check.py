"""gravity-check (重力模型上机验证) 的假臂测试: 姿态文件安全性 / 行程规则 / 全流程落盘 / 对比数学 / 超时停 /
异常恢复速度 / Ctrl+C / 模型缺失降级 + 离线 --compare。

对标: ros2_control mock_components 驱动的上机脚本回归测试。
差异: realstack.dynamics 由并行分支提供, 这里用 sys.modules 注入的本地桩 (只在测试里), 不依赖 URDF。
"""
from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest

from realstack.apps import gravity_check as gc
from realstack.config.calib import load_joint_limits, load_safe_home
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.hw.fake.arm import FakeArm, FakeGripper

PROFILE = load_profile(gc.DEFAULT_PROFILE)
Q_HOME, _ = load_safe_home(PROFILE.safe_home_file)
LIMITS = load_joint_limits(PROFILE.safety.joint_limits_file)


def _grav(q):
    """桩模型的 "真值" 重力力矩 (只为测试数值, 不代表 NERO)。"""
    return np.array([0.0, 10.0 * math.sin(q[1]), 1.0 * math.sin(q[2]), 4.0 * math.sin(q[1] + q[3]),
                     0.3 * math.sin(q[4]), 1.0 * math.sin(q[5]), 0.0])


class _StubModel:
    def __init__(self, scale=1.0):
        self.scale = scale

    def torque(self, q):
        return self.scale * _grav(np.asarray(q, dtype=np.float64))


@pytest.fixture
def stub_model(monkeypatch):
    """注入 realstack.dynamics.gravity 桩 (load_default_model 返回 _StubModel)。"""
    pkg = types.ModuleType("realstack.dynamics")
    mod = types.ModuleType("realstack.dynamics.gravity")
    mod.load_default_model = lambda: _StubModel()
    pkg.gravity = mod
    monkeypatch.setitem(sys.modules, "realstack.dynamics", pkg)
    monkeypatch.setitem(sys.modules, "realstack.dynamics.gravity", mod)
    return mod


@pytest.fixture
def no_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "realstack.dynamics", None)       # import -> ImportError
    monkeypatch.setitem(sys.modules, "realstack.dynamics.gravity", None)


class _Sess:
    def __init__(self, arm, gripper):
        self.arm, self.gripper = arm, gripper
        self.released = False

    def __enter__(self):
        self.arm.connect()
        return self

    def __exit__(self, *exc):
        self.arm.release()
        self.released = True
        return False


def _hw(clock, arm_cls=FakeArm, torque_scale=1.0):
    arm = arm_cls(q0=Q_HOME + np.radians(2.0), tau=0.05, clock=clock, cpv_tracks=True,
                  torque_fn=lambda q: torque_scale * _grav(q))
    return arm, FakeGripper(width0=0.04, clock=clock)


def _argv(tmp_path, *extra):
    return ["--auto", "--settle", "0.5", "--sample", "0.4", "--out", str(tmp_path / "run"), *extra]


def _speeds(arm):
    return [c[1] for c in arm.commands if c[0] == "set_speed_percent"]


def _cpv_targets(arm):
    """连续 j1..j7 的 7 条 move_cpv 合成一个目标 (deg); 其间 HomeMover 对停住关节的单轴重发 (11-11) 不计入。"""
    cpv = [c for c in arm.commands if c[0] == "move_cpv"]
    out, i = [], 0
    while i < len(cpv):
        if [c[1] for c in cpv[i:i + 7]] == list(range(1, 8)):
            out.append(np.degrees([cpv[i + j][2] for j in range(7)]))
            i += 7
        else:
            i += 1   # 单轴重发
    return out


# ---------------------------------------------------------------- 姿态文件

def test_pose_file_is_safe_and_has_provenance():
    poses = gc.load_poses()
    assert 8 <= len(poses) <= 12
    assert gc.max_joint_deg(poses[0].q, Q_HOME) < 0.05, "pose0 必须是 SAFE_HOME"
    assert gc.validate_poses(poses, Q_HOME, LIMITS) == []
    m = math.radians(gc.LIMIT_MARGIN_DEG)
    for p in poses[1:]:
        assert np.all(p.q >= LIMITS[:, 0] + m) and np.all(p.q <= LIMITS[:, 1] - m), p.name
        assert {"dataset", "episode", "frame"} <= set(p.source), p.name
    assert len({p.name for p in poses}) == len(poses)


def test_validate_rejects_bad_poses():
    poses = gc.load_poses()
    off = [gc.PoseSpec("x", Q_HOME + 0.1, {})] + poses[1:]
    assert any("SAFE_HOME" in s for s in gc.validate_poses(off, Q_HOME, LIMITS))
    q = poses[1].q.copy()
    q[3] = LIMITS[3, 1] - math.radians(1.0)                           # j4 距上限 1 deg < 3 deg 余量
    assert any("j4" in s for s in gc.validate_poses([poses[0], gc.PoseSpec("near", q, {})], Q_HOME, LIMITS))
    low = np.radians([0, 90, 0, 0, 0, 0, 0])                           # 臂水平伸出 -> 法兰 z 低
    assert gc.height_problems(low, gc.POSE_FLOOR_M)


def test_fk_matches_pyagxarm_mdh_if_available():
    """本地 MDH 表 / 公式 = pyAgxArm 的 nero 预设 (装了才比; 在 Windows new_machine 环境里有)。"""
    try:
        from pyAgxArm.api.constants import ROBOT_MDH_PRESET
        from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh
    except Exception:
        pytest.skip("pyAgxArm 不可用")
    assert np.allclose(np.asarray(ROBOT_MDH_PRESET["nero"]), np.asarray(gc.NERO_MDH))
    for q in (Q_HOME, gc.load_poses()[3].q):
        assert np.allclose(fk_from_mdh(ROBOT_MDH_PRESET["nero"], list(q))[:3], gc.nero_fk_points(q)[-1], atol=1e-9)


# ---------------------------------------------------------------- 行程规则

def test_plan_goes_via_home_unless_close():
    h = gc.PoseSpec("home", Q_HOME, {})
    a = gc.PoseSpec("a", Q_HOME + np.radians([0, 60, 0, -40, 0, 0, 0]), {})
    b = gc.PoseSpec("b", a.q + np.radians([0, 10, 5, -20, 0, 0, 0]), {})      # 距 a 20 deg -> 直达
    c = gc.PoseSpec("c", a.q + np.radians([0, 40, 0, 0, 0, 0, 0]), {})        # 距 b 30 deg -> 途经 home
    legs = gc.plan_legs([h, a, b, c], direct_max_deg=25.0)
    assert [lg.pose_index for lg in legs] == [0, 1, 2, None, 3]
    assert gc.max_joint_deg(legs[3].target, Q_HOME) == 0.0


# ---------------------------------------------------------------- 全流程

def test_full_auto_sequence_reaches_all_poses_and_writes_outputs(tmp_path, stub_model, capsys):
    clock = FakeClock()
    arm, grip = _hw(clock, torque_scale=1.05)
    sess = _Sess(arm, grip)
    rc = gc.gravity_check_main(_argv(tmp_path), session_factory=lambda p: sess, clock=clock)
    out = capsys.readouterr().out
    assert rc == 0 and sess.released
    poses = gc.load_poses()
    run = tmp_path / "run"
    for f in ("samples.npz", "table.csv", "summary.txt"):
        assert (run / f).exists(), f
    z = np.load(run / "samples.npz")
    assert list(z["names"]) == [p.name for p in poses]
    assert np.all(z["n_samples"] >= 15)                                    # 0.4 s @ 50 Hz
    assert np.max(np.abs(np.degrees(z["q_med"] - np.asarray([p.q for p in poses])))) < 1.5
    assert np.allclose(z["gripper_m"], 0.04)
    assert z["raw0_tau"].shape[1] == 7
    targets = _cpv_targets(arm)
    legs = gc.plan_legs(poses)
    assert len(targets) == len(legs) + 1                                   # + 结尾回 home
    assert gc.max_joint_deg(np.radians(targets[-1]), Q_HOME) < 1e-6
    assert not [c for c in arm.commands if c[0] in ("move_j", "move_js", "move_mit")]
    assert not [c for c in grip.commands if c[0] == "write"], "夹爪全程不发指令"
    assert _speeds(arm) == [15, PROFILE.hardware.speed_percent]
    assert "模型可用" in out and "模型可用" in (run / "summary.txt").read_text(encoding="utf-8")
    csv_lines = (run / "table.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_lines) == 1 + 7 * len(poses)


def test_step_mode_prompts_and_q_stops(tmp_path, stub_model):
    clock = FakeClock()
    arm, grip = _hw(clock)
    answers = iter(["", "", "q"])                                          # home, p01, 第 3 次 (途经 home) 结束
    prompts = []

    def ask(s):
        prompts.append(s)
        return next(answers)
    argv = [a for a in _argv(tmp_path) if a != "--auto"]
    rc = gc.gravity_check_main(argv, session_factory=lambda p: _Sess(arm, grip), clock=clock, ask=ask)
    assert rc == 1 and len(prompts) == 3
    z = np.load(tmp_path / "run" / "samples.npz")
    assert list(z["names"]) == [p.name for p in gc.load_poses()[:2]]
    assert len(_cpv_targets(arm)) == 2                                     # 第 3 段没发
    assert _speeds(arm)[-1] == PROFILE.hardware.speed_percent


class _StuckArm(FakeArm):
    """j2 目标 > 0 deg 时不动 (模拟卡住 / 碰撞): p02 (j2=20.4) 到不了。"""

    def move_cpv(self, joint, pos):
        if joint == 2 and pos > 0:
            self.commands.append(("move_cpv", joint, pos))
            return
        super().move_cpv(joint, pos)


def test_timeout_stops_sequence_and_freezes(tmp_path, stub_model):
    clock = FakeClock()
    arm, grip = _hw(clock, arm_cls=_StuckArm)
    rc = gc.gravity_check_main(_argv(tmp_path, "--move-timeout", "3"), session_factory=lambda p: _Sess(arm, grip),
                               clock=clock)
    assert rc == 1
    poses = gc.load_poses()
    z = np.load(tmp_path / "run" / "samples.npz")
    assert list(z["names"]) == [poses[0].name, poses[1].name]               # 停在 p02 之前
    targets = _cpv_targets(arm)
    # home, p01, 途经 home, p02 (卡住), 冻结 (= 当前读数); 之后不再有任何运动, 也不回 home
    assert len(targets) == 5
    assert gc.max_joint_deg(np.radians(targets[3]), poses[2].q) < 1e-6
    q_now = arm.read().q
    assert gc.max_joint_deg(np.radians(targets[4]), q_now) < 0.5
    assert abs(math.degrees(q_now[1] - Q_HOME[1])) < 0.5                   # j2 卡在 home 值没动
    assert _speeds(arm)[-1] == PROFILE.hardware.speed_percent
    assert '"status": "timeout"' in str(z["meta_json"])


def test_speed_restored_on_unexpected_exception():
    clock = FakeClock()
    arm, grip = _hw(clock)
    n = {"asks": 0}

    def ask(_):
        n["asks"] += 1
        if n["asks"] == 3:                                                 # 第 3 段移动前出意外异常
            raise RuntimeError("boom")
        return ""
    cfg = gc.CheckCfg(auto=False, settle_s=0.1, sample_s=0.1)
    with pytest.raises(RuntimeError):
        gc.run_check(arm, grip, gc.load_poses(), cfg, clock, restore_speed=77, ask=ask, say=lambda s: None)
    assert _speeds(arm) == [15, 77]


def test_ctrl_c_freezes_and_releases(tmp_path, stub_model):
    clock = FakeClock()
    arm, grip = _hw(clock)
    sess = _Sess(arm, grip)
    calls = {"n": 0}
    orig = arm.read

    def read():
        calls["n"] += 1
        if calls["n"] == 200:                                              # 某段移动途中
            raise KeyboardInterrupt
        return orig()
    arm.read = read
    rc = gc.gravity_check_main(_argv(tmp_path), session_factory=lambda p: sess, clock=clock)
    assert rc == 1 and sess.released
    z = np.load(tmp_path / "run" / "samples.npz")
    assert '"status": "interrupted"' in str(z["meta_json"])
    assert _speeds(arm)[-1] == PROFILE.hardware.speed_percent


# ---------------------------------------------------------------- 对比数学

def test_joint_stats_scale_offset_and_verdict():
    rng = np.random.default_rng(0)
    p = rng.uniform(-10, 10, 12)
    s = gc.joint_stats(1.2 * p + 0.3, p)
    assert s.k == pytest.approx(1.2) and s.b == pytest.approx(0.3)
    assert s.k0 == pytest.approx(np.dot(1.2 * p + 0.3, p) / np.dot(p, p))
    assert s.rms_err == pytest.approx(float(np.sqrt(np.mean((0.2 * p + 0.3) ** 2))))
    assert s.threshold == pytest.approx(max(0.5, 0.15 * float(np.sqrt(np.mean(p ** 2)))))
    assert not s.ok
    good = gc.joint_stats(p + rng.normal(0, 0.05, 12), p)
    assert good.ok and good.mean_ratio == pytest.approx(1.0, abs=0.05)
    tiny = gc.joint_stats(np.full(12, 0.3), np.zeros(12))                  # 模型 ~0: 用 0.5 Nm 地板
    assert tiny.ok and math.isnan(tiny.mean_ratio) and math.isnan(tiny.k)
    stats = [good] * 7
    assert "模型可用" in gc.verdict(stats, 10)
    assert "需要参数辨识" in gc.verdict([good] * 3 + [s] + [good] * 3, 10) and "j4" in gc.verdict([good] * 3 + [s] + [good] * 3, 10)
    assert "样本不足" in gc.verdict(stats, 2)


# ---------------------------------------------------------------- 模型缺失降级 + 离线对比

def test_missing_model_still_records_then_compare_offline(tmp_path, no_model, monkeypatch, capsys):
    clock = FakeClock()
    arm, grip = _hw(clock, torque_scale=1.6)
    rc = gc.gravity_check_main(_argv(tmp_path), session_factory=lambda p: _Sess(arm, grip), clock=clock)
    out = capsys.readouterr().out
    assert rc == 0                                                         # 采集本身成功
    run = tmp_path / "run"
    assert (run / "samples.npz").exists() and "--compare" in out and "模型不可用" in out
    rc2 = gc.gravity_check_main(["--compare", str(run)])
    assert rc2 == 1                                                        # 仍无模型
    # 模型就位 (桩): 离线重算, 实测 = 1.6x -> 需要参数辨识, k0 ~ 1.6
    pkg = types.ModuleType("realstack.dynamics")
    mod = types.ModuleType("realstack.dynamics.gravity")
    mod.load_default_model = lambda: _StubModel()
    monkeypatch.setitem(sys.modules, "realstack.dynamics", pkg)
    monkeypatch.setitem(sys.modules, "realstack.dynamics.gravity", mod)
    capsys.readouterr()
    assert gc.gravity_check_main(["--compare", str(run)]) == 0
    summ = (run / "summary.txt").read_text(encoding="utf-8")
    assert "需要参数辨识" in summ and "j2" in summ
    j2 = [ln for ln in summ.splitlines() if ln.strip().startswith("j2 ")][-1]
    assert "1.600" in j2


def test_load_model_reports_missing_urdf(monkeypatch):
    mod = types.ModuleType("realstack.dynamics.gravity")

    def missing():
        raise FileNotFoundError("nero.urdf")
    mod.load_default_model = missing
    monkeypatch.setitem(sys.modules, "realstack.dynamics", types.ModuleType("realstack.dynamics"))
    monkeypatch.setitem(sys.modules, "realstack.dynamics.gravity", mod)
    m, note = gc.load_model()
    assert m is None and "URDF" in note


def test_fake_dry_run_cli(tmp_path, no_model, monkeypatch):
    """--fake 演练路径 (operator 当天先跑的那条) 用真实时钟也能跑完; 这里缩短静置/采样。"""
    monkeypatch.setattr(gc, "FAKE_TAU_S", 0.002)
    rc = gc.gravity_check_main(["--fake", "--auto", "--settle", "0.01", "--sample", "0.05", "--hz", "100",
                                "--out", str(tmp_path / "f")])
    assert rc == 0 and (tmp_path / "f" / "table.csv").exists()


def test_cli_dispatch_lists_gravity_check(capsys):
    from realstack.apps.cli import USAGE, main
    assert "gravity-check" in USAGE
    with pytest.raises(SystemExit) as e:
        main(["gravity-check", "--help"])
    assert e.value.code == 0
    assert "--compare" in capsys.readouterr().out


def test_real_session_builds_without_connecting():
    """真机路径只构造 (不 connect, 不 import pyAgxArm): 从臂驱动 + 夹爪, 不开相机, 占 CAN 表键。"""
    from realstack.hw.nero.sdk_arm import NeroSdkArm, NeroSdkGripper
    sess = gc._real_session(PROFILE, FakeClock())
    assert isinstance(sess.arm, NeroSdkArm) and sess.arm.robot is None
    assert isinstance(sess.gripper, NeroSdkGripper)
    assert sess.cameras == {}
    assert sess.can_key == (PROFILE.hardware.can_interface, PROFILE.hardware.can_channel)


def _real_dyn():
    return pytest.importorskip("realstack.dynamics.gravity")


@pytest.mark.parametrize("fit_offsets", [False, True])
def test_payload_fit_recovers_known_payload(fit_offsets):
    g = _real_dyn()
    true = g.Payload(0.9, (0.05, 0.012, -0.03))
    truth = g.load_default_model(payload=true)
    Q = np.asarray([p.q for p in gc.load_poses()])
    offs = np.array([0.0, 0.4, -0.2, 0.3, 0.05, -0.1, 0.02]) if fit_offsets else np.zeros(7)
    tau = np.asarray([truth.torque(q) for q in Q]) + offs
    fit = gc.fit_payload(Q, tau, fit_offsets=fit_offsets)
    assert fit.mass_kg == pytest.approx(0.9, abs=1e-6)
    assert np.allclose(fit.com_xyz_m, true.com_xyz_m, atol=1e-5)
    assert np.allclose(fit.offsets_nm, offs, atol=1e-5)
    assert np.allclose(fit.tau_fit, tau, atol=1e-6)
    assert fit.rank == (10 if fit_offsets else 4)


def test_payload_fit_without_offsets_is_biased_by_offsets():
    g = _real_dyn()
    truth = g.load_default_model(payload=g.Payload(0.9, (0.05, 0.0, -0.03)))
    Q = np.asarray([p.q for p in gc.load_poses()])
    tau = np.asarray([truth.torque(q) for q in Q]) + np.array([0, 1.0, 0, -1.0, 0, 0, 0])
    assert gc.fit_payload(Q, tau, fit_offsets=True).mass_kg == pytest.approx(0.9, abs=1e-6)
    assert abs(gc.fit_payload(Q, tau, fit_offsets=False).mass_kg - 0.9) > 0.01


def test_analyze_writes_fitted_payload_and_both_verdicts(tmp_path, capsys):
    g = _real_dyn()
    true = g.Payload(1.05, (0.06, 0.0, -0.025))                      # 默认 0.548 kg + ~0.5 kg 未建模
    truth = g.load_default_model(payload=true)
    poses = gc.load_poses()
    Q = np.asarray([p.q for p in poses])
    tau = np.asarray([truth.torque(q) for q in Q])
    gc.analyze(tmp_path, [p.name for p in poses], Q, tau, np.zeros((len(Q), 7), int), np.zeros((len(Q), 7)),
               g.load_default_model(), "", say=lambda s: None)
    summ = (tmp_path / "summary.txt").read_text(encoding="utf-8")
    assert "结论 (默认 payload)" in summ and "结论 (拟合 payload" in summ
    assert "拟合 payload: 1.050 kg" in summ
    pl = gc.load_fitted_payload(tmp_path / "fitted_payload.yaml")
    assert pl.mass_kg == pytest.approx(1.05, abs=1e-4)
    assert np.allclose(pl.com_xyz_m, true.com_xyz_m, atol=1e-4)
    again = g.load_default_model(payload=pl)                          # 读回能直接喂模型
    assert np.allclose(again.torque(Q[3]), truth.torque(Q[3]), atol=1e-3)


def test_compare_with_fitted_payload_file(tmp_path):
    """真机跑一次 (实测 = 默认夹爪 + 0.5 kg 相机) -> 拟合存 yaml -> --compare --payload 用拟合值对比 -> 达标。"""
    g = _real_dyn()
    truth = g.load_default_model(payload=g.Payload(1.05, (0.06, 0.0, -0.025)))
    clock = FakeClock()
    arm = FakeArm(q0=Q_HOME + np.radians(2.0), tau=0.05, clock=clock, cpv_tracks=True, torque_fn=truth.torque)
    run = tmp_path / "run"
    rc = gc.gravity_check_main(_argv(tmp_path), session_factory=lambda p: _Sess(arm, FakeGripper(clock=clock)),
                               clock=clock, say=lambda s: None)
    assert rc == 0 and (run / "fitted_payload.yaml").exists()
    assert "结论 (拟合 payload, 样本内拟合, 偏乐观): 模型可用" in (run / "summary.txt").read_text(encoding="utf-8")
    assert gc.gravity_check_main(["--compare", str(run), "--payload", str(run / "fitted_payload.yaml")],
                                 say=lambda s: None) == 0
    summ = (run / "summary.txt").read_text(encoding="utf-8")
    assert "结论 (默认 payload): 模型可用" in summ and "--payload" in summ


def test_payload_fit_skipped_with_too_few_poses(tmp_path):
    g = _real_dyn()
    Q = np.asarray([p.q for p in gc.load_poses()[:2]])
    tau = np.asarray([g.load_default_model().torque(q) for q in Q])
    gc.analyze(tmp_path, ["a", "b"], Q, tau, np.zeros((2, 7), int), np.zeros((2, 7)), g.load_default_model(), "",
               say=lambda s: None)
    assert "跳过" in (tmp_path / "summary.txt").read_text(encoding="utf-8")
    assert not (tmp_path / "fitted_payload.yaml").exists()


def test_unexpected_exception_keeps_measured_poses(tmp_path, stub_model):
    clock = FakeClock()
    arm, grip = _hw(clock)
    sess = _Sess(arm, grip)
    n = {"asks": 0}

    def ask(_):
        n["asks"] += 1
        if n["asks"] == 3:
            raise RuntimeError("boom")
        return ""
    argv = [a for a in _argv(tmp_path) if a != "--auto"]
    rc = gc.gravity_check_main(argv, session_factory=lambda p: sess, clock=clock, ask=ask)
    assert rc == 1 and sess.released
    z = np.load(tmp_path / "run" / "samples.npz")
    assert len(z["names"]) == 2 and '"status": "error"' in str(z["meta_json"])
    assert _speeds(arm)[-1] == PROFILE.hardware.speed_percent

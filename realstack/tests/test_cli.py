"""apps CLI 测试: --help GBK 安全 / run.main 可注入 / replay / probe / home / recover。

对标: LeRobot CLI 的 smoke 测试; 差异: 全部假硬件, 无真机。
"""
from functools import partial
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.apps import ops
from realstack.apps.run import Factories, main as run_main
from realstack.config.calib import load_safe_home
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock, MonotonicClock
from realstack.hw.base import arm_registry, gripper_registry
from realstack.hw.fake.arm import FakeArm
from realstack.hw.fake.camera import FakeCamera
from realstack.hw.nero.sdk_arm import NeroSdkArm
from realstack.hw.session import HardwareSession
from realstack.policy.fake_client import FakePolicyClient as _FakePolicyClient
from realstack.tests.conftest import traj_dir
from realstack.tests.test_hw_nero import CFG, FakeSdk

# D27 严格 (11-16): 这里的假 server 扮演已部署的 agilex_b8 服务, 必须在 metadata 里声明 wire_units
FakePolicyClient = partial(_FakePolicyClient, wire_units="deg_mm")

PY = sys.executable


@pytest.mark.parametrize("cmd", ["run", "probe", "home", "recover", "replay"])
def test_help_survives_gbk(cmd):
    env = {**os.environ, "PYTHONIOENCODING": "gbk"}
    r = subprocess.run([PY, "-m", "realstack", cmd, "--help"], capture_output=True, env=env)
    assert r.returncode == 0, r.stderr.decode("gbk", "replace")
    r.stdout.decode("gbk")  # 全部可用 GBK 解码


def _blank_cams(profile, clock):
    blank = np.zeros((480, 640, 3), np.uint8)
    return {c.name: FakeCamera(name=c.name, frames=[blank], clock=clock) for c in profile.hardware.cameras}


def test_run_main_dry_run_with_injected_factories(tmp_path, capsys):
    clock = MonotonicClock()  # = run.main 的时钟; FakeClock 会让相机帧立刻 stale -> HOLD (R16 后不再是 ok)

    def session(profile, dry_run):
        assert dry_run is True
        return HardwareSession(arm_registry.create("null"), gripper_registry.create("null"),
                               _blank_cams(profile, clock))

    chunk = np.zeros((10, 8), np.float32)
    f = Factories(session=session, client=lambda p: FakePolicyClient([chunk]))
    status = run_main(["--profile", "ref", "--dry-run", "--max-steps", "3", "--tag", "t",
                       "--set", f"logging.root={tmp_path.as_posix()}", "logging.video=false"], f)
    assert status == "ok"
    dirs = [d for d in tmp_path.iterdir() if d.is_dir()]
    assert len(dirs) == 1 and dirs[0].name.endswith("_t")
    assert (dirs[0] / "meta.json").exists() and (dirs[0] / "telemetry.npz").exists()
    out = capsys.readouterr().out
    assert "9229" in out and "agilex_b8" in out and "horizon=10" in out and str(dirs[0]) in out


@pytest.mark.skipif(not list(traj_dir().glob("traj_20260813_*.npz")), reason="no traj (set REALSTACK_TRAJ_DIR)")
def test_replay_cli_reports_small_error(capsys):
    from realstack.apps.replay import replay_main
    from realstack.tests.test_parity_e2e import REF_TRAJS_PASSING_LEGACY
    if not REF_TRAJS_PASSING_LEGACY:
        pytest.skip("no qualifying traj")
    rc = replay_main(["--traj", str(REF_TRAJS_PASSING_LEGACY[0])])
    out = capsys.readouterr().out
    assert rc == 0, out
    err = float(out.split("max_abs_err_deg=")[1].split()[0])
    assert err < 1e-3


def _sdk_at_home(profile):
    q_home, _ = load_safe_home(profile.safe_home_file)
    sdk = FakeSdk()
    sdk.ja = NS(msg=list(q_home))
    return sdk


def test_probe_never_enables_and_saves_frames(tmp_path, capsys):
    profile = load_profile("ref", [f"logging.root={tmp_path.as_posix()}"])
    sdk = _sdk_at_home(profile)
    arm = NeroSdkArm(CFG, sdk_factory=lambda c: sdk, clock=FakeClock())
    clock = FakeClock()
    # probe_main 的 profile 无法注入 logging.root, 故直接验证 probe_report
    arm.connect_readonly()
    cams = _blank_cams(profile, clock)
    for c in cams.values():
        c.open()
    rc = ops.probe_report(profile, arm, cams, tmp_path / "_probe")
    assert rc == 0
    assert sdk.calls == ["connect"]
    assert (tmp_path / "_probe" / "high.png").exists() and (tmp_path / "_probe" / "wrist.png").exists()
    out = capsys.readouterr().out
    assert "j7" in out and "未 enable" in out


def test_do_home_reports_per_joint_and_failure():
    profile = load_profile("ref")
    q_home, g_home = load_safe_home(profile.safe_home_file)
    arm = FakeArm(q0=q_home + 0.5, tau=0.0, clock=FakeClock())   # 目标不被 move_cpv 采纳 -> 不到位
    arm._step = lambda: None
    res = ops.do_home(profile, arm, None, FakeClock())
    assert not res.reached and len(res.per_joint_err) == 7


def test_recover_main_success_decided_by_joint_errors(capsys):
    profile = load_profile("ref")
    sdk = _sdk_at_home(profile)
    arm = NeroSdkArm(CFG, sdk_factory=lambda c: sdk, clock=FakeClock())
    grip = NS(write=lambda w, f: None)
    rc = ops.recover_main(["--profile", "ref"], arm_factory=lambda p: (arm, grip))
    assert rc == 0
    assert "j7" in capsys.readouterr().out
    assert "connect" in sdk.calls and sdk.calls.index("reset") < sdk.calls.index("enable")


def _run_factories(tmp_path, client):
    clock = MonotonicClock()  # 与 run.main 同一时钟, 否则相机帧时间戳不前进 -> stale -> HOLD
    sess = lambda profile, dry: HardwareSession(arm_registry.create("null"), gripper_registry.create("null"),
                                                _blank_cams(profile, clock))
    return Factories(session=sess, client=client), ["--profile", "ref", "--dry-run", "--max-steps", "3",
                                                    "--set", f"logging.root={tmp_path.as_posix()}", "logging.video=false"]


def test_cli_run_exit_code_follows_status(tmp_path):
    from realstack.apps.cli import main as cli_main
    import realstack.apps.run as run_mod
    f, args = _run_factories(tmp_path, lambda p: FakePolicyClient([np.zeros((10, 8), np.float32)]))
    orig = run_mod.main
    try:
        for status, rc in (("ok", 0), ("error", 1), ("interrupted", 1)):
            run_mod.main = lambda argv, factories=None, s=status: s
            assert cli_main(["run", *args]) == rc
    finally:
        run_mod.main = orig


def test_run_main_keyboard_interrupt_is_interrupted_not_error(tmp_path):
    def boom(req):
        raise KeyboardInterrupt
    f, args = _run_factories(tmp_path, lambda p: FakePolicyClient(boom))
    # 启动期探针 (assemble_loop) 触发 Ctrl+C: 返回 interrupted, 不抛
    assert run_main(args, f) == "interrupted"
    import json
    d = next(d for d in tmp_path.iterdir() if d.is_dir())
    assert json.loads((d / "meta.json").read_text(encoding="utf-8"))["end_status"] == "interrupted"
    # 循环内 Ctrl+C: loop.run 记 interrupted
    calls = {"n": 0}

    def late(req):
        calls["n"] += 1
        if calls["n"] > 1:
            raise KeyboardInterrupt
        return np.zeros((10, 8), np.float32)
    f2, _ = _run_factories(tmp_path, lambda p: FakePolicyClient(late))
    assert run_main(args + ["--tag", "late"], f2) == "interrupted"


def test_recover_gripper_write_goes_to_effector_set_by_prepare_motion(capsys):
    from realstack.hw.nero.sdk_arm import NeroSdkGripper
    profile = load_profile("ref")
    sdk = _sdk_at_home(profile)
    arm = NeroSdkArm(CFG, sdk_factory=lambda c: sdk, clock=FakeClock())
    grip = NeroSdkGripper(arm, force_n=5.0)          # 在 effector 存在之前构造 (与 recover_main 一致)
    new_eff = type(sdk.eff)()
    sdk.init_effector = lambda e: new_eff            # prepare_motion 会拿到全新句柄 (release 后 arm.effector 已清空)
    rc = ops.recover_main(["--profile", "ref"], arm_factory=lambda p: (arm, grip))
    assert rc == 0
    calls = [c[0] for c in new_eff.calls]  # 假 SDK 夹爪读数不变 -> HomeMover 会重发 (11-11), 但全都要进新句柄
    assert calls and set(calls) == {"move_gripper_m"}


def test_probe_set_overrides_reach_sdk_factory(tmp_path, monkeypatch):
    """probe --set hardware.can_interface=socketcan --set hardware.can_channel=can0 -> SDK 工厂收到这些值 (Linux 验收用)。"""
    import realstack.hw.nero.sdk_arm as sdk_mod
    seen = {}

    def fake_factory(cfg):
        seen["interface"], seen["channel"] = cfg.can_interface, cfg.can_channel
        return _sdk_at_home(load_profile("ref"))

    monkeypatch.setattr(sdk_mod, "_default_sdk_factory", fake_factory)
    rc = ops.probe_main(["--profile", "ref", "--set", "hardware.can_interface=socketcan",
                         "--set", "hardware.can_channel=can0", "--set", f"logging.root={tmp_path.as_posix()}"],
                        camera_factory=lambda p: {})
    assert seen == {"interface": "socketcan", "channel": "can0"}
    assert rc == 0


def test_cli_run_fault_run_exits_nonzero_r16(tmp_path):
    """短 chunk (契约违约) -> FAULT -> run 到 max_steps -> status=fault, meta 记安全态, CLI 退出码 1。"""
    import json
    from realstack.apps.cli import main as cli_main
    import realstack.apps.run as run_mod
    good, short = np.zeros((10, 8), np.float32), np.zeros((5, 8), np.float32)
    # 探针吃第 0 块; tick0 用第 1 块 (10 行), tick10 拿到短块 -> FAULT
    f, args = _run_factories(tmp_path, lambda p: FakePolicyClient([good, good, short]))
    args = [a if a != "3" else "15" for a in args]
    assert run_main(args + ["--tag", "f1"], f) == "fault"
    d = next(d for d in tmp_path.iterdir() if d.name.endswith("_f1"))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["end_status"] == "fault"
    assert meta["final_safety_mode"] == "FAULT" and meta["worst_safety_mode"] == "FAULT"
    orig = run_mod.main
    try:
        f2, _ = _run_factories(tmp_path, lambda p: FakePolicyClient([good, good, short]))
        run_mod.main = lambda argv, factories=None: orig(argv, f2)
        assert cli_main(["run", *args, "--tag", "f2"]) == 1
        for status in ("hold", "fault"):
            run_mod.main = lambda argv, factories=None, s=status: s
            assert cli_main(["run", *args]) == 1
    finally:
        run_mod.main = orig


class _OrderSession(HardwareSession):
    def __init__(self, calls, *a, **k):
        super().__init__(*a, **k)
        self._calls = calls

    def __enter__(self):
        self._calls.append("session_enter")
        return super().__enter__()


def test_run_main_creates_client_before_session_enter_r18(tmp_path):
    calls = []
    clock = MonotonicClock()
    chunk = np.zeros((10, 8), np.float32)

    def session(profile, dry):
        calls.append("session_factory")
        return _OrderSession(calls, arm_registry.create("null"), gripper_registry.create("null"),
                             _blank_cams(profile, clock))

    def client(profile):
        calls.append("client")
        return FakePolicyClient([chunk])

    args = ["--profile", "ref", "--dry-run", "--max-steps", "2", "--set", f"logging.root={tmp_path.as_posix()}", "logging.video=false"]
    assert run_main(args, Factories(session=session, client=client)) == "ok"
    assert calls.index("client") < calls.index("session_enter")


def test_run_main_unreachable_server_never_enters_session_r18(tmp_path):
    import json
    calls = []
    clock = MonotonicClock()

    def session(profile, dry):
        return _OrderSession(calls, arm_registry.create("null"), gripper_registry.create("null"),
                             _blank_cams(profile, clock))

    def client(profile):
        raise ConnectionRefusedError("server down")

    args = ["--profile", "ref", "--dry-run", "--max-steps", "2", "--set", f"logging.root={tmp_path.as_posix()}", "logging.video=false"]
    with pytest.raises(ConnectionRefusedError):
        run_main(args, Factories(session=session, client=client))
    assert "session_enter" not in calls  # 臂从未 connect/使能
    d = next(d for d in tmp_path.iterdir() if d.is_dir())
    assert json.loads((d / "meta.json").read_text(encoding="utf-8"))["end_status"] == "error"


def test_run_main_banner_says_ctrl_c_and_closes_viz(tmp_path, capsys, monkeypatch):
    import realstack.eval.viz as viz_mod
    closed = []

    class FakeViz:
        def render(self, snap, rec):
            pass

        def close(self):
            closed.append(1)

    monkeypatch.setattr(viz_mod, "LiveViz", FakeViz)
    f, args = _run_factories(tmp_path, lambda p: FakePolicyClient([np.zeros((10, 8), np.float32)]))
    assert run_main(args + ["--live-viz"], f) == "ok"
    assert "Ctrl+C" in capsys.readouterr().out
    assert closed == [1]


def test_run_main_real_path_connects_server_before_arm_r18(tmp_path, monkeypatch):
    """factories=None (真机路径): websocket 客户端 (transport_registry) 必须在 HardwareSession.__enter__ 之前建。"""
    import realstack.hw.session as sess_mod
    from realstack.policy.transport import transport_registry
    calls = []
    clock = MonotonicClock()

    def from_profile(profile, dry_run, clk):
        calls.append("session_factory")
        return _OrderSession(calls, arm_registry.create("null"), gripper_registry.create("null"),
                             _blank_cams(profile, clock))

    def create(name, /, **kw):
        calls.append(("client", name, kw["port"]))
        return FakePolicyClient([np.zeros((10, 8), np.float32)])

    monkeypatch.setattr(sess_mod.HardwareSession, "from_profile", staticmethod(from_profile))
    monkeypatch.setattr(transport_registry, "create", create)
    args = ["--profile", "ref", "--dry-run", "--max-steps", "2", "--set", f"logging.root={tmp_path.as_posix()}", "logging.video=false"]
    assert run_main(args) == "ok"
    assert calls[0] == "session_factory"
    assert calls.index(("client", "openpi_ws", 9229)) < calls.index("session_enter")


def test_gripper_cmd_only_moves_gripper():
    """2026-11-11: realstack gripper open|close|<mm> 只动夹爪, 不发关节指令。"""
    from realstack.apps.ops import gripper_main
    from realstack.core.clock import FakeClock
    from realstack.hw.fake.arm import FakeArm, FakeGripper

    class S:
        def __init__(self):
            self.arm, self.gripper = FakeArm(clock=FakeClock()), FakeGripper(width0=0.055, tau=0.0, clock=FakeClock())
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
    holder = {}
    def fac(profile):
        holder["s"] = S()
        return holder["s"]
    assert gripper_main(["open", "--wait", "0"], session_factory=fac) == 0
    assert not [c for c in holder["s"].arm.commands if c[0].startswith("move")]
    assert gripper_main(["150"], session_factory=fac) == 2
    assert gripper_main(["abc"], session_factory=fac) == 2


def test_parse_gripper_arg():
    from realstack.apps.ops import parse_gripper_arg as P
    assert P("0") == 0.0 and P("1") == 76.0 and P("0.5") == 38.0
    assert P("open") == 76.0 and P("CLOSE") == 0.0
    assert P("40mm") == 40.0 and P("1mm") == 1.0 and P("55") == 55.0
    assert P("x") is None and P("-0.5") < 0

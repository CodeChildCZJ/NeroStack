"""2026-11-11: streaming_js 重力下垂补偿 (control/sag.py) —— 只作用在最终下发, 不进插值/限速/anchor。"""
from pathlib import Path

import numpy as np
import pytest

from realstack.config.loader import load_profile
from realstack.control.sag import SagCompensator, load_sag_comp
from realstack.control.streaming import StreamingJSBackend
from realstack.core.clock import FakeClock
from realstack.core.errors import ConfigError
from realstack.core.types import JointTarget
from realstack.hw.fake.arm import FakeArm

CALIB = Path(__file__).resolve().parents[1] / "calib" / "streaming_sag.yaml"
SLOPE = [0, 0.1, 0, 0.5, 0, 0, 0]
OFF = [0, -0.2, 0, 0.3, 0, 0, 0]


class Faults:
    def ok(self): pass
    def fail(self, detail=""): return 1


def tau_const(v):
    return lambda q: np.full(7, float(v))


def test_comp_math_ramp_and_clip():
    clk = FakeClock()
    s = SagCompensator(SLOPE, OFF, tau_const(-6.0), clk, max_abs_deg=2.0, ramp_s=0.5)
    assert np.allclose(s.comp_deg(np.zeros(7)), 0.0)          # 第一次调用 = 爬升起点, 增益 0
    clk.sleep_until(0.25)
    assert np.allclose(s.comp_deg(np.zeros(7))[[1, 3]], 0.5 * np.array([0.1 * -6 - 0.2, -2.0]))  # j4 被钳到 -2
    clk.sleep_until(1.0)
    q = s(np.zeros(7))
    assert np.allclose(np.degrees(q)[[1, 3]], [-0.8, -2.0]) and np.allclose(np.degrees(q)[[0, 2, 4, 5, 6]], 0)
    s.reset()
    assert np.allclose(s.comp_deg(np.zeros(7)), 0.0)


def test_bad_params_rejected():
    with pytest.raises(ConfigError):
        SagCompensator([np.nan] * 7, [0] * 7, tau_const(0), FakeClock())
    with pytest.raises(ConfigError):
        SagCompensator([0] * 7, [0] * 7, tau_const(0), FakeClock(), max_abs_deg=10)


def test_backend_sends_compensated_but_anchor_and_return_stay_in_target_space():
    clk = FakeClock()
    arm = FakeArm(clock=clk)
    comp = SagCompensator(SLOPE, OFF, tau_const(-6.0), clk, ramp_s=0.0)
    b = StreamingJSBackend(arm=arm, gripper=None, gripper_force_n=5.0, write_faults=Faults(), clock=clk,
                           rate_hz=100.0, stale_s=0.2, dt_control=1 / 30, max_speed_rad_s=100.0, send_transform=comp)
    b.seed(np.zeros(7))
    b.set_target(JointTarget(q=np.full(7, 0.1), gripper=None))
    clk.sleep_until(0.05)
    q_ret = b.step(0.05)
    sent = [c[1] for c in arm.commands if c[0] == "move_js"][-1]
    assert np.allclose(np.degrees(sent - q_ret)[[1, 3]], [-0.8, -2.0])     # 只有下发带补偿
    assert np.allclose(b._anchor, q_ret)                                    # anchor = 目标空间


def test_backend_without_transform_unchanged():
    clk = FakeClock()
    arm = FakeArm(clock=clk)
    b = StreamingJSBackend(arm=arm, gripper=None, gripper_force_n=5.0, write_faults=Faults(), clock=clk,
                           rate_hz=100.0, stale_s=0.2, dt_control=1 / 30, max_speed_rad_s=100.0)
    b.seed(np.zeros(7))
    b.set_target(JointTarget(q=np.full(7, 0.1), gripper=None))
    q_ret = b.step(0.05)
    assert np.array_equal([c[1] for c in arm.commands if c[0] == "move_js"][-1], q_ret)


def test_calib_file_loads_and_matches_measured_sag():
    clk = FakeClock()
    s = load_sag_comp(CALIB, tau_const(0.0), clk)
    clk.sleep_until(10)
    j2 = lambda tau: SagCompensator(s.slope, s.offset, tau_const(tau), clk, ramp_s=0).comp_deg(np.zeros(7))[1]
    assert j2(6.5) == pytest.approx(0.24, abs=0.03) and j2(-6.0) == pytest.approx(-0.81, abs=0.03)


def test_default_off_and_collect_profile_has_no_comp():
    assert load_profile("collect_software_fast").control.streaming.sag_comp_file is None
    assert load_profile("b3_sync").control.streaming.sag_comp_file is None


def test_override_relative_path_resolved_like_other_calib_files():
    p = load_profile("b3_sync", ["control.backend=streaming_js", "control.streaming.rate_hz=200",
                                 "control.streaming.sag_comp_file=../calib/streaming_sag.yaml"])
    assert Path(p.control.streaming.sag_comp_file).resolve() == CALIB.resolve()


def test_run_kwargs_inject_transform():
    from realstack.apps.run import motion_backend_kwargs
    p = load_profile("b3_sync", ["control.backend=streaming_js", "control.streaming.rate_hz=200",
                                 "control.streaming.sag_comp_file=../calib/streaming_sag.yaml"])
    kw = motion_backend_kwargs(p, FakeClock())
    assert isinstance(kw["send_transform"], SagCompensator)
    p2 = load_profile("b3_sync", ["control.backend=streaming_js", "control.streaming.rate_hz=200"])
    assert "send_transform" not in motion_backend_kwargs(p2, FakeClock())

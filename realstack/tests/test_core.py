"""realstack.core 单元测试。

对标: pytest; 差异: 无。
"""
import math

import numpy as np
import pytest

from realstack.core.clock import FakeClock, MonotonicClock
from realstack.core.errors import (CameraError, ConfigError, ContractError, HardwareError,
                                   HardwareReadError, PolicyError, RealstackError, SafetyFault)
from realstack.core.events import (InterventionEvent, ListSink, LoopEvent,
                                   NullInterventionSource, TickRecord)
from realstack.core.registry import Registry
from realstack.core.types import (ActionChunk, ArmState, ExecutedStep, Image, InferRequest,
                                  JointTarget, Source, Stamped, TargetSample)
from realstack.core.units import (DEG2RAD, M2MM, MM2M, RAD2DEG, deg2rad, m2mm, mm2m, rad2deg)


def test_units_match_legacy():
    assert DEG2RAD == math.pi / 180 and RAD2DEG == 180 / math.pi and MM2M == 1 / 1000
    assert M2MM == 1000


def test_unit_helpers_numpy():
    a = np.array([0.0, 180.0])
    assert np.allclose(deg2rad(a), [0, math.pi])
    assert np.allclose(rad2deg(deg2rad(a)), a)
    assert np.allclose(m2mm(mm2m(np.array([5.0, 70.0]))), [5.0, 70.0])


def test_error_hierarchy():
    for e in (ConfigError, ContractError, HardwareError, SafetyFault, PolicyError):
        assert issubclass(e, RealstackError)
    assert issubclass(HardwareReadError, HardwareError) and issubclass(CameraError, HardwareError)


def test_arm_state_rejects_bad_shape():
    with pytest.raises(ContractError):
        ArmState(q=np.zeros(6), gripper=0.0, status={})


def test_arm_state_rejects_nonfinite():
    with pytest.raises(ContractError):
        ArmState(q=np.array([np.nan] * 7), gripper=0.0, status={})


def test_arm_state_copies_and_readonly():
    q = np.zeros(7)
    s = ArmState(q=q, gripper=None, status={})
    q[0] = 1.0
    assert s.q[0] == 0.0 and not s.q.flags.writeable and s.q.dtype == np.float64


def test_frozen():
    s = ArmState(q=np.zeros(7), gripper=0.0, status={})
    with pytest.raises(Exception):
        s.gripper = 1.0


def test_joint_target_validates():
    with pytest.raises(ContractError):
        JointTarget(q=np.zeros(8), gripper=0.0)
    with pytest.raises(ContractError):
        JointTarget(q=np.zeros(7), gripper=float("inf"))
    assert JointTarget(q=np.zeros(7), gripper=None).gripper is None


def test_image_rejects_non_uint8():
    with pytest.raises(ContractError):
        Image(rgb=np.zeros((4, 4, 3), np.float32), camera="high")


def test_image_rejects_bad_shape():
    with pytest.raises(ContractError):
        Image(rgb=np.zeros((4, 4), np.uint8), camera="high")
    assert not Image(rgb=np.zeros((4, 4, 3), np.uint8), camera="high").rgb.flags.writeable


def test_chunk_end_tick():
    assert ActionChunk(0, np.zeros((10, 8), np.float32), 5, 5, 0.0, 0.1).end_tick == 15


def test_chunk_rejects_bad_actions():
    with pytest.raises(ContractError):
        ActionChunk(0, np.zeros(8, np.float32), 0, 0, 0.0, 0.1)
    with pytest.raises(ContractError):
        ActionChunk(0, np.full((2, 8), np.nan, np.float32), 0, 0, 0.0, 0.1)


def test_executed_step_and_target_sample():
    st = ExecutedStep(0, 1, 3, np.zeros(8, np.float32))
    ts = TargetSample(3, JointTarget(np.zeros(7), 0.0), Source.POLICY, st, np.zeros(8))
    assert ts.source == "policy" and ts.step.index == 1
    with pytest.raises(ContractError):
        ExecutedStep(0, 0, 0, np.zeros((2, 2)))


def test_stamped():
    s = Stamped(value=1, t_capture=0.1, t_receive=0.2, seq=3)
    assert s.seq == 3
    with pytest.raises(ContractError):
        Stamped(value=1, t_capture=float("nan"), t_receive=0.2, seq=3)


def test_infer_request_default_conditioning_independent():
    a, b = InferRequest({}, 0), InferRequest({}, 1)
    assert a.conditioning == {} and a.conditioning is not b.conditioning


def test_registry_unknown_name_lists_known():
    r = Registry("executor")
    r.register("sync")(object)
    with pytest.raises(ConfigError, match=r"known: \['sync'\]"):
        r.create("rtc")
    with pytest.raises(ConfigError, match="unknown executor 'rtc'"):
        r.create("rtc")


def test_registry_duplicate_rejected():
    r = Registry("x")
    r.register("a")(object)
    with pytest.raises(ConfigError):
        r.register("a")(dict)


def test_registry_create_passes_kwargs():
    r = Registry("x")

    @r.register("p")
    class P:
        def __init__(self, v):
            self.v = v

    assert r.create("p", v=3).v == 3


def test_fake_clock_sleep_until_advances():
    c = FakeClock()
    c.sleep_until(2.5)
    assert c.now() == 2.5
    c.advance(0.5)
    assert c.now() == 3.0
    c.sleep_until(1.0)  # 不回退
    assert c.now() == 3.0


def test_monotonic_clock():
    import time
    c = MonotonicClock()
    # Windows: time.monotonic 分辨率 ~15.6 ms, time.sleep 可能比 monotonic 的下一跳早醒 -> 允许一个计时器跳的余量
    slack = max(time.get_clock_info("monotonic").resolution, 1e-3) + 1e-3
    for _ in range(5):
        a = c.now()
        c.sleep_until(a + 0.05)
        assert c.now() >= a + 0.05 - slack
        assert c.now() - a < 1.0
    c.sleep_until(c.now() - 1.0)  # 过去的时刻: 立即返回


def test_list_sink_records_emits():
    s = ListSink()
    ev = LoopEvent(tick=1, t=0.1, kind="k", data={"a": 1})
    s.emit(ev)
    assert s.events == [ev]


def test_null_intervention_source_polls_empty():
    assert NullInterventionSource().poll() == []
    assert InterventionEvent(0.0, "k", "a", {}).key == "k"


def test_tick_record_constructs():
    r = TickRecord(0, 0.0, np.zeros(7), None, None, np.zeros(7), None, np.zeros(7), None,
                   "policy", 0, 0, 0.0, 0.0, "NORMAL", [])
    assert r.safety_mode == "NORMAL"


def test_registry_create_forwards_name_kwarg():
    r = Registry("t")

    @r.register("x")
    class X:
        def __init__(self, name):
            self.name = name

    assert r.create("x", name="foo").name == "foo"


# ---- 对齐提示 (2026-11-11 上机加, DAgger 接管前看着数摆主臂)
def test_format_align_hint_ok_and_not_ok():
    import math
    from realstack.policy.loop import format_align_hint
    f = [0.0] * 7
    ok, line = format_align_hint([math.radians(2)] + [0.0] * 6, f, 0.050, 0.045, 5.0, 10.0)
    assert ok and "可以按 t" in line and "j1+2.0" in line
    ok, line = format_align_hint([0.0, math.radians(-12)] + [0.0] * 5, f, 0.050, 0.045, 5.0, 10.0)
    assert not ok and "j2-12.0*" in line and "最大 j2" in line
    ok, line = format_align_hint([0.0] * 7, f, 0.070, 0.045, 5.0, 10.0)   # 关节对齐但夹爪差 25 mm
    assert not ok and "夹爪 +25mm(要<10)" in line
    ok, line = format_align_hint([0.0] * 7, f, None, 0.045, 5.0, 10.0)
    assert not ok and "夹爪 ?" in line

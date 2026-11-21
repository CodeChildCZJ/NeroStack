import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.core.errors import ContractError, HardwareReadError
from realstack.core.events import ListSink
from realstack.core.types import JointTarget
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.perception.contracts.agilex_b8 import AgilexB8Contract
from realstack.perception.contracts.base import contract_registry
from realstack.perception.contracts.openpi_a32 import OpenpiA32Contract
from realstack.perception.hub import SensorHub
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyState


def _hub(arm=None, grip=None, **kw):
    clock = FakeClock()
    st = SafetyState(ListSink(), clock)
    arm = arm or FakeArm(q0=np.full(7, 0.1), clock=clock)
    grip = grip or FakeGripper(width0=0.03, clock=clock)
    frame = np.full((48, 64, 3), 7, np.uint8)
    cams = {n: FakeCamera(name=n, frames=[frame], clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    af = FaultCounter("arm", 3, st)
    cf = {n: FaultCounter(n, 3, st) for n in cams}
    return clock, arm, grip, cams, af, cf, SensorHub(arm, grip, cams, clock, af, cf, **kw)


def test_arm_read_failure_reuses_previous():
    clock, arm, grip, cams, af, cf, hub = _hub()
    s0 = hub.snapshot(0)
    clock.advance(0.03)
    arm.fail_reads = 1
    s1 = hub.snapshot(1)
    np.testing.assert_array_equal(s1.arm.value.q, s0.arm.value.q)
    assert s1.arm.t_capture == s0.arm.t_capture
    assert af.count == 1
    clock.advance(0.03)
    hub.snapshot(2)
    assert af.count == 0


def test_first_read_failure_raises():
    clock, arm, grip, cams, af, cf, hub = _hub()
    arm.fail_reads = 1
    with pytest.raises(HardwareReadError):
        hub.snapshot(0)


def test_gripper_failure_reuses_last():
    clock, arm, grip, cams, af, cf, hub = _hub()
    s0 = hub.snapshot(0)
    grip.fail_reads = 1
    s1 = hub.snapshot(1)
    assert s1.arm.value.gripper == s0.arm.value.gripper
    assert af.count == 1


def test_camera_stall_marks_stale_keeps_last_image():
    clock, arm, grip, cams, af, cf, hub = _hub()
    s0 = hub.snapshot(0)
    assert not any(s0.stale.values())
    cams["high"].stall()
    clock.advance(0.6)
    s1 = hub.snapshot(1)
    assert s1.stale == {"high": True, "wrist": False}
    assert cf["high"].count == 1 and cf["wrist"].count == 0
    np.testing.assert_array_equal(s1.images["high"].value.rgb, s0.images["high"].value.rgb)
    assert s1.images["high"].value.rgb.any()


def _snap():
    return _hub()[-1].snapshot(0)


@pytest.mark.parametrize("cls", [AgilexB8Contract, OpenpiA32Contract])
def test_contract_rejects_unsupported_conditioning(cls):
    with pytest.raises(ContractError):
        cls().encode(_snap(), "p", {"foo": 1})


def test_decode_rejects_d7_and_nonfinite():
    c = AgilexB8Contract()
    with pytest.raises(ContractError):
        c.decode(np.zeros((3, 7), np.float32))
    bad = np.zeros((3, 8), np.float32)
    bad[2, 4] = np.nan
    with pytest.raises(ContractError, match="row 2"):
        c.decode(bad)


def test_decode_units_and_a32_extra_columns():
    a = np.zeros((2, 32), np.float32)
    a[0, :8] = [90, 0, 0, 0, 0, 0, 0, 50]
    out = OpenpiA32Contract().decode(a)
    assert isinstance(out[0], JointTarget)
    assert out[0].q[0] == pytest.approx(np.pi / 2)
    assert out[0].gripper == pytest.approx(0.05)


def test_registry():
    assert isinstance(contract_registry.create("agilex_b8"), AgilexB8Contract)
    assert isinstance(contract_registry.create("openpi_a32"), OpenpiA32Contract)


def test_a32_encode_shapes():
    o = OpenpiA32Contract().encode(_snap(), "p", {})
    assert o["observation/image"].shape == (224, 224, 3)
    assert o["observation/state"].shape == (32,) and o["observation/state"].dtype == np.float32
    assert not o["observation/state"][8:].any()


def test_hub_with_profile_camera_names_encodes():
    from realstack.config.loader import load_profile
    prof = load_profile("ref")
    clock = FakeClock()
    st = SafetyState(ListSink(), clock)
    frame = np.full((48, 64, 3), 9, np.uint8)
    cams = {c.name: FakeCamera(name=c.name, frames=[frame], clock=clock) for c in prof.hardware.cameras}
    for c in cams.values():
        c.open()
    hub = SensorHub(FakeArm(q0=np.zeros(7), clock=clock), FakeGripper(width0=0.01, clock=clock), cams, clock,
                    FaultCounter("arm", 3, st), {n: FaultCounter(n, 3, st) for n in cams})
    snap = hub.snapshot(0)
    for name in ("agilex_b8", "openpi_a32"):
        assert contract_registry.create(name).encode(snap, "p", {})["observation/image"].any()


def test_hub_rejects_mismatched_fault_keys():
    from realstack.core.errors import ConfigError
    clock = FakeClock()
    with pytest.raises(ConfigError):
        SensorHub(FakeArm(clock=clock), FakeGripper(clock=clock), {"high": FakeCamera(name="high", clock=clock)},
                  clock, FaultCounter("a", 3, SafetyState(ListSink(), clock)), {})


def test_a32_matches_direct_resize_with_pad_and_pads_state():
    from openpi_client import image_tools
    snap = _snap()
    o = OpenpiA32Contract().encode(snap, "p", {})
    want = image_tools.resize_with_pad(np.array(snap.images["high"].value.rgb), 224, 224)
    np.testing.assert_array_equal(o["observation/image"], want)
    s8 = AgilexB8Contract().encode(snap, "p", {})["observation/state"]
    np.testing.assert_array_equal(o["observation/state"][:8], s8)
    assert o["observation/state"].shape == (32,)


# ---- policy.image_resize (2026-11-11: 远程 server 减上传量, 模型输入逐字节不变)
def test_agilex_image_resize_default_sends_raw():
    s = _snap()
    obs = AgilexB8Contract().encode(s, "p", {})
    assert obs["observation/image"].shape == np.asarray(s.images["high"].value.rgb).shape


def test_agilex_image_resize_matches_server_resize_and_is_idempotent():
    image_tools = pytest.importorskip("openpi_client.image_tools")
    s = _snap()
    obs = AgilexB8Contract(image_resize=224).encode(s, "p", {})
    for key, cam in (("observation/image", "high"), ("observation/wrist_image", "wrist")):
        raw = np.asarray(s.images[cam].value.rgb, dtype=np.uint8)
        want = np.asarray(image_tools.resize_with_pad(raw, 224, 224))
        assert obs[key].shape == (224, 224, 3) and obs[key].dtype == np.uint8
        assert np.array_equal(obs[key], want)
        # server 端 ResizeImages(224) 对已是 224 的输入恒等 -> 模型输入与发原图时相同
        assert np.array_equal(np.asarray(image_tools.resize_with_pad(obs[key], 224, 224)), want)
    assert np.array_equal(obs["observation/state"], AgilexB8Contract().encode(s, "p", {})["observation/state"])


def test_build_contract_passes_image_resize_and_rejects_unsupported():
    from realstack.apps.run import build_contract
    from realstack.config.loader import load_profile
    p = load_profile("bench_ref", overrides=["policy.image_resize=224"])
    assert build_contract(p).image_resize == 224
    assert build_contract(load_profile("bench_ref")).image_resize is None
    a32 = [n for n in ("bench_pi05", "bench_pi0") if load_profile(n).policy.contract != "agilex_b8"]
    if a32:
        with pytest.raises(ContractError):
            build_contract(load_profile(a32[0], overrides=["policy.image_resize=224"]))

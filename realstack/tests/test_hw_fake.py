"""hw 假硬件 + HardwareSession 测试。

对标: ros2_control mock_components (GenericSystem) 的假硬件测试思路。
差异: 无。
"""
import numpy as np
import pytest

from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.core.errors import CameraError, HardwareError, HardwareReadError
from realstack.hw.fake.arm import FakeArm, FakeGripper, NullArm
from realstack.hw.fake.camera import FakeCamera
from realstack.hw.session import HardwareSession


def test_fake_arm_converges():
    clk = FakeClock()
    arm = FakeArm(np.zeros(7), tau=0.05, clock=clk)
    arm.connect()
    tgt = np.linspace(0.1, 0.7, 7)
    arm.move_j(tgt)
    clk.advance(0.5)
    assert np.max(np.abs(arm.read().q - tgt)) < 1e-3
    assert arm.commands[0][0] == "move_j"


def test_fail_reads():
    arm = FakeArm(np.zeros(7), clock=FakeClock())
    arm.fail_reads = 2
    for _ in range(2):
        with pytest.raises(HardwareReadError):
            arm.read()
    arm.read()
    g = FakeGripper(clock=FakeClock())
    g.fail_reads = 1
    with pytest.raises(HardwareReadError):
        g.read()
    g.write(0.05, 5.0)
    assert g.commands[-1][0] == "write"


def test_null_arm_zero():
    a = NullArm()
    s = a.read()
    assert np.all(s.q == 0) and s.q.shape == (7,)
    a.move_j(np.ones(7))
    assert a.commands and np.all(a.read().q == 0)


def test_fake_camera_bgr_to_rgb_and_stall():
    clk = FakeClock()
    f = np.zeros((2, 2, 3), np.uint8)
    f[:, :] = [0, 0, 255]
    cam = FakeCamera("cam_high", [f], clock=clk)
    with pytest.raises(CameraError):
        cam.read()
    cam.open()
    clk.advance(0.1)
    r = cam.read()
    assert list(r.value.rgb[0, 0]) == [255, 0, 0]
    assert r.value.camera == "cam_high"
    cam.stall()
    clk.advance(1.0)
    r2 = cam.read()
    assert r2.t_capture == r.t_capture


def _session(order, clk, key=("agx_cando", "0")):
    arm = FakeArm(np.zeros(7), clock=clk)
    cam = FakeCamera("c", clock=clk)
    arm.release = lambda: order.append("release")
    cam.close = lambda: order.append("close")
    return HardwareSession(arm, None, {"c": cam}, can_key=key)


def test_session_exit_order_and_channel_owner():
    clk = FakeClock()
    order = []
    with _session(order, clk):
        with pytest.raises(HardwareError, match="already owned"):
            with _session(order, clk):
                pass
    assert order == ["close", "release"]
    with _session([], clk):  # 释放后可再开
        pass


def test_from_profile_fake_and_dry_run():
    clk = FakeClock()
    p = load_profile("ref")
    p = p.model_copy(update={"hardware": p.hardware.model_copy(update={"arm": "fake"})})
    with HardwareSession.from_profile(p, dry_run=False, clock=clk) as hs:
        assert isinstance(hs.arm, FakeArm)
        assert set(hs.cameras) == {c.name for c in p.hardware.cameras}
    with HardwareSession.from_profile(p, dry_run=True, clock=clk) as hs:
        assert isinstance(hs.arm, NullArm)


def test_dry_run_uses_profile_cameras_and_no_can_claim(monkeypatch):
    from realstack.hw import session as S
    from realstack.hw.base import camera_registry
    import realstack.hw.cameras  # noqa: F401  先注册真 "opencv"; 下面用 monkeypatch 临时换 stub, 结束自动还原
    made = []

    class StubCam:
        def __init__(self, name, clock=None, cfg=None, **_):
            self.name = name
            made.append(name)

        def open(self): pass
        def close(self): pass

    monkeypatch.setitem(camera_registry._items, "opencv", StubCam)
    p = load_profile("ref")
    with HardwareSession.from_profile(p, dry_run=True, clock=FakeClock()) as hs:
        assert isinstance(hs.arm, NullArm)
        assert set(made) == {c.name for c in p.hardware.cameras}
        assert not S._OWNED


def test_session_waits_for_first_gripper_status():
    """11-11 上机: 相机走服务后启动太快, 首拍读夹爪 = None 报错; 会话 __enter__ 现在等首个夹爪状态帧。"""
    from realstack.core.errors import HardwareReadError
    from realstack.hw.fake.arm import FakeArm
    from realstack.hw.session import HardwareSession

    class LateGripper:
        def __init__(self):
            self.n = 0
        def read(self):
            self.n += 1
            if self.n < 4:
                raise HardwareReadError("get_gripper_status 返回 None")
            return 0.01
        def write(self, w, f):
            pass
    g = LateGripper()
    with HardwareSession(FakeArm(), g, {}) as hs:
        assert g.n >= 4 and hs.gripper.read() == 0.01

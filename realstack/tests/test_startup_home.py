"""run 启动回起步位 (HardwareCfg.startup_home, 11-19): wait = 按 home 速度回到位再进控制环, 结束恢复 speed_percent;
默认 send_only 行为不变。"""
import numpy as np

from realstack.apps.run import assemble_loop
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.policy.fake_client import FakePolicyClient


class _SpeedArm(FakeArm):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.speeds = []

    def set_speed_percent(self, p):
        self.speeds.append(p)


def _build(overrides):
    clock = FakeClock()
    prof = load_profile("bench_ref", list(overrides))
    arm = _SpeedArm(clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    assemble_loop(prof, arm=arm, gripper=FakeGripper(width0=0.04, clock=clock), cameras=cams,
                  client=FakePolicyClient([np.zeros((8, 8))], clock=clock), clock=clock, probe=False)
    return prof, arm


def test_wait_mode_reaches_home_at_home_speed_then_restores_speed():
    prof, arm = _build(["hardware.startup_home=wait", "hardware.speed_percent=100"])
    assert arm.speeds == [50, 100]                                      # home 速度 = 一半, 走 go() 等待后恢复


def test_default_send_only_does_not_touch_speed():
    prof, arm = _build([])
    assert prof.hardware.startup_home == "send_only" and arm.speeds == []


def test_camera_fault_hold_false_never_holds_on_stale_camera():
    from realstack.safety.state import SafetyMode
    clock = FakeClock()
    prof = load_profile("bench_ref", ["safety.camera_fault_hold=false"])
    arm = _SpeedArm(clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    loop = assemble_loop(prof, arm=arm, gripper=FakeGripper(width0=0.04, clock=clock), cameras=cams,
                         client=FakePolicyClient([np.zeros((8, 8))], clock=clock), clock=clock, probe=False)
    for _ in range(50):
        loop.parts.hub.cam_faults["high"].fail("stale")
    assert loop.parts.safety_state.mode is SafetyMode.RUNNING
    assert load_profile("bench_ref").safety.camera_fault_hold is True

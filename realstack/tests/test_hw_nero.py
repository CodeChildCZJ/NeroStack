"""NERO SDK 驱动 + 命名启动序列测试 (全部假 SDK, 不需要真机)。

对标: ros2_control mock_components 的假硬件测试思路。
差异: 假 SDK 记录调用名序列, 逐项比对旧 nero_env.py / _recover.py 的顺序。
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.core.errors import HardwareError, HardwareReadError
from realstack.hw.base import arm_registry, gripper_registry
from realstack.hw.nero.sdk_arm import NeroSdkArm, NeroSdkGripper
from realstack.hw.nero.sequences import BRINGUP_INFER, BRINGUP_RECOVER

CFG = NS(speed_percent=30, firmware="V112", can_interface="agx_cando", can_channel="0",
         gripper_force_n=5.0)


class FakeEffector:
    def __init__(self):
        self.calls = []
        self.status = NS(msg=NS(value=0.042))

    def move_gripper_m(self, value, force):
        self.calls.append(("move_gripper_m", value, force))

    def get_gripper_status(self):
        return self.status


class FakeSdk:
    OPTIONS = NS(MOTION_MODE=NS(J="J"), EFFECTOR=NS(AGX_GRIPPER="AGX"))

    def __init__(self, enable_after=0, fail=None):
        self.calls = []
        self.enable_n = 0
        self.enable_after = enable_after  # None = 永远 False
        self.fail = fail
        self.eff = FakeEffector()
        self.ja = NS(msg=[0.1] * 7)

    def _rec(self, name, *a):
        self.calls.append(name if not a else (name, *a))
        if self.fail == name:
            raise RuntimeError("boom")

    def connect(self): self._rec("connect")

    def enable(self):
        self.calls.append("enable")
        self.enable_n += 1
        return self.enable_after is not None and self.enable_n > self.enable_after

    def set_normal_mode(self): self._rec("set_normal_mode")
    def _set_leader_follower_config(self, linkage_config): self._rec("_set_leader_follower_config", linkage_config)
    def set_speed_percent(self, p): self._rec("set_speed_percent", p)
    def set_motion_mode(self, m): self._rec("set_motion_mode", m)

    def init_effector(self, e):
        self._rec("init_effector", e)
        return self.eff

    def clear_joint_error(self, n): self._rec("clear_joint_error", n)
    def reset(self): self._rec("reset")
    def disconnect(self): self._rec("disconnect")
    def disable(self): self._rec("disable")
    def get_joint_angles(self): return self.ja
    def move_j(self, q): self._rec("move_j", q)
    def move_js(self, q): self._rec("move_js", q)
    def move_mit(self, *a): self._rec("move_mit", *a)
    def move_cpv_pos(self, j, p): self._rec("move_cpv_pos", j, p)
    def get_motor_states(self, i): return NS(msg=NS(torque=0.1 * i))


def _arm(sdk, clock=None):
    return NeroSdkArm(CFG, sdk_factory=lambda cfg: sdk, clock=clock or FakeClock())


def test_bringup_infer_order():
    sdk = FakeSdk()
    BRINGUP_INFER.run(sdk, CFG, FakeClock())
    assert sdk.calls == ["connect", "enable", "set_normal_mode",
                         ("_set_leader_follower_config", 0x00),
                         ("set_speed_percent", 30), ("set_motion_mode", "J"),
                         ("init_effector", "AGX")]


def test_enable_retries_with_normal_mode():
    sdk = FakeSdk(enable_after=3)
    BRINGUP_INFER.run(sdk, CFG, FakeClock())
    assert sdk.calls[:8] == ["connect", "enable", "set_normal_mode", "enable", "set_normal_mode",
                             "enable", "set_normal_mode", "enable"]
    assert sdk.calls.count("set_normal_mode") == 3 + 1  # 3 次重试 + 1 次 linkage 前


def test_enable_timeout():
    clk = FakeClock()
    sdk = FakeSdk(enable_after=None)
    with pytest.raises(HardwareError, match="5s"):
        BRINGUP_INFER.run(sdk, CFG, clk)
    assert 5.0 <= clk.now() < 5.1


@pytest.mark.parametrize("name", ["_set_leader_follower_config", "set_speed_percent",
                                  "set_motion_mode", "init_effector"])
def test_bringup_failures_raise(name):
    with pytest.raises(HardwareError):
        BRINGUP_INFER.run(FakeSdk(fail=name), CFG, FakeClock())


def test_bringup_recover_order():
    sdk = FakeSdk()
    BRINGUP_RECOVER.run(sdk, CFG, FakeClock())
    assert sdk.calls == [("clear_joint_error", 255), "reset", "disable",
                         "set_normal_mode", ("_set_leader_follower_config", 0x00), "enable"]


def test_recover_no_brake_release():
    sdk = FakeSdk()
    BRINGUP_RECOVER.run(sdk, CFG, FakeClock(), release_brake=False)
    assert "disable" not in sdk.calls


def test_recover_timeout_returns_false():
    assert BRINGUP_RECOVER.run(FakeSdk(enable_after=None), CFG, FakeClock()) is False


def test_recover_enable_exceptions_keep_polling():
    sdk = FakeSdk()
    n = {"k": 0}

    def enable():
        sdk.calls.append("enable")
        n["k"] += 1
        if n["k"] <= 2:
            raise RuntimeError("x")
        return True
    sdk.enable = enable
    assert BRINGUP_RECOVER.run(sdk, CFG, FakeClock()) is True
    assert sdk.calls.count("enable") == 3


def test_recover_continues_after_step_failures():
    sdk = FakeSdk(fail="clear_joint_error")
    sdk._set_leader_follower_config = lambda linkage_config: (_ for _ in ()).throw(RuntimeError("l"))
    sdk.disable = lambda: (_ for _ in ()).throw(RuntimeError("d"))
    assert BRINGUP_RECOVER.run(sdk, CFG, FakeClock()) is True
    assert sdk.calls[-1] == "enable"


def test_init_effector_none_raises():
    sdk = FakeSdk()
    sdk.init_effector = lambda e: None
    with pytest.raises(HardwareError):
        BRINGUP_INFER.run(sdk, CFG, FakeClock())


def test_read_ok_and_failures():
    sdk = FakeSdk()
    arm = _arm(sdk)
    arm.connect()
    assert np.allclose(arm.read().q, 0.1)
    sdk.ja = NS(msg=None)
    with pytest.raises(HardwareReadError):
        arm.read()
    sdk.ja = None
    with pytest.raises(HardwareReadError):
        arm.read()
    sdk.ja = NS(msg=[0.0] * 6)
    with pytest.raises(HardwareReadError):
        arm.read()


def test_writes_and_torques():
    sdk = FakeSdk()
    arm = _arm(sdk)
    arm.connect()
    arm.move_j(np.arange(7) * 0.1)
    assert sdk.calls[-1][0] == "move_j" and all(type(x) is float for x in sdk.calls[-1][1])
    arm.move_js(np.zeros(7))
    arm.move_cpv(3, 0.5)
    assert sdk.calls[-1] == ("move_cpv_pos", 3, 0.5)
    arm.clear_errors()
    assert sdk.calls[-1] == ("clear_joint_error", 255)
    assert np.allclose(arm.read_motor_torques(), 0.1 * np.arange(1, 8))


def test_gripper():
    sdk = FakeSdk()
    arm = _arm(sdk)
    arm.connect()
    g = NeroSdkGripper(arm, 5.0)
    g.write(-0.002, 5.0)
    assert sdk.eff.calls[-1] == ("move_gripper_m", 0.0, 5.0)
    g.write(0.05, 3.0)
    assert sdk.eff.calls[-1] == ("move_gripper_m", 0.05, 3.0)
    assert g.read() == pytest.approx(0.042)
    sdk.eff.status = NS(msg=None)
    with pytest.raises(HardwareReadError):
        g.read()


def test_release_does_not_disconnect():
    sdk = FakeSdk()
    arm = _arm(sdk)
    arm.connect()
    arm.release()
    assert "disconnect" not in sdk.calls
    with pytest.raises(HardwareError):
        arm.read()


def test_registered():
    assert isinstance(arm_registry.create("nero_sdk", cfg=CFG, clock=FakeClock(),
                                          sdk_factory=lambda c: FakeSdk()), NeroSdkArm)
    arm = _arm(FakeSdk())
    assert isinstance(gripper_registry.create("nero_sdk", clock=FakeClock(), cfg=CFG, arm=arm),
                      NeroSdkGripper)


def test_connect_readonly_never_enables():
    sdk = FakeSdk()
    arm = _arm(sdk)
    arm.connect_readonly()
    assert sdk.calls == ["connect"]          # 无 enable / disable / reset / move
    assert arm.read().q.shape == (7,)


def test_prepare_motion_sets_effector():
    sdk = FakeSdk()
    arm = _arm(sdk)
    arm.connect_readonly()
    arm.prepare_motion()
    assert arm.effector is sdk.eff
    assert sdk.calls == ["connect", ("set_speed_percent", 30), ("set_motion_mode", "J"), ("init_effector", "AGX")]


# ---------------------------------------------------------------------------
# init_effector_once (Plan 3 T8 fix): pyAgxArm 每实例只许 init_effector 一次
# ---------------------------------------------------------------------------
class OneShotSdk(FakeSdk):
    """= pyAgxArm arm_driver_abstract.py:51-52/163: _effector_kind / _effector 实例属性, 第二次 init 抛 RuntimeError。"""

    def __init__(self, **kw):
        super().__init__(**kw)
        self._effector_kind = None
        self._effector = None

    def init_effector(self, e):
        self._rec("init_effector", e)
        if self._effector_kind is not None:
            raise RuntimeError(f"effector already initialized: {self._effector_kind}")
        self._effector_kind = str(e).strip().lower()
        self._effector = self.eff
        return self.eff


def test_init_effector_once_reuses_existing_handle():
    from realstack.hw.nero.sequences import init_effector_once
    sdk = OneShotSdk()
    assert init_effector_once(sdk) is sdk.eff
    assert init_effector_once(sdk) is sdk.eff                 # 第二次: 复用, 不再调 SDK (否则 RuntimeError)
    assert [c for c in sdk.calls if c[0] == "init_effector"] == [("init_effector", "AGX")]


def test_init_effector_once_rejects_other_effector_kind():
    from realstack.hw.nero.sequences import init_effector_once
    sdk = OneShotSdk()
    sdk._effector_kind, sdk._effector = "revo2", object()
    with pytest.raises(HardwareError):
        init_effector_once(sdk)


def test_second_bringup_and_prepare_motion_on_same_robot_keep_effector():
    sdk = OneShotSdk(enable_after=0)
    arm = NeroSdkArm(CFG, sdk_factory=lambda cfg: sdk, clock=FakeClock())
    arm.connect()
    arm.release()
    arm.connect()                                              # 同一 SDK robot 二次 BRINGUP_INFER
    assert arm.effector is sdk.eff
    arm.prepare_motion()
    assert arm.effector is sdk.eff
    assert NeroSdkGripper(arm).read() == pytest.approx(0.042)


def test_read_raises_when_can_feedback_timestamp_stops_advancing():
    """11-16 真机: 从臂 CAN 断开后 SDK 缓存不再更新, 旧 read() 照样当新鲜值返回。"""
    clock = FakeClock()
    sdk = FakeSdk()
    arm = _arm(sdk, clock)
    arm.connect()
    q = [0.1] * 7
    sdk.ja = NS(msg=q, timestamp=100.0)
    arm.read()                                      # 第一帧: 还没武装
    clock.sleep_until(clock.now() + 1.0)
    arm.read()                                      # 没见过前进 -> 不判 (SDK 不给时间戳 / 启动期不误报)
    sdk.ja = NS(msg=q, timestamp=100.005)
    arm.read()                                      # 前进一次 -> 武装
    clock.sleep_until(clock.now() + 0.15)
    arm.read()                                      # 0.15 s < 0.2 s 不报
    clock.sleep_until(clock.now() + 0.1)
    with pytest.raises(HardwareReadError, match="没有新 CAN 帧"):
        arm.read()
    sdk.ja = NS(msg=q, timestamp=100.5)             # 恢复
    assert arm.read().q[0] == 0.1
    sdk.ja = NS(msg=q)                              # 无时间戳 -> 不检查
    clock.sleep_until(clock.now() + 5.0)
    arm.read()

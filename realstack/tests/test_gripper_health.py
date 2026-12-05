"""11-23: 夹爪过热自锁 -> doctor 报 FAIL; realstack gripper 先清报错再动 / reset 只清不动。"""
from realstack.apps.doctor import classify_gripper
from realstack.apps.ops import ensure_gripper_healthy, grip_faults


class G:
    def __init__(self, states):
        self.states, self.resets = list(states), 0

    def health(self):
        return self.states[0] if len(self.states) == 1 else self.states.pop(0)

    def reset(self):
        self.resets += 1
        return True


BAD = {"driver_enable_status": False, "driver_error_status": True, "motor_overheating": True, "width_mm": 0.0}
GOOD = {"driver_enable_status": True, "driver_error_status": False, "motor_overheating": False, "width_mm": 40.0}


def test_classify_gripper():
    assert classify_gripper(BAD)[0] is False
    assert classify_gripper(GOOD)[0] is True
    assert classify_gripper({**GOOD, "driver_enable_status": False})[0] is True   # 只是没使能: 下发会使能
    assert classify_gripper(None)[0] is None


def test_healthy_gripper_not_reset():
    g = G([GOOD])
    assert ensure_gripper_healthy(g, sleep=lambda s: None) and g.resets == 0


def test_faulted_gripper_reset_then_ok():
    g = G([BAD, GOOD])
    assert ensure_gripper_healthy(g, sleep=lambda s: None) and g.resets == 1


def test_fault_persists_reports_false():
    g = G([BAD, BAD])
    assert not ensure_gripper_healthy(g, sleep=lambda s: None) and g.resets == 1


def test_force_reset_and_fake_gripper():
    g = G([GOOD, GOOD])
    assert ensure_gripper_healthy(g, force_reset=True, sleep=lambda s: None) and g.resets == 1
    assert ensure_gripper_healthy(object())   # 假夹爪没有 health
    assert grip_faults(BAD) == ["driver_error_status", "motor_overheating"]


def test_sdk_gripper_warns_once_on_driver_fault(capsys):
    from types import SimpleNamespace as NS
    from realstack.hw.nero.sdk_arm import NeroSdkGripper
    st = {"bad": False}

    class Eff:
        def get_gripper_status(self):
            f = NS(driver_error_status=st["bad"], motor_overheating=st["bad"], driver_overheating=False, driver_overcurrent=False)
            return NS(msg=NS(value=0.0292, foc_status=f))

    g = NeroSdkGripper(NS(effector=Eff()), force_n=3.0)
    assert abs(g.read() - 0.0292) < 1e-9 and "!!!" not in capsys.readouterr().out
    st["bad"] = True
    g.read(); g.read()
    assert capsys.readouterr().out.count("夹爪驱动报错") == 1
    st["bad"] = False
    g.read()
    st["bad"] = True
    g.read()
    assert capsys.readouterr().out.count("夹爪驱动报错") == 1          # 恢复后再次故障会再提示

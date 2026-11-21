"""r5 (2026-11-13, SDK-REUSE-20261113-03/08): NERO 反馈帧接收证据 (SDK 公开回调) + SensorHub 按接收定样本。

全部假 SDK / 假时钟, 不需要真机。另有两条测试对**已安装的** pyAgxArm 源码锁死帧 ID 和公开入口 (没装就跳过)。
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.core.errors import ContractError, HardwareReadError
from realstack.core.types import ArmState, RxEvidence
from realstack.hw.nero.rx_monitor import NERO_FEEDBACK_IDS, PINNED_SDK_VERSION, RxMonitor
from realstack.hw.nero.sdk_arm import NeroSdkArm, NeroSdkGripper
from realstack.perception.hub import SensorHub
from realstack.tests.test_hw_nero import CFG, FakeSdk

JOINT = NERO_FEEDBACK_IDS["joint"]
FLANGE = NERO_FEEDBACK_IDS["flange"]
GRIP = NERO_FEEDBACK_IDS["gripper"]


class FakeCtx:
    def __init__(self):
        self.cbs = []

    def register_parser_packet_fun(self, cb):
        self.cbs.append(cb)

    def emit(self, *ids):
        for i in ids:
            for cb in self.cbs:
                cb(NS(arbitration_id=i))


class CtxSdk(FakeSdk):
    """FakeSdk + SDK 公开回调入口 get_context()。"""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.ctx = FakeCtx()
        self.fp = NS(msg=[0.1, 0.2, 0.3, 0.01, 0.02, 0.03])

    def get_context(self):
        return self.ctx

    def get_flange_pose(self):
        return self.fp

    def init_effector(self, e):  # 真 SDK: init_effector 时夹爪解码器才挂到回调链上 (submodel_driver_context_abstract:18)
        self.ctx.cbs.append(self.grip_decoder)
        return super().init_effector(e)

    @staticmethod
    def grip_decoder(msg):
        pass


def _order_ok(sdk, arm):
    """监视器回调排在夹爪解码器之后 (= 回调触发时 SDK 缓存已更新)。"""
    cbs = sdk.ctx.cbs
    return cbs.index(CtxSdk.grip_decoder) < cbs.index(arm.rx.on_frame)


def _mon(clock=None, ctx=None):
    clock = clock or FakeClock()
    ctx = ctx or FakeCtx()
    m = RxMonitor(clock)
    assert m.attach(NS(get_context=lambda: ctx), sdk_version=PINNED_SDK_VERSION)
    return m, ctx, clock


# ---------------------------------------------------------------- RxMonitor
def test_monitor_group_t_rx_is_oldest_id_and_counts():
    m, ctx, clock = _mon()
    ctx.emit(*JOINT)                       # t=0 全部到齐
    clock.advance(0.01)
    ctx.emit(0x2A5, 0x2A6, 0x2A9)          # t=0.01: 0x2A7 没更新
    ev = m.evidence("joint")
    assert ev.state == "proven" and ev.t_rx == pytest.approx(0.0)   # 最旧的那组决定 (0x2A7 停在 0)
    assert ev.counts == (2, 2, 1, 2)
    clock.advance(0.01)
    ctx.emit(0x2A7)
    assert m.evidence("joint").t_rx == pytest.approx(0.01)
    assert m.evidence("flange").state == "unproven"                 # 法兰帧一帧没来


def test_monitor_missing_id_unknown_id_ignored_and_reason():
    m, ctx, _ = _mon()
    ctx.emit(0x2A5, 0x2A7, 0x2A9, 0x123, 0x2A1)
    ev = m.evidence("joint")
    assert ev.state == "unproven" and ev.t_rx is None and ev.reason == "never_received:0x2A6"
    ctx.emit(*FLANGE, *GRIP)
    assert m.evidence("flange").state == "proven" and m.evidence("gripper").counts == (1,)


def test_monitor_attach_failures_stay_unproven():
    m = RxMonitor(FakeClock())
    assert not m.attach(NS(get_context=lambda: FakeCtx()), sdk_version="9.9.9")
    assert m.evidence("joint").reason.startswith("sdk_version:9.9.9")
    m2 = RxMonitor(FakeClock())
    assert not m2.attach(NS(), sdk_version=PINNED_SDK_VERSION)           # 没有公开 get_context
    assert m2.evidence("gripper").reason.startswith("register_failed")
    m2.on_frame(NS(arbitration_id=0x2A8))                                # 没注册成功: 回调不起作用
    assert m2.evidence("gripper").counts == (0,)
    assert RxMonitor(FakeClock()).evidence("joint").reason == "not_attached"


def test_monitor_callback_error_poisons_until_reconnect():
    m, ctx, _ = _mon()
    ctx.emit(*JOINT)
    assert m.evidence("joint").state == "proven"
    for cb in ctx.cbs:
        cb(NS())                      # 没有 arbitration_id: 回调里出错 -> 吞掉, 不往 SDK 线程抛
    assert m.callback_errors == 1
    ctx.emit(*JOINT)
    ev = m.evidence("joint")
    assert ev.state == "unproven" and ev.reason.startswith("callback_error")


def test_monitor_deactivate_ignores_frames():
    m, ctx, clock = _mon()
    ctx.emit(*JOINT)
    m.deactivate()
    clock.advance(1.0)
    ctx.emit(*JOINT)
    ev = m.evidence("joint")
    assert ev.state == "unproven" and ev.reason == "deactivated" and ev.counts == (1, 1, 1, 1)


def test_rx_evidence_contract():
    with pytest.raises(ContractError):
        RxEvidence("joint", "proven", None)
    with pytest.raises(ContractError):
        RxEvidence("joint", "proven", float("nan"))
    with pytest.raises(ContractError):
        RxEvidence("joint", "unproven", None)              # unproven 必须说原因
    with pytest.raises(ContractError):
        RxEvidence("joint", "fresh", 1.0)
    assert RxEvidence.missing("gripper").reason == "no_monitor"


# ---------------------------------------------------------------- 已安装 SDK 锁死 (没装就跳过)
def test_installed_sdk_frame_ids_and_public_entry_match():
    pytest.importorskip("pyAgxArm")
    from importlib.metadata import version
    assert version("pyAgxArm") == PINNED_SDK_VERSION, "SDK 版本变了: 重新核对帧 ID 与回调语义后再改 PINNED_SDK_VERSION"
    from pyAgxArm.utiles.fps import FPSManager
    from pyAgxArm.protocols.can_protocol.drivers.core import arm_driver_abstract, driver_context
    from pyAgxArm.protocols.can_protocol.drivers.nero.default.parser import Parser as NeroParser
    from pyAgxArm.protocols.can_protocol.drivers.effector.agx_gripper.default.parser import Parser as GripParser
    # 用 SDK 自己的接收表 (NERO 继承 Piper 的 0x2A2-0x2A7 再加 0x2A9; 夹爪单独一张表), 不靠正则扫源码
    rx = {**NeroParser(fps_manager=FPSManager())._build_rx_map(),
          **GripParser(fps_manager=FPSManager())._build_rx_map()}
    names = {0x2A5: "joint_12", 0x2A6: "joint_34", 0x2A7: "joint_56", 0x2A9: "joint_7",
             0x2A2: "end_pose_xy", 0x2A3: "end_pose_zrx", 0x2A4: "end_pose_ryrz", 0x2A8: "gripper"}
    for fid, name in names.items():
        assert fid in rx and rx[fid][0] == name, f"帧 0x{fid:X} 不再映射到 {name}: {rx.get(fid)}"
    assert set(JOINT) | set(FLANGE) | set(GRIP) == set(names)
    # 公开入口存在, 且回调是同步顺序调用 (driver_context._run_parser_packet_funs)
    assert hasattr(arm_driver_abstract.ArmDriverAbstract, "get_context")
    assert hasattr(driver_context.DriverContext, "register_parser_packet_fun")
    run_src = inspect.getsource(driver_context.DriverContext._run_parser_packet_funs)
    assert "for cb in self._parser_packet_fun_list" in run_src


# ---------------------------------------------------------------- NeroSdkArm / Gripper
CFG_RX = NS(**vars(CFG), rx_freshness=True)


def _arm(sdk, clock, cfg=CFG_RX):
    return NeroSdkArm(cfg, sdk_factory=lambda c: sdk, clock=clock)


def test_sdk_arm_flag_off_is_inert_r4_behaviour():
    """hardware.rx_freshness 关 (默认): 不取 get_context、不挂回调、read() 的 status 仍是 {} (= r4)。"""
    sdk = CtxSdk()

    def no_ctx():
        raise AssertionError("flag 关时不得调 get_context")

    sdk.get_context = no_ctx
    arm = _arm(sdk, FakeClock(), cfg=CFG)
    arm.connect()
    assert arm.rx is None and sdk.ctx.cbs == [CtxSdk.grip_decoder]
    assert arm.read().status == {}
    assert arm.read_flange_sdk()[1].reason == "rx_freshness_off"
    g = NeroSdkGripper(arm, 5.0)
    g.read()
    assert g.last_status["rx"].reason == "rx_freshness_off"
    arm.connect_readonly()
    arm.prepare_motion()
    assert arm.rx is None


def test_sdk_arm_attaches_on_connect_and_attaches_evidence(monkeypatch):
    monkeypatch.setattr("realstack.hw.nero.rx_monitor.installed_sdk_version", lambda: PINNED_SDK_VERSION)
    clock = FakeClock(5.0)
    sdk = CtxSdk()
    arm = _arm(sdk, clock)
    arm.connect()
    assert len(sdk.ctx.cbs) == 2 and _order_ok(sdk, arm)  # BRINGUP(init_effector) 之后才挂
    st = arm.read()
    assert st.status["rx"].state == "unproven"           # 还没收到任何反馈帧
    t0 = clock.now()                                     # connect 的上电流程会推进假时钟, 不能写死 5.0
    sdk.ctx.emit(*JOINT, *FLANGE)
    clock.advance(0.02)
    sdk.ctx.emit(0x2A5)
    st = arm.read()
    assert st.status["rx"].state == "proven" and st.status["rx"].t_rx == pytest.approx(t0)
    v, ev = arm.read_flange_sdk()
    assert v.shape == (6,) and ev.group == "flange" and ev.state == "proven"
    sdk.fp = NS(msg=[0.0] * 5)
    with pytest.raises(HardwareReadError):
        arm.read_flange_sdk()


def test_sdk_arm_reconnect_new_monitor_old_deactivated(monkeypatch):
    monkeypatch.setattr("realstack.hw.nero.rx_monitor.installed_sdk_version", lambda: PINNED_SDK_VERSION)
    clock = FakeClock()
    sdk = CtxSdk()
    arm = _arm(sdk, clock)
    arm.connect()
    old = arm.rx
    sdk.ctx.emit(*JOINT)
    arm.release()
    assert old.evidence("joint").reason == "deactivated"
    sdk2 = CtxSdk()
    arm._factory = lambda cfg: sdk2
    arm.connect_readonly()                                # 重连: 新 robot 新监视器 (SDK 无注销, 旧回调停用)
    assert arm.rx is not old
    assert arm.read().status["rx"].state == "unproven"    # 不跨连接延续
    sdk2.ctx.emit(*JOINT, *GRIP)
    sdk.ctx.emit(*JOINT)                                  # 旧 robot 的帧不影响任何人
    assert arm.read().status["rx"].state == "proven"
    # 只读连接没 init_effector -> 夹爪解码器不在链上 -> 不跟踪夹爪组 (否则会给 SDK 根本没解析的帧盖章)
    assert arm.rx.evidence("gripper").reason == "not_monitored"
    ro = arm.rx
    arm.prepare_motion()                                  # recover 路径: 这时才 init_effector -> 换监视器跟上夹爪
    assert arm.rx is not ro and ro.evidence("joint").reason == "deactivated" and _order_ok(sdk2, arm)
    assert arm.rx.evidence("gripper").reason == "never_received:0x2A8"
    sdk2.ctx.emit(*GRIP)
    assert arm.rx.evidence("gripper").state == "proven"
    arm.release()
    assert arm.rx.evidence("joint").reason == "deactivated"


def test_sdk_arm_failed_bringup_leaves_no_live_monitor(monkeypatch):
    monkeypatch.setattr("realstack.hw.nero.rx_monitor.installed_sdk_version", lambda: PINNED_SDK_VERSION)
    sdk = CtxSdk()
    arm = _arm(sdk, FakeClock())
    arm.connect()
    old = arm.rx
    bad = CtxSdk(enable_after=None)                       # 永远使能不了 -> BRINGUP 抛
    arm._factory = lambda cfg: bad
    with pytest.raises(Exception):
        arm.connect()
    assert old.evidence("joint").reason == "deactivated" and arm.rx is old   # 旧证据作废, 没挂新的


def test_sdk_arm_without_public_context_is_unproven_not_error(monkeypatch):
    monkeypatch.setattr("realstack.hw.nero.rx_monitor.installed_sdk_version", lambda: PINNED_SDK_VERSION)
    arm = _arm(FakeSdk(), FakeClock())                    # 老替身没有 get_context
    arm.connect()
    ev = arm.read().status["rx"]
    assert ev.state == "unproven" and ev.reason.startswith("register_failed")


def test_gripper_mode_force_and_evidence(monkeypatch):
    monkeypatch.setattr("realstack.hw.nero.rx_monitor.installed_sdk_version", lambda: PINNED_SDK_VERSION)
    clock = FakeClock()
    sdk = CtxSdk()
    arm = _arm(sdk, clock)
    arm.connect()
    g = NeroSdkGripper(arm, 5.0)
    sdk.eff.status = NS(msg=NS(value=0.031, force=1.25, mode="width"))
    sdk.ctx.emit(*GRIP)
    assert g.read() == pytest.approx(0.031)
    assert g.last_status["force_n"] == pytest.approx(1.25) and g.last_status["mode"] == "width"
    assert g.last_status["rx"].state == "proven"
    sdk.eff.status = NS(msg=NS(value=45.0, force=1.0, mode="angle"))   # 角度模式: 单位是度, 不当米
    with pytest.raises(HardwareReadError):
        g.read()
    assert g.last_status["width_m"] == pytest.approx(0.031)             # 失败不覆盖上一份


# ---------------------------------------------------------------- SensorHub 门控
class EvArm:
    """按测试给定的 RxEvidence 返回读数的假臂。"""

    def __init__(self):
        self.q = np.zeros(7)
        self.ev: RxEvidence | None = RxEvidence.missing("joint", "never_received:0x2A5")
        self.fail = False

    def read(self):
        if self.fail:
            raise HardwareReadError("boom")
        status = {} if self.ev is None else {"rx": self.ev}
        return ArmState(q=self.q.copy(), gripper=None, status=status)


class EvGrip:
    def __init__(self):
        self.w = 0.05
        self.last_status = None

    def read(self):
        self.last_status = {"width_m": self.w, "force_n": 0.5, "mode": "width",
                            "rx": RxEvidence("gripper", "proven", 0.0)}
        return self.w


class _F:
    def __init__(self):
        self.n_fail = 0

    def ok(self):
        pass

    def fail(self, detail=""):
        self.n_fail += 1
        return self.n_fail


def _hub(arm, clock, gating=True):
    return SensorHub(arm, EvGrip(), {}, clock, arm_faults=_F(), cam_faults={}, rx_gating=gating)


def _proven(t):
    return RxEvidence("joint", "proven", t, (1, 1, 1, 1))


def test_hub_gating_only_new_frames_make_new_samples():
    clock = FakeClock(10.0)
    arm = EvArm()
    hub = _hub(arm, clock)
    s1 = hub.snapshot(0).arm
    assert s1.seq == 1 and s1.t_capture == pytest.approx(10.0) and s1.value.status["freshness"] == "unproven"
    clock.advance(0.033)
    assert hub.snapshot(1).arm.seq == 1                    # 仍 unproven: 不是新样本
    arm.ev, arm.q = _proven(10.05), np.full(7, 0.1)
    clock.advance(0.033)
    s2 = hub.snapshot(2).arm
    assert s2.seq == 2 and s2.t_capture == pytest.approx(10.05) and s2.value.status["freshness"] == "proven"
    assert np.allclose(s2.value.q, 0.1) and s2.value.status["gripper"]["force_n"] == 0.5
    arm.q = np.full(7, 0.2)                                # 同一份接收证据 (重复 poll 缓存), 值变了也不算
    clock.advance(0.033)
    s3 = hub.snapshot(3).arm
    assert (s3.seq, s3.t_capture) == (2, s2.t_capture) and np.allclose(s3.value.q, 0.1)
    assert s3.t_receive == pytest.approx(clock.now())
    arm.ev = _proven(10.12)                                # 新帧 (读数相同也算新证据)
    clock.advance(0.033)
    s4 = hub.snapshot(4).arm
    assert s4.seq == 3 and s4.t_capture == pytest.approx(10.12) and np.allclose(s4.value.q, 0.2)
    arm.fail = True                                        # 读失败: 沿用, seq 不变
    clock.advance(0.033)
    s5 = hub.snapshot(5).arm
    assert (s5.seq, s5.t_capture) == (3, s4.t_capture) and hub.arm_faults.n_fail == 1
    arm.fail, arm.ev = False, RxEvidence("joint", "unproven", None, (5, 5, 5, 5), "callback_error:x")
    clock.advance(0.033)
    assert hub.snapshot(6).arm.seq == 3                    # 变成 unproven: 冻结在最后一份可信样本


def test_hub_gating_stale_proven_before_startup_stamp_not_new():
    clock = FakeClock(10.0)
    arm = EvArm()
    hub = _hub(arm, clock)
    hub.snapshot(0)                                        # unproven 首样本 t_capture=10.0 (主机时刻)
    arm.ev = _proven(9.99)                                 # 证据比首样本还旧: 不算新样本 (t_capture 必须单调)
    clock.advance(0.033)
    assert hub.snapshot(1).arm.seq == 1
    arm.ev = _proven(10.04)
    clock.advance(0.033)
    assert hub.snapshot(2).arm.seq == 2


def test_hub_gating_off_is_old_behaviour_and_no_evidence_driver_unknown():
    clock = FakeClock(1.0)
    arm = EvArm()
    hub = _hub(arm, clock, gating=False)
    a, b = hub.snapshot(0).arm, None
    clock.advance(0.03)
    b = hub.snapshot(1).arm
    assert (a.seq, b.seq) == (1, 2) and b.t_capture == pytest.approx(1.03)  # 旧: 每次读成功都是新样本
    assert "freshness" not in b.value.status
    arm2 = EvArm()
    arm2.ev = None                                         # 驱动不提供证据 (假臂 / 回放)
    hub2 = _hub(arm2, clock, gating=True)
    s = hub2.snapshot(0).arm
    clock.advance(0.03)
    s2 = hub2.snapshot(1).arm
    assert s2.seq == s.seq + 1 and s2.value.status["freshness"] == "unknown"


# ---------------------------------------------------------------- r6 (8f #35 P1): 证据永久 unproven 时不能冻结且无声
class MovingArm:
    """真实 q 以 0.5 rad/s 在动; 第一次读是 proven, 之后证据永久 unproven (= 8f probes_8f_r5_frozen_arm.py)。"""

    def __init__(self, clock):
        self.clock, self.k, self.fail = clock, 0, False

    def read(self):
        self.k += 1
        if self.fail:
            raise HardwareReadError("boom")
        t = self.clock.now()
        ev = (RxEvidence("joint", "proven", t - 0.002, (1, 1, 1, 1)) if self.k == 1
              else RxEvidence("joint", "unproven", None, (1, 1, 1, 1), "callback_error:RuntimeError()"))
        return ArmState(q=np.full(7, 0.5 * (t - 100.0)), gripper=None, status={"rx": ev})


def test_hub_gating_frozen_unproven_sample_goes_stale_faults_and_reaches_hold():
    from realstack.core.events import ListSink
    from realstack.safety.faults import FaultCounter
    from realstack.safety.state import SafetyMode, SafetyState
    clock = FakeClock(100.0)
    state = SafetyState(ListSink(), clock)
    faults = FaultCounter("arm", 3, state)
    hub = SensorHub(MovingArm(clock), EvGrip(), {}, clock, arm_faults=faults, cam_faults={}, stale_after_s=0.5,
                    rx_gating=True)
    first = hub.snapshot(0)
    assert first.stale == {"arm": False} and first.arm.value.status["freshness"] == "proven"
    modes = []
    for tick in range(1, 31):
        clock._t = 100.0 + tick / 30.0
        s = hub.snapshot(tick)
        modes.append(state.mode)
        assert s.arm.seq == 1 and s.arm.value.status["freshness"] == "held:callback_error:RuntimeError()"
        assert s.stale["arm"] == (clock.now() - s.arm.t_capture > 0.5)
    assert state.mode is SafetyMode.HOLD                         # 修之前: stale={}、freshness=proven、0 次 fail
    first_hold = modes.index(SafetyMode.HOLD) + 1                # 陈旧之后连续 3 拍 fail 才 HOLD (0.5 s + 3 拍)
    assert 100.0 + first_hold / 30.0 - first.arm.t_capture == pytest.approx(0.5 + 3 / 30.0, abs=1 / 30.0 + 1e-9)


def test_hub_gating_held_reasons_and_recovery_resets_faults():
    clock = FakeClock(10.0)
    arm = EvArm()
    hub = _hub(arm, clock)
    arm.ev = _proven(9.999)
    hub.snapshot(0)
    clock.advance(0.033)
    assert hub.snapshot(1).arm.value.status["freshness"] == "held:no_new_frame"     # 同一份证据: 重复 poll
    arm.fail = True
    clock.advance(0.033)
    assert hub.snapshot(2).arm.value.status["freshness"] == "held:read_failed"
    arm.fail = False
    clock.advance(0.6)                                                               # 停更超过 stale_after_s
    s = hub.snapshot(3)
    assert s.stale["arm"] and s.arm.value.status["freshness"] == "held:no_new_frame"
    n = hub.arm_faults.n_fail
    arm.ev = _proven(clock.now() - 0.001)                                           # 新帧来了: 新样本, 不再陈旧
    clock.advance(0.033)
    s = hub.snapshot(4)
    assert s.arm.seq == 2 and not s.stale["arm"] and s.arm.value.status["freshness"] == "proven"
    assert hub.arm_faults.n_fail == n                                                # 恢复那拍不记 fail


def test_hub_gating_off_stale_has_no_arm_key_and_no_rx_faults():
    clock = FakeClock(1.0)
    hub = _hub(EvArm(), clock, gating=False)
    for k in range(30):
        clock.advance(0.033)
        s = hub.snapshot(k)
    assert "arm" not in s.stale and hub.arm_faults.n_fail == 0

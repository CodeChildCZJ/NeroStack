"""主臂单独 USB-CAN (2026-11-10 上机实测): 共总线时主臂控制帧直达从臂, 软件遥操 / DAgger 须主臂自己的总线。

对标: GrahamZen/lerobot_robot_nero_dual + piper 双适配器方案 (PC 读主臂 -> PC 给从臂下指令, 两条总线不相连)。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.core.errors import ConfigError, HardwareError
from realstack.hw.nero.can_sniffer import leader_bus_params, make_sniffer


def test_teleop_on_shared_bus_rejected():
    with pytest.raises((ConfigError, ValueError), match="单独"):
        load_profile("bench_ref_dagger", ["hardware.leader.source=sdk_bus"])
    with pytest.raises((ConfigError, ValueError), match="单独"):
        load_profile("collect_software", ["hardware.leader.source=sdk_bus"])


def test_teleop_standalone_same_channel_rejected():
    with pytest.raises((ConfigError, ValueError), match="不同"):
        load_profile("bench_ref_dagger", ["hardware.leader.can_channel=0"])  # int 也接受 (转 str)
    assert load_profile("bench_ref_dagger", ["hardware.leader.can_channel=2"]).hardware.leader.can_channel == "2"


def test_shared_bus_escape_hatch_and_linkage_profile_unaffected():
    p = load_profile("bench_ref_dagger", ["hardware.leader.source=sdk_bus", "teleop.allow_shared_bus=true"])
    assert p.hardware.leader.source == "sdk_bus"
    lk = load_profile("collect_linkage")  # 固件联动只读采集: 共总线是正确接法
    assert lk.hardware.leader.source == "sdk_bus"
    assert load_profile("bench_ref").hardware.leader.enabled is False


def test_leader_bus_params_inherit_and_override():
    hw = SimpleNamespace(can_interface="agx_cando", can_channel="0",
                         leader=SimpleNamespace(can_interface=None, can_channel=None))
    assert leader_bus_params(hw) == ("agx_cando", "0")
    hw.leader.can_channel = "1"
    assert leader_bus_params(hw) == ("agx_cando", "1")
    hw.leader.can_interface = "gs_usb"
    assert leader_bus_params(hw) == ("gs_usb", "1")


def test_make_sniffer_refuses_standalone_on_sdk_device():
    hw = SimpleNamespace(can_interface="agx_cando", can_channel="0",
                         leader=SimpleNamespace(source="standalone", can_interface=None, can_channel=None))
    with pytest.raises(HardwareError, match="单独"):
        make_sniffer(hw, FakeClock(), arm=object())
    hw.leader.can_channel = "1"
    sn = make_sniffer(hw, FakeClock(), arm=object())  # 惰性开总线: 构造不碰硬件
    assert sn.mode == "bus_reader"


# ---------------------------------------------------------------- 使能前总线身份核对 (上机实测加)
class _Ctx:
    """假 pyAgxArm DriverContext: 注册回调时立刻按脚本喂帧。"""

    def __init__(self, ids):
        self._parser_packet_fun_list = []
        self.ids = ids

    def register_parser_packet_fun(self, cb):
        self._parser_packet_fun_list.append(cb)
        for a in self.ids:
            cb(SimpleNamespace(arbitration_id=a, data=b"\0" * 8))


def _robot(ids):
    r = SimpleNamespace()
    r._ctx = _Ctx(ids)
    return r


def test_bus_identity_ok_and_callback_removed():
    from realstack.hw.nero.sequences import check_bus_identity
    r = _robot([0x251, 0x252, 0x2A1])
    c = check_bus_identity(r, FakeClock(), window_s=0.0)
    assert c["follower"] == 2 and c["leader"] == 0 and r._ctx._parser_packet_fun_list == []


def test_bus_identity_rejects_leader_on_follower_bus():
    from realstack.hw.nero.sequences import check_bus_identity
    with pytest.raises(HardwareError, match="主臂控制帧"):
        check_bus_identity(_robot([0x251, 0x155]), FakeClock(), window_s=0.0)


def test_bus_identity_rejects_bus_without_follower_feedback():
    from realstack.hw.nero.sequences import check_bus_identity
    r = _robot([0x2A1])
    with pytest.raises(HardwareError, match="没有从臂"):
        check_bus_identity(r, FakeClock(), window_s=0.0)
    assert r._ctx._parser_packet_fun_list == []


def test_bus_identity_skipped_for_doubles_without_ctx():
    from realstack.hw.nero.sequences import check_bus_identity
    assert check_bus_identity(SimpleNamespace(), FakeClock())["skipped"]


def test_bus_standalone_disables_loopback(monkeypatch):
    """agx_cando 默认 local_loopback=True 收不到总线帧 (上机实测两个适配器都 0 帧); 必须同 pyAgxArm 显式关。"""
    import can
    from realstack.hw.nero.can_sniffer import bus_standalone
    import realstack.hw.nero.can_detect as cd
    got = {}
    monkeypatch.setattr(can, "Bus", lambda **kw: got.update(kw) or "BUS")
    monkeypatch.setattr(cd, "resolve_leader_channel", lambda iface, ch: ch)
    hw = SimpleNamespace(can_interface="agx_cando", can_channel="0",
                         leader=SimpleNamespace(can_interface=None, can_channel="1"))
    assert bus_standalone(hw) == "BUS"
    assert got["channel"] == "1" and got["local_loopback"] is False and got["receive_own_messages"] is False


def test_analyze_nominal_dt_from_meta(tmp_path):
    import json
    from realstack.apps.analyze_cli import nominal_dt
    (tmp_path / "meta.json").write_text(json.dumps({"profile": {"control": {"hz": 100.0}}}), encoding="utf-8")
    assert abs(nominal_dt(tmp_path) - 0.01) < 1e-12
    assert abs(nominal_dt(tmp_path / "nope") - 1 / 30) < 1e-12


def test_collect_fps_decoupled_from_control_hz():
    from realstack.apps.collect import collect_fps
    p = load_profile("collect_software_fast")
    assert p.control.hz == 100 and p.control.backend == "streaming_js" and collect_fps(p) == 30
    assert collect_fps(load_profile("collect_software")) == 30  # 未给 fps -> control.hz (旧行为)



# ---------------------------------------------------------------- 通道自动识别 (2026-11-10: exe 默认 "0" 连到了主臂那根)
def _res(**chs):
    return {c: dict(zip(("follower", "leader", "other"), v)) for c, v in chs.items()}


def test_follower_channel_preferred_verified_or_switched():
    from realstack.hw.nero.can_detect import resolve_follower_channel
    two_bus = _res(**{"0": (0, 300, 0), "1": (260, 0, 100)})  # 本机实测: 0 = 主臂, 1 = 从臂
    msgs = []
    assert resolve_follower_channel("agx_cando", "1", lambda: two_bus, msgs.append) == "1" and not msgs
    assert resolve_follower_channel("agx_cando", "0", lambda: two_bus, msgs.append) == "1" and "已自动识别" in msgs[-1]
    assert resolve_follower_channel("agx_cando", "auto", lambda: two_bus, msgs.append) == "1"
    shared = _res(**{"0": (260, 300, 0)})  # 固件联动接法: 一根总线主从都有
    assert resolve_follower_channel("agx_cando", "auto", lambda: shared, msgs.append) == "0"


def test_follower_channel_errors():
    from realstack.hw.nero.can_detect import resolve_follower_channel
    with pytest.raises(HardwareError, match="没有任何"):
        resolve_follower_channel("agx_cando", "auto", lambda: _res(**{"0": (0, 300, 0)}), lambda m: None)
    with pytest.raises(HardwareError, match="多个通道"):
        resolve_follower_channel("agx_cando", "auto", lambda: _res(**{"0": (5, 0, 0), "1": (5, 0, 0)}), lambda m: None)
    assert resolve_follower_channel("socketcan", "can0", lambda: 1 / 0) == "can0"  # 不扫描
    with pytest.raises(ConfigError):
        resolve_follower_channel("socketcan", "auto")


def test_leader_channel_only_leader_frames():
    from realstack.hw.nero.can_detect import resolve_leader_channel
    two_bus = _res(**{"0": (0, 300, 0), "1": (260, 0, 100)})
    assert resolve_leader_channel("agx_cando", "auto", lambda: two_bus, lambda m: None) == "0"
    assert resolve_leader_channel("agx_cando", "1", lambda: two_bus, lambda m: None) == "0"
    with pytest.raises(HardwareError, match="唯一"):
        resolve_leader_channel("agx_cando", "auto", lambda: _res(**{"0": (260, 300, 0)}), lambda m: None)  # 共总线


def test_scan_counts_and_stops_at_out_of_range():
    from realstack.hw.nero.can_detect import scan

    class Bus:
        def __init__(self, ids):
            self.ids = list(ids)

        def recv(self, timeout):
            return SimpleNamespace(arbitration_id=self.ids.pop(0)) if self.ids else None

        def shutdown(self):
            pass

    def opener(iface, ch):
        if ch == "0":
            return Bus([0x155, 0x156, 0x159])
        if ch == "1":
            return Bus([0x251, 0x2A1])
        raise RuntimeError("Channel 2 out of range, detected 2 device(s)")
    r = scan("agx_cando", listen_s=0.05, opener=opener)
    assert r == {"0": {"follower": 0, "leader": 3, "other": 0}, "1": {"follower": 1, "leader": 0, "other": 1}}


def test_default_channel_is_auto_and_teleop_auto_auto_allowed():
    assert load_profile("bench_ref").hardware.can_channel == "0"  # 默认不变 (Plan 1 快照); agx_cando 下总会扫描确认
    p = load_profile("collect_software_fast")
    assert p.hardware.leader.can_channel == "auto" and p.hardware.leader.source == "standalone"


def test_write_fault_stop_after_faults_and_stops_and_throttles_events():
    """11-10 上机: 拔 hub 后 CAN 写一直失败, 循环空转 50 s 刷 1 万条事件。stop_after -> FAULT + on_stop; 事件降频。"""
    from realstack.core.events import ListSink as _LS
    from realstack.safety.faults import FaultCounter
    from realstack.safety.state import SafetyMode, SafetyState
    sink = _LS()
    st = SafetyState(sink)
    stopped = []
    fc = FaultCounter("write", 3, st, stop_after=50, on_stop=lambda: stopped.append(1))
    for _ in range(49):
        fc.fail("x")
    assert st.mode is SafetyMode.HOLD and stopped == []
    fc.fail("x")
    assert st.mode is SafetyMode.FAULT and stopped == [1]
    for _ in range(950):
        fc.fail("x")
    assert stopped == [1]                                                  # 只停一次
    n_fault = sum(1 for e in sink.events if e.kind == "fault")
    assert n_fault < 25                                                    # 1000 次失败只记 ~10 + log2 条
    legacy = FaultCounter("write", 3, SafetyState(_LS()))                  # 默认 None = 旧行为: 永不 FAULT
    for _ in range(200):
        legacy.fail("x")
    assert legacy.state.mode is SafetyMode.HOLD


def test_collect_profiles_enable_write_fault_stop():
    from realstack.config.loader import load_profile
    for name in ("collect_software", "collect_software_fast", "bench_ref_dagger", "bench_ref_dagger_fast"):
        assert load_profile(name).safety.write_fault_stop_after == 50, name
    assert load_profile("bench_ref").safety.write_fault_stop_after is None  # 其它 profile 不变


def test_quick_follower_check_accepts_clean_follower_bus_only():
    """11-11: home 提速 —— 上次的通道先听 80 ms, 只有从臂反馈、没有主臂控制帧才直接用。"""
    from types import SimpleNamespace
    from realstack.hw.nero.can_detect import quick_follower_check

    class Bus:
        def __init__(self, ids):
            self.ids = list(ids)
        def recv(self, timeout):
            return SimpleNamespace(arbitration_id=self.ids.pop(0)) if self.ids else None
        def shutdown(self):
            pass
    assert quick_follower_check("agx_cando", "1", opener=lambda i, c: Bus([0x251] * 50))
    assert not quick_follower_check("agx_cando", "0", opener=lambda i, c: Bus([0x251] * 50 + [0x155]))
    assert not quick_follower_check("agx_cando", "0", opener=lambda i, c: Bus([0x155] * 50))
    def boom(i, c):
        raise OSError("busy")
    assert not quick_follower_check("agx_cando", "2", opener=boom)


def test_follower_channel_with_leader_bus_never_guesses_when_leader_in_controlled_mode(monkeypatch):
    """11-19 主臂镜像: 主臂在受控模式下总线上和从臂一模一样 -> 启用主臂单独总线时必须恰好一根有主臂控制帧, 且不走快速核对。"""
    from realstack.hw.nero import can_detect
    two_bus = _res(**{"0": (0, 300, 0), "1": (260, 0, 100)})
    assert can_detect.resolve_follower_channel("agx_cando", "auto", lambda: two_bus, lambda m: None, leader_bus=True) == "1"
    leader_stuck = _res(**{"0": (260, 0, 100), "1": (260, 0, 100)})   # 主臂停在受控模式
    with pytest.raises(HardwareError, match="主臂可能停在受控模式"):
        can_detect.resolve_follower_channel("agx_cando", "1", lambda: leader_stuck, lambda m: None, leader_bus=True)
    # 真硬件路径 (scanner=None): leader_bus 时不能调快速核对 (缓存的通道号可能已经换成受控模式的主臂)
    monkeypatch.setattr(can_detect, "quick_follower_check", lambda *a, **k: (_ for _ in ()).throw(AssertionError("快速核对")))
    monkeypatch.setattr(can_detect, "scan", lambda iface: two_bus)
    monkeypatch.setattr(can_detect, "_save_cache", lambda *a: None)
    assert can_detect.resolve_follower_channel("agx_cando", "auto", None, lambda m: None, leader_bus=True) == "1"

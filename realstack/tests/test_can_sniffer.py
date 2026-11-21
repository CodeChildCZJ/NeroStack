"""CAN 被动嗅探器 + NERO 主臂驱动测试 (假总线 / python-can virtual, 不需要真机)。

对标: legacy_ref/can_streamer.py (= data_pipeline/core/can_streamer.py @ 3f3693e) 的 _decode_* 与 CanStreamer。
差异: 新解码输出 SI (rad / m), 本测试换回 deg / mm 后与旧函数逐值比对; 状态机测试用 FakeClock +
     poll_once 同步驱动, 只有 test_sniffer_on_virtual_bus 起真线程 (python-can virtual 总线)。
"""
import math
import struct
import time
from types import SimpleNamespace as NS

import can
import numpy as np
import pytest

from realstack.config.schema import HardwareCfg, LeaderCfg
from realstack.core.clock import FakeClock, MonotonicClock
from realstack.core.errors import HardwareError, HardwareReadError
from realstack.hw.base import LeaderArm, leader_registry
from realstack.hw.nero import can_sniffer as cs
from realstack.hw.nero.can_sniffer import (CanSniffer, NeroLeaderArm, bus_from_sdk, bus_standalone,
                                           decode_follower_0x25x, decode_gripper_0x159,
                                           decode_leader_pair, decode_leader_single)
from realstack.tests.legacy_ref import can_streamer as legacy

RAD2DEG = 57.295779513082323
I32 = (0, 1, -1, 123456, -123456, 2**31 - 1, -(2**31), 90_000, -179_999)


def _be(v: int) -> bytes:
    return struct.pack(">i", v)


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 合成帧: 每个 ID 的正/负/边界值 + 短帧 + 符号位
# ---------------------------------------------------------------------------
def _frames():
    out = []
    for aid in (0x155, 0x156, 0x157):
        for a, b in ((I32[i], I32[-1 - i]) for i in range(len(I32))):
            out.append((aid, _be(a) + _be(b)))
        out += [(aid, b""), (aid, _be(5) + b"\x00\x00\x00"), (aid, b"\x80\x00\x00\x00" * 2)]  # 短帧 / 符号位
        out.append((aid, _be(1000) + _be(-2000) + b"\xaa"))  # 超长: 只看前 8 字节
    for v in I32:
        out.append((0x170, _be(v) + b"\x00" * 4))
        out.append((0x170, _be(v)))                            # 正好 4 字节
    out += [(0x170, b""), (0x170, b"\x01\x02\x03")]
    for raw in (0, 1, 50_000, 0x7FFFFF, 0x800000, 0xFFFFFF):
        out.append((0x159, bytes([0xEE]) + raw.to_bytes(3, "big")))          # byte0 不参与
        out.append((0x159, bytes([0x00]) + raw.to_bytes(3, "big") + b"\x11" * 4))
    out += [(0x159, b""), (0x159, b"\x00\x01\x02")]                        # 短帧 → 旧 -1 / 新 None
    for i in range(7):
        aid = 0x251 + i
        for v in I32:
            out.append((aid, _be(~v) + _be(v)))                # byte 0-3 不参与
        out += [(aid, b""), (aid, b"\x00" * 7), (aid, b"\x00" * 4 + b"\xff\xff\xff\xfe")]
    return out


ALL_SYNTHETIC_FRAMES = _frames()


def _legacy_decode(aid, data):
    deg, seen = [None] * 7, [0.0] * 7
    if aid == 0x155:
        legacy._decode_joints_pair(data, 0, 1, deg, seen, 1.0)
        return ("pair", deg[0], deg[1]) if seen[0] else ("pair", None)
    if aid in (0x156, 0x157):
        a = 2 if aid == 0x156 else 4
        legacy._decode_joints_pair(data, a, a + 1, deg, seen, 1.0)
        return ("pair", deg[a], deg[a + 1]) if seen[a] else ("pair", None)
    if aid == 0x170:
        legacy._decode_joint_single(data, 6, deg, seen, 1.0)
        return ("single", deg[6]) if seen[6] else ("single", None)
    if aid == 0x159:
        return ("grip", legacy._decode_gripper_0x159(data))
    return ("follower", legacy._decode_follower_joint_0x25X(data))


@pytest.mark.parametrize("frame", ALL_SYNTHETIC_FRAMES,
                         ids=[f"{a:#x}-{d.hex() or 'empty'}" for a, d in ALL_SYNTHETIC_FRAMES])
def test_decode_matches_legacy(frame):
    aid, data = frame
    kind, *ref = _legacy_decode(aid, data)
    if kind == "pair":
        new = decode_leader_pair(data)
        if ref == [None]:
            assert new is None
        else:
            assert new is not None
            assert _close(math.degrees(new[0]), ref[0]) and _close(math.degrees(new[1]), ref[1])
    elif kind == "single":
        new = decode_leader_single(data)
        assert (new is None) if ref == [None] else _close(math.degrees(new), ref[0])
    elif kind == "grip":
        new = decode_gripper_0x159(data)
        if ref[0] == -1.0:
            assert new is None and len(data) < 4
        else:
            assert _close(new * 1000.0, ref[0])
    else:
        new = decode_follower_0x25x(data)
        if ref[0] is None:
            assert new is None
        else:
            assert new * RAD2DEG == ref[0]   # 同一运算顺序 → 逐位相等
            assert _close(new * RAD2DEG, ref[0])


def test_synthetic_frames_cover_every_id():
    ids = {a for a, _ in ALL_SYNTHETIC_FRAMES}
    assert ids == {0x155, 0x156, 0x157, 0x170, 0x159} | {0x251 + i for i in range(7)}


# ---------------------------------------------------------------------------
# 假总线 (recv(timeout) 桩)
# ---------------------------------------------------------------------------
class FakeBus:
    def __init__(self, msgs=(), clock=None, dt=0.0):
        self.msgs = list(msgs)
        self.shutdown_calls = 0
        self.clock, self.dt = clock, dt

    def push(self, *msgs):
        self.msgs.extend(msgs)

    def recv(self, timeout=None):
        if self.clock is not None and self.dt:
            self.clock.advance(self.dt)
        return self.msgs.pop(0) if self.msgs else None

    def shutdown(self):
        self.shutdown_calls += 1


def _msg(aid, data, err=False):
    return can.Message(arbitration_id=aid, data=data, is_extended_id=False, is_error_frame=err)


LEADER_MDEG = [10_000, -20_000, 30_500, -45_250, 90_000, -1, 179_999]   # J1..J7 millideg
FOLLOWER_MRAD = [100, -200, 1571, -3141, 5, -6, 700]                     # J1..J7 mrad
GRIP_RAW = 42_123                                                        # µm → 42.123 mm


def _leader_msgs(mdeg=LEADER_MDEG, grip=GRIP_RAW):
    return [_msg(0x155, _be(mdeg[0]) + _be(mdeg[1])), _msg(0x156, _be(mdeg[2]) + _be(mdeg[3])),
            _msg(0x157, _be(mdeg[4]) + _be(mdeg[5])), _msg(0x170, _be(mdeg[6]) + b"\x00" * 4),
            _msg(0x159, b"\x00" + grip.to_bytes(3, "big") + b"\x00" * 4)]


def _follower_msgs(mrad=FOLLOWER_MRAD):
    return [_msg(0x251 + i, _be(0) + _be(v)) for i, v in enumerate(mrad)]


def _drain(sn, n=None):
    k = 0
    while sn.poll_once(0.0) and (n is None or k < n):
        k += 1


def test_sniffer_state_and_legacy_parity():
    clock = FakeClock(100.0)
    msgs = _leader_msgs() + _follower_msgs() + [_msg(0x123, b"\x01"), _msg(0x155, b"", err=True)]
    bus = FakeBus(msgs)
    sn = CanSniffer(lambda: bus, clock)
    assert sn.leader() is None and sn.follower() is None
    _drain(sn)
    ld, fw = sn.leader(), sn.follower()
    np.testing.assert_allclose(np.degrees(ld.value.q), np.array(LEADER_MDEG) * 0.001, atol=1e-9)
    assert ld.value.gripper == pytest.approx(GRIP_RAW / 1e6, abs=1e-12)
    np.testing.assert_allclose(fw.value.q, np.array(FOLLOWER_MRAD) * 0.001, atol=1e-12)
    assert fw.value.gripper is None
    assert ld.t_capture == 100.0 and fw.t_capture == 100.0

    # 同一帧序列喂旧 CanStreamer (主线程直接跑 _loop, 总线耗尽即停), 比快照
    old = legacy.CanStreamer(None)

    class _LegacyBus(FakeBus):
        def recv(self, timeout=None):
            if not self.msgs:
                old._stop.set()
                return None
            return self.msgs.pop(0)

    old.bus = _LegacyBus(msgs)
    old._loop()
    ol, of = old.leader_snapshot(), old.follower_snapshot()
    np.testing.assert_allclose(np.degrees(ld.value.q), ol.joints_deg, atol=1e-9)
    assert ld.value.gripper * 1000 == pytest.approx(ol.gripper_mm, abs=1e-9)
    np.testing.assert_allclose(fw.value.q * RAD2DEG, of.joints_deg, atol=1e-9)
    h = sn.health()
    assert h["frame_count"] == old.frame_count == 13          # 错误帧不计, 未识别 ID 计
    assert h["follower_frame_count"] == of.frame_count == 7


def test_leader_none_until_every_joint_seen():
    clock = FakeClock()
    bus = FakeBus(_leader_msgs()[:3])   # 缺 0x170 (J7)
    sn = CanSniffer(lambda: bus, clock)
    _drain(sn)
    assert sn.leader() is None
    assert sn.age("leader") == math.inf
    bus.push(_follower_msgs()[0])
    _drain(sn)
    assert sn.follower() is None        # 只见过 J1


def test_short_frames_do_not_refresh_freshness():
    clock = FakeClock()
    bus = FakeBus(_leader_msgs())
    sn = CanSniffer(lambda: bus, clock)
    _drain(sn)
    clock.advance(1.0)
    bus.push(_msg(0x155, b"\x00\x01"), _msg(0x159, b"\x00"), _msg(0x170, b""))
    _drain(sn)
    assert sn.age("leader") == pytest.approx(1.0)
    assert sn.age("leader_gripper") == pytest.approx(1.0)
    assert sn.leader().value.gripper == pytest.approx(GRIP_RAW / 1e6)   # 不被短帧改成 -1/None


def test_health_keys_match_legacy():
    clock = FakeClock(10.0)
    bus = FakeBus(_leader_msgs() + _follower_msgs())
    sn = CanSniffer(lambda: bus, clock)
    old = legacy.CanStreamer(FakeBus())
    old.start()
    try:
        legacy_keys = set(old.health())
    finally:
        old.stop()
    sn.mark_started()
    _drain(sn)
    clock.advance(0.2)
    h = sn.health()
    assert set(h) == legacy_keys
    assert h["leader_joints_age_ms"] == pytest.approx(200.0)
    assert h["leader_joints_alive"] and h["follower_joints_alive"] and not h["disconnected"]
    clock.advance(5.1)
    h = sn.health()
    assert h["disconnected"] and not h["leader_joints_alive"]
    assert h["uptime_s"] == pytest.approx(5.3)


def test_health_before_any_frame():
    clock = FakeClock(3.0)
    sn = CanSniffer(lambda: FakeBus(), clock, disconnect_age_s=1.0)
    sn.mark_started()
    h = sn.health()
    assert h["leader_joints_age_ms"] == -1 and h["follower_joints_age_ms"] == -1
    assert not h["leader_joints_alive"] and not h["disconnected"]
    clock.advance(1.5)
    assert sn.health()["disconnected"]


def test_age_unknown_name_raises():
    sn = CanSniffer(lambda: FakeBus(), FakeClock())
    with pytest.raises(ValueError):
        sn.age("bogus")


# ---------------------------------------------------------------------------
# NeroLeaderArm: 陈旧 / 从未有 → HardwareReadError (Review Focus 2)
# ---------------------------------------------------------------------------
def test_leader_stale_raises():
    clock = FakeClock()
    bus = FakeBus(_leader_msgs())
    sn = CanSniffer(lambda: bus, clock)
    arm = NeroLeaderArm(sn, stale_s=0.1)
    assert isinstance(arm, LeaderArm)
    with pytest.raises(HardwareReadError, match="从未"):
        arm.read()
    _drain(sn)
    clock.advance(0.05)
    r = arm.read()
    np.testing.assert_allclose(np.degrees(r.value.q), np.array(LEADER_MDEG) * 0.001, atol=1e-9)
    clock.advance(0.15)                 # 主臂帧停 0.2 s
    with pytest.raises(HardwareReadError, match="陈旧"):
        arm.read()
    bus.push(*_leader_msgs())           # 恢复后又能读
    _drain(sn)
    arm.read()


def test_leader_stale_when_only_gripper_stops():
    clock = FakeClock()
    bus = FakeBus(_leader_msgs())
    sn = CanSniffer(lambda: bus, clock)
    arm = NeroLeaderArm(sn, stale_s=0.1)
    _drain(sn)
    clock.advance(0.2)
    bus.push(*_leader_msgs()[:4])       # 关节继续, 夹爪帧停
    _drain(sn)
    with pytest.raises(HardwareReadError, match="夹爪"):
        arm.read()


def test_leader_never_got_gripper_raises():
    clock = FakeClock()
    bus = FakeBus(_leader_msgs()[:4])
    sn = CanSniffer(lambda: bus, clock)
    _drain(sn)
    with pytest.raises(HardwareReadError, match="夹爪"):
        NeroLeaderArm(sn).read()


def test_leader_arm_rejects_bad_stale():
    sn = CanSniffer(lambda: FakeBus(), FakeClock())
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            NeroLeaderArm(sn, stale_s=bad)


def test_leader_registry():
    sn = CanSniffer(lambda: FakeBus(), FakeClock())
    arm = leader_registry.create("nero_can", sniffer=sn, stale_s=0.2)
    assert isinstance(arm, NeroLeaderArm) and arm.stale_s == 0.2


# ---------------------------------------------------------------------------
# 线程 / 总线所有权 (Review Focus 1)
# ---------------------------------------------------------------------------
def test_stop_does_not_shutdown_bus():
    bus = FakeBus()
    sn = CanSniffer(lambda: bus, MonotonicClock())
    sn.start()
    assert sn.reader_alive()
    sn.stop()
    assert not sn.reader_alive()
    assert bus.shutdown_calls == 0
    sn.stop()                           # 幂等
    assert bus.shutdown_calls == 0


def test_owned_bus_is_closed_on_stop():
    bus = FakeBus()
    sn = CanSniffer(lambda: bus, MonotonicClock(), owns_bus=True)
    sn.start()
    sn.stop()
    assert bus.shutdown_calls == 1
    sn.stop()
    assert bus.shutdown_calls == 1


def test_owned_bus_closed_even_if_never_started():
    bus = FakeBus()
    sn = CanSniffer(lambda: bus, FakeClock(), owns_bus=True)
    sn.poll_once(0.0)                   # 已取得 bus
    sn.stop()
    assert bus.shutdown_calls == 1


def test_bus_provider_called_once_and_lazily():
    calls = []
    bus = FakeBus()
    sn = CanSniffer(lambda: calls.append(1) or bus, FakeClock())
    assert calls == []
    sn.poll_once(0.0)
    sn.poll_once(0.0)
    assert calls == [1]


def test_start_is_idempotent():
    sn = CanSniffer(lambda: FakeBus(), MonotonicClock())
    sn.start()
    try:
        t = sn._thread
        sn.start()
        assert sn._thread is t and sn.reader_alive()
    finally:
        sn.stop()


def test_reader_survives_recv_exception():
    class Flaky(FakeBus):
        def __init__(self):
            super().__init__()
            self.n = 0

        def recv(self, timeout=None):
            self.n += 1
            if self.n == 1:
                raise can.CanOperationError("usb hiccup")
            return super().recv(timeout)

    bus = Flaky()
    sn = CanSniffer(lambda: bus, FakeClock())
    assert sn.poll_once(0.0) is False
    assert "usb hiccup" in (sn.last_error() or "")
    bus.push(*_leader_msgs())
    _drain(sn)
    assert sn.leader() is not None


def test_sniffer_on_virtual_bus():
    """唯一真线程冒烟: python-can virtual 总线, 另一端发主/从帧。"""
    chan = f"realstack_sniff_{id(object())}"
    rx = can.Bus(interface="virtual", channel=chan)
    tx = can.Bus(interface="virtual", channel=chan)
    sn = CanSniffer(lambda: rx, MonotonicClock())
    try:
        sn.start()
        for m in _leader_msgs() + _follower_msgs():
            tx.send(m)
        deadline = time.monotonic() + 3.0
        while (sn.leader() is None or sn.follower() is None) and time.monotonic() < deadline:
            time.sleep(0.01)
        ld, fw = sn.leader(), sn.follower()
        assert ld is not None and fw is not None
        np.testing.assert_allclose(np.degrees(ld.value.q), np.array(LEADER_MDEG) * 0.001, atol=1e-9)
        np.testing.assert_allclose(fw.value.q, np.array(FOLLOWER_MRAD) * 0.001, atol=1e-12)
        assert ld.value.gripper == pytest.approx(GRIP_RAW / 1e6)
        old = legacy.CanStreamer(FakeBus())
        old.start()
        old.stop()
        assert set(sn.health()) == set(old.health())
        assert NeroLeaderArm(sn, stale_s=1.0).read().value.q.shape == (7,)
    finally:
        sn.stop()
        tx.shutdown()
        rx.shutdown()   # 非 sniffer 所有, 由本测试关


# ---------------------------------------------------------------------------
# 总线来源
# ---------------------------------------------------------------------------
class FakeCtx:
    """仿 pyAgxArm DriverContext 的帧分发面 (driver_context.py:114-119): 回调表 + 逐个调用, 异常向上抛。"""

    def __init__(self, comm=None):
        self._parser_packet_fun_list = []
        self.comm = comm
        self.calls = []

    def get_comm(self):
        self.calls.append("get_comm")
        return self.comm

    def register_parser_packet_fun(self, cb):
        self._parser_packet_fun_list.append(cb)

    def _run_parser_packet_funs(self, rx_data):
        for cb in self._parser_packet_fun_list:
            cb(rx_data)


class NoRecvBus(FakeBus):
    def recv(self, timeout=None):
        raise AssertionError("嗅探器不得 recv SDK 的总线")


def _fake_sdk_arm(recv_bus):
    comm = NS(recv_bus=recv_bus, send_bus=recv_bus)
    ctx = FakeCtx(comm)
    return NS(robot=NS(_ctx=ctx)), ctx.calls


def test_bus_from_sdk_uses_existing_bus(monkeypatch):
    opened = []
    monkeypatch.setattr(can, "Bus", lambda *a, **k: opened.append(k))
    bus = FakeBus()
    arm, calls = _fake_sdk_arm(bus)
    assert bus_from_sdk(arm) is bus
    assert calls == ["get_comm"] and opened == []


def test_bus_from_sdk_not_connected():
    with pytest.raises(HardwareError):
        bus_from_sdk(NS(robot=None))
    arm, _ = _fake_sdk_arm(None)
    with pytest.raises(HardwareError):
        bus_from_sdk(arm)
    with pytest.raises(HardwareError):
        bus_from_sdk(NS(robot=NS(_ctx=NS(get_comm=lambda: None))))


def _hw(**kw):
    return HardwareCfg(cameras=[], **kw)


def test_bus_standalone_args(monkeypatch):
    import realstack.hw.nero.can_detect as cd
    seen = []
    monkeypatch.setattr(can, "Bus", lambda **k: seen.append(k) or "BUS")
    monkeypatch.setattr(cd, "resolve_leader_channel", lambda iface, ch: ch)  # 扫描另测 (test_leader_own_bus)
    assert bus_standalone(_hw(can_channel="0")) == "BUS"
    lb = dict(receive_own_messages=False, local_loopback=False)  # = pyAgxArm CanComm (agx_cando 默认 loopback 收不到)
    assert seen[-1] == dict(interface="agx_cando", channel="0", bitrate=1_000_000, **lb)  # = SDK CanComm 透传
    bus_standalone(_hw(can_interface="socketcan", can_channel="can0"))
    assert seen[-1] == dict(interface="socketcan", channel="can0", bitrate=1_000_000, **lb)


def test_bus_standalone_failure_is_hardware_error(monkeypatch):
    def boom(**k):
        raise can.CanInitializationError("no device")
    import realstack.hw.nero.can_detect as cd
    monkeypatch.setattr(can, "Bus", boom)
    monkeypatch.setattr(cd, "resolve_leader_channel", lambda iface, ch: ch)
    with pytest.raises(HardwareError, match="no device"):
        bus_standalone(_hw())


def test_make_sniffer_sources(monkeypatch):
    monkeypatch.setattr(can, "Bus", lambda **k: FakeBus())
    bus = FakeBus()
    arm, _ = _fake_sdk_arm(bus)
    s1 = cs.make_sniffer(_hw(leader=LeaderCfg(enabled=True)), FakeClock(), arm=arm)
    assert not s1.owns_bus and s1.mode == "sdk_hook"
    s1.start()
    assert arm.robot._ctx._parser_packet_fun_list == [s1._on_sdk_frame]
    s1.stop()
    assert bus.shutdown_calls == 0
    s2 = cs.make_sniffer(_hw(leader=LeaderCfg(enabled=True, source="standalone")), FakeClock())
    assert s2.owns_bus and s2.mode == "bus_reader"
    with pytest.raises(HardwareError):
        cs.make_sniffer(_hw(leader=LeaderCfg(enabled=True)), FakeClock(), arm=None)


def test_leader_cfg_defaults():
    hw = _hw()
    assert hw.leader == LeaderCfg()
    assert (hw.leader.enabled, hw.leader.stale_s, hw.leader.source) == (False, 0.1, "sdk_bus")
    with pytest.raises(Exception):
        LeaderCfg(source="usb")


# ---------------------------------------------------------------------------
# sdk_bus = 挂 SDK 帧分发器, 不 recv SDK 总线 (fix round 1)
# ---------------------------------------------------------------------------
def _hooked(clock=None):
    arm, _ = _fake_sdk_arm(NoRecvBus())
    ctx = arm.robot._ctx
    sdk_parser = []
    ctx.register_parser_packet_fun(sdk_parser.append)        # SDK 自己的解析器先注册
    sn = cs.make_sniffer(_hw(leader=LeaderCfg(enabled=True)), clock or FakeClock(5.0), arm=arm)
    return sn, ctx, sdk_parser


def test_sdk_hook_frames_reach_leader_and_follower():
    clock = FakeClock(5.0)
    sn, ctx, sdk_parser = _hooked(clock)
    sn.start()
    assert not sn._thread                                      # 不起 recv 线程
    msgs = _leader_msgs() + _follower_msgs() + [_msg(0x155, b"", err=True)]
    for m in msgs:
        ctx._run_parser_packet_funs(m)                         # NoRecvBus: 任何 recv 都会 AssertionError
    assert len(sdk_parser) == len(msgs)                        # SDK 解析器仍收到每一帧
    ld, fw = sn.leader(), sn.follower()
    np.testing.assert_allclose(np.degrees(ld.value.q), np.array(LEADER_MDEG) * 0.001, atol=1e-9)
    np.testing.assert_allclose(fw.value.q, np.array(FOLLOWER_MRAD) * 0.001, atol=1e-12)
    assert ld.t_capture == 5.0 and sn.health()["frame_count"] == 12
    assert NeroLeaderArm(sn).read().value.gripper == pytest.approx(GRIP_RAW / 1e6)
    with pytest.raises(HardwareError):
        sn.poll_once(0.0)                                      # hook 模式没有总线可读
    sn.stop()


def test_sdk_hook_never_recvs_sdk_bus():
    sn, ctx, _ = _hooked()
    sn.start()
    sn.start()                                                 # 幂等: 不重复注册
    assert ctx._parser_packet_fun_list.count(sn._on_sdk_frame) == 1
    assert sn.reader_alive()
    sn.stop()
    sn.stop()
    assert not sn.reader_alive()
    assert ctx.comm.recv_bus.shutdown_calls == 0


def test_sdk_hook_callback_exception_swallowed_and_counted(monkeypatch):
    sn, ctx, sdk_parser = _hooked()
    sn.start()

    def boom(aid, data):
        raise RuntimeError("decode boom")
    monkeypatch.setattr(sn, "feed", boom)
    ctx._run_parser_packet_funs(_leader_msgs()[0])             # 不得向 SDK 读线程抛
    ctx._run_parser_packet_funs(object())                      # 非 Message 也不抛
    assert sn.callback_errors() == 2
    assert "arbitration_id" in sn.last_error()   # 最近一次 (object()) 的错误
    assert len(sdk_parser) == 2
    sn.stop()


def test_sdk_hook_noop_and_removed_after_stop():
    sn, ctx, sdk_parser = _hooked()
    sn.start()
    cb = sn._on_sdk_frame
    sn.stop()
    assert cb not in ctx._parser_packet_fun_list               # 已摘除
    assert ctx._parser_packet_fun_list == [sdk_parser.append]  # SDK 自己的回调保留
    for m in _leader_msgs():
        cb(m)                                                  # 即便有残留引用 (旧表遍历中) 也是 no-op
    assert sn.leader() is None and sn.health()["frame_count"] == 0
    sn.start()                                                 # 可重新挂上
    assert ctx._parser_packet_fun_list.count(sn._on_sdk_frame) == 1
    sn.stop()


def test_sdk_hook_removal_does_not_skip_other_callbacks_mid_dispatch():
    """回调在分发中被摘除时, 同一轮的后续回调 (SDK 解析器) 仍被调用 (整表换新, 不原地删)。"""
    arm, _ = _fake_sdk_arm(NoRecvBus())
    ctx = arm.robot._ctx
    sn = cs.make_sniffer(_hw(leader=LeaderCfg(enabled=True)), FakeClock(), arm=arm)
    sn.start()
    after = []
    stopper = [lambda m: sn.stop()]
    ctx._parser_packet_fun_list = [stopper[0], sn._on_sdk_frame, after.append]
    ctx._run_parser_packet_funs(_leader_msgs()[0])
    assert after and sn._on_sdk_frame not in ctx._parser_packet_fun_list


def test_sdk_hook_with_real_pyagxarm_driver_context():
    """真 pyAgxArm DriverContext 的分发器签名: cb(msg) (driver_context.py:114-119)。"""
    mod = pytest.importorskip("pyAgxArm.protocols.can_protocol.drivers.core.driver_context")
    ctx = mod.DriverContext({})
    sn = CanSniffer(None, FakeClock(), ctx_provider=lambda: ctx)
    sn.start()
    for m in _leader_msgs():
        ctx._run_parser_packet_funs(m)
    assert sn.leader() is not None
    sn.stop()
    assert sn._on_sdk_frame not in ctx._parser_packet_fun_list


def test_ctx_from_sdk_errors():
    with pytest.raises(HardwareError):
        cs.ctx_from_sdk(NS(robot=None))
    with pytest.raises(HardwareError):
        cs.ctx_from_sdk(NS(robot=NS(_ctx=NS())))
    sn = cs.make_sniffer(_hw(leader=LeaderCfg(enabled=True)), FakeClock(), arm=NS(robot=None))
    with pytest.raises(HardwareError):
        sn.start()                                             # ctx 在 start 时才取


def test_sniffer_requires_exactly_one_source():
    with pytest.raises(ValueError):
        CanSniffer(None, FakeClock())
    with pytest.raises(ValueError):
        CanSniffer(lambda: FakeBus(), FakeClock(), ctx_provider=lambda: FakeCtx())
    with pytest.raises(ValueError):
        CanSniffer(None, FakeClock(), owns_bus=True, ctx_provider=lambda: FakeCtx())


def test_leader_arm_rejects_unknown_kwargs():
    sn = CanSniffer(lambda: FakeBus(), FakeClock())
    with pytest.raises(TypeError):
        leader_registry.create("nero_can", sniffer=sn, stale=0.2)


def test_leader_cfg_stale_validated():
    from pydantic import ValidationError
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            LeaderCfg(stale_s=bad)


def test_follower_decode_bit_exact_sweep():
    """从臂解码钉死 `mrad * 0.001`: 乘 R2D 后与旧代码逐位相等 (`/ 1000` 会在 ~12% 的值上差 1 ULP)。"""
    for v in range(-40_000, 40_001, 3):
        data = _be(0) + _be(v)
        assert decode_follower_0x25x(data) * RAD2DEG == legacy._decode_follower_joint_0x25X(data)

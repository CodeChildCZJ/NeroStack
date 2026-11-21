"""nero_data_ui 的 realstack 硬件后端 (Plan 3 Task 8)。

对标: 旧 HardwareManager / RecorderController 的 UI 契约 (反射比较方法 / 信号) + 旧 CanStreamer 解码 (快照数值 parity,
      P3-R1: 从臂关节逐位相等, 主臂关节 / 夹爪 atol 1e-9) + realstack/tests/test_collect_app.py 的只读假 SDK。
差异: 全部假硬件: 假 SDK (写调用一律抛并记录), SDK 帧回调注入 CAN 帧, realstack FakeCamera; 需要 QObject 的用
      pytest-qt 的 QApplication (qtbot)。
"""
from __future__ import annotations

import dataclasses
import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from nero_data_ui.controllers import backend_select
from nero_data_ui.controllers.hardware_manager import HardwareManager
from nero_data_ui.controllers.hardware_manager_realstack import (RealstackHardwareManager, FollowerSnapshot,
                                                                 FrameSnapshot, LeaderSnapshot)
from nero_data_ui.controllers.recorder_controller import RecorderController, RecState
from nero_data_ui.controllers.recorder_controller_realstack import RealstackRecorderController
from realstack.collect.base import CommittedError, EmptyEpisodeError
from realstack.hw.fake.camera import FakeCamera

DEG = math.pi / 180.0


# =========================================================================== 替身
class FakeCtx:
    """pyAgxArm DriverContext 帧分发面: 回调表 + 逐个调用 (= SDK _read_loop)。"""

    def __init__(self):
        self._parser_packet_fun_list = []

    def register_parser_packet_fun(self, cb):
        self._parser_packet_fun_list.append(cb)

    def dispatch(self, aid, data):
        for cb in list(self._parser_packet_fun_list):
            cb(NS(arbitration_id=aid, data=bytes(data), is_error_frame=False))


class StrictEffector:
    def __init__(self, sdk):
        self._sdk = sdk
        self.value = 0.031

    def get_gripper_status(self):
        self._sdk.calls.append("get_gripper_status")
        return NS(msg=NS(value=self.value))

    def __getattr__(self, name):
        def forbidden(*a, **k):
            self._sdk.forbidden.append(f"effector.{name}")
            raise AssertionError(f"只读采集不得调用 effector.{name}")
        return forbidden


class StrictReadOnlySdk:
    """只放行 connect / init_effector / 读; 其余 (enable / disconnect / move_* / set_* /
    _set_leader_follower_config ...) 记录并抛。"""

    OPTIONS = NS(EFFECTOR=NS(AGX_GRIPPER="AGX"), MOTION_MODE=NS(J="J"))

    def __init__(self):
        self.calls: list[str] = []
        self.forbidden: list[str] = []
        self._ctx = FakeCtx()
        self.eff = StrictEffector(self)
        self._effector_kind = None   # = pyAgxArm 实例属性 (arm_driver_abstract.py:51-52)
        self._effector = None

    def connect(self):
        self.calls.append("connect")

    def init_effector(self, e):
        """= pyAgxArm: 每个实例只能 init 一次, 第二次 RuntimeError (arm_driver_abstract.py:163)。"""
        self.calls.append("init_effector")
        if self._effector_kind is not None:
            raise RuntimeError(f"effector already initialized: {self._effector_kind}")
        self._effector_kind = str(e).strip().lower()
        self._effector = self.eff
        return self.eff

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def forbidden(*a, **k):
            self.forbidden.append(name)
            raise AssertionError(f"只读采集不得调用 {name}")
        return forbidden


def _i32(v):
    return int(v).to_bytes(4, "big", signed=True)


def leader_frames(mdeg, grip_um):
    return [(0x155, _i32(mdeg[0]) + _i32(mdeg[1])), (0x156, _i32(mdeg[2]) + _i32(mdeg[3])),
            (0x157, _i32(mdeg[4]) + _i32(mdeg[5])), (0x170, _i32(mdeg[6])),
            (0x159, bytes([0, (grip_um >> 16) & 0xFF, (grip_um >> 8) & 0xFF, grip_um & 0xFF]))]


def follower_frames(mrad):
    return [(0x251 + i, b"\0\0\0\0" + _i32(m)) for i, m in enumerate(mrad)]


LEADER_MDEG = [12345, -100485, 2006, 125909, 430, -4166, 95913]
GRIP_UM = 45321
FOLLOWER_MRAD = [215, -1753, 35, 2197, 8, -73, 1674]


def feed(sdk, leader_mdeg=LEADER_MDEG, grip_um=GRIP_UM, follower_mrad=FOLLOWER_MRAD):
    for aid, data in leader_frames(leader_mdeg, grip_um) + follower_frames(follower_mrad):
        sdk._ctx.dispatch(aid, data)


BGR = np.zeros((48, 64, 3), np.uint8)
BGR[..., 0] = 10   # B
BGR[..., 2] = 200  # R


def make_hm(stale_s=100.0, sdk=None, created=None):
    sdk = sdk or StrictReadOnlySdk()
    created = created if created is not None else []

    def sdk_factory(cfg, **kw):
        created.append(cfg)
        return sdk

    cams = []

    def cam_factory(name, index, clock):
        c = FakeCamera(name=name, frames=[BGR], clock=clock)
        cams.append((name, index, c))
        return c

    hm = RealstackHardwareManager(can_channel="0", cam_wrist_idx=1, cam_high_idx=0, sdk_factory=sdk_factory,
                                  camera_factory=cam_factory, stale_s=stale_s,
                                  collect_mode="firmware_linkage")   # 只读路径 (默认已是 software_teleop)
    hm.clock.sleep_until = lambda t: None   # connect_readonly 的 1 s 等首批反馈: 测试里跳过
    return hm, sdk, created, cams


# =========================================================================== 反射: 接口 ⊇ 旧类
def _public(cls):
    return {n for n in dir(cls) if not n.startswith("_")}


def _signals(cls):
    from PyQt6.QtCore import pyqtSignal
    return {n for n in dir(cls) if isinstance(getattr(cls, n, None), pyqtSignal)}


@pytest.mark.parametrize("new, old", [(RealstackHardwareManager, HardwareManager),
                                      (RealstackRecorderController, RecorderController)])
def test_public_methods_and_signals_superset_of_legacy(new, old):
    assert _public(old) - _public(new) == set()
    assert _signals(old) <= _signals(new)
    assert {"state_changed", "health_update", "error_occurred", "cam_reconnected", "can_disconnected",
            "can_reconnected"} <= _signals(RealstackHardwareManager)


def test_constructor_params_superset():
    import inspect
    for new, old in ((RealstackHardwareManager, HardwareManager),
                     (RealstackRecorderController, RecorderController)):
        po = inspect.signature(old.__init__).parameters
        pn = inspect.signature(new.__init__).parameters
        for name, p in po.items():
            assert name in pn and pn[name].default == p.default, (new, name)


def test_snapshot_dataclasses_same_fields_as_legacy():
    from data_pipeline.core.cam_streamer import FrameSnapshot as OldFrame
    from data_pipeline.core.can_streamer import FollowerSnapshot as OldF, LeaderSnapshot as OldL
    for new, old in ((LeaderSnapshot, OldL), (FollowerSnapshot, OldF), (FrameSnapshot, OldFrame)):
        assert [f.name for f in dataclasses.fields(new)] == [f.name for f in dataclasses.fields(old)]


def test_recorder_uses_legacy_recstate_enum():
    import nero_data_ui.controllers.recorder_controller_realstack as m
    assert m.RecState is RecState


# =========================================================================== backend_select
@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv(backend_select.ENV_VAR, raising=False)
    cfg = tmp_path / "config.json"
    monkeypatch.setenv("NERO_CONFIG", str(cfg))
    return cfg


def test_backend_default_is_realstack_for_source_run(clean_env):
    """11-11 czj: 源码运行无 env / 无 config 键 -> realstack (之前 legacy; 那时只改了 build_default,
    resolve_backend 仍硬写 legacy -> czj 打开的是旧后端, 双适配器下从臂不跟)。"""
    assert backend_select.resolve_backend() == "realstack"
    assert backend_select.hardware_manager_cls() is RealstackHardwareManager
    assert backend_select.recorder_controller_cls() is RealstackRecorderController
    clean_env.write_text(json.dumps({"task": "x"}), encoding="utf-8")   # 旧 config.json 无该键
    assert backend_select.hardware_manager_cls() is RealstackHardwareManager


def test_backend_env_selects_realstack(clean_env, monkeypatch):
    monkeypatch.setenv("NERO_UI_BACKEND", "realstack")
    assert backend_select.hardware_manager_cls() is RealstackHardwareManager
    assert backend_select.recorder_controller_cls() is RealstackRecorderController


def test_backend_config_and_priority(clean_env, monkeypatch):
    clean_env.write_text(json.dumps({"hardware_backend": "realstack"}), encoding="utf-8-sig")
    assert backend_select.hardware_manager_cls() is RealstackHardwareManager
    monkeypatch.setenv("NERO_UI_BACKEND", "legacy")             # 环境变量优先
    assert backend_select.hardware_manager_cls() is HardwareManager
    monkeypatch.setenv("NERO_UI_BACKEND", "bogus")              # 非法值: 跳到下一优先级 (config)
    assert backend_select.resolve_backend() == "realstack"
    clean_env.write_text("{not json", encoding="utf-8")
    monkeypatch.delenv("NERO_UI_BACKEND")
    assert backend_select.resolve_backend() == "realstack"      # 坏 config -> 源码运行默认 (11-11 起 realstack)


def test_backend_precedence_p3r5_exe_identity_beats_config(clean_env, monkeypatch):
    """ruling P3-R5: env > 冻结 exe 身份 > config.json (仅源码运行) > legacy。"""
    import sys
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\x\nero_data_collector_realstack.exe")
    assert backend_select.resolve_backend() == "realstack"
    clean_env.write_text(json.dumps({"hardware_backend": "legacy"}), encoding="utf-8")
    assert backend_select.resolve_backend() == "realstack"         # realstack exe 不看 config
    assert backend_select.config_applies() is False
    monkeypatch.setattr(sys, "executable", r"C:\x\nero_data_collector.exe")
    clean_env.write_text(json.dumps({"hardware_backend": "realstack"}), encoding="utf-8")
    assert backend_select.resolve_backend() == "legacy"            # 旧 exe 永远 legacy
    assert backend_select.hardware_manager_cls() is HardwareManager
    monkeypatch.setenv("NERO_UI_BACKEND", "realstack")            # 环境变量最高
    assert backend_select.resolve_backend() == "realstack"
    monkeypatch.delenv("NERO_UI_BACKEND")
    monkeypatch.setattr(sys, "frozen", False)                      # 源码运行: config 生效
    assert backend_select.resolve_backend() == "realstack" and backend_select.config_applies() is True


def test_app_state_persists_backend_only_when_set(tmp_path, qtbot):
    from nero_data_ui.app.state import AppState
    p = tmp_path / "c.json"
    s = AppState(p)
    s.save()
    assert "hardware_backend" not in json.loads(p.read_text(encoding="utf-8"))   # 默认不写 (旧文件不变)
    s.hardware_backend = "realstack"
    s.save()
    s2 = AppState(p)
    s2.load()
    assert s2.hardware_backend == "realstack"
    assert backend_select.config_backend(p) == "realstack"


def test_main_window_builds_through_backend_select():
    src = (Path(__file__).resolve().parents[1] / "app" / "main_window.py").read_text(encoding="utf-8")
    assert "hardware_manager_cls()(" in src and "recorder_controller_cls()(" in src
    assert "self.hw = HardwareManager(" not in src and "self.recorder = RecorderController(" not in src


# =========================================================================== 硬件管理器
def test_connect_readonly_snapshots_and_no_write_calls(qtbot):
    from data_pipeline.core import can_streamer as old
    hm, sdk, created, cams = make_hm()
    assert hm.connect() is True and hm.is_connected() and hm._state == "connected" and hm.state == "connected"
    assert sdk.calls[:2] == ["connect", "init_effector"]
    assert len(sdk._ctx._parser_packet_fun_list) == 1                  # 嗅探器挂 SDK 帧回调 (不 recv)
    assert {(n, i) for n, i, _ in cams} == {("high", 0), ("wrist", 1)}
    assert hm.get_leader_snapshot() is None and hm.get_follower_snapshot() is None   # 还没收齐 7 轴
    feed(sdk)

    L = hm.get_leader_snapshot()
    F = hm.get_follower_snapshot()
    assert isinstance(L, LeaderSnapshot) and isinstance(F, FollowerSnapshot)
    # 旧解码 (CanStreamer 代码, deg / mm)
    old_l, seen = [0.0] * 7, [0.0] * 7
    for aid, data in leader_frames(LEADER_MDEG, GRIP_UM):
        if aid in (0x155, 0x156, 0x157):
            j = {0x155: (0, 1), 0x156: (2, 3), 0x157: (4, 5)}[aid]
            old._decode_joints_pair(data, j[0], j[1], old_l, seen, 1.0)
        elif aid == 0x170:
            old._decode_joint_single(data, 6, old_l, seen, 1.0)
        else:
            old_g = old._decode_gripper_0x159(data)
    old_f = [old._decode_follower_joint_0x25X(d) for _, d in follower_frames(FOLLOWER_MRAD)]
    np.testing.assert_allclose(L.joints_deg, old_l, rtol=0, atol=1e-9)    # P3-R1
    assert abs(L.gripper_mm - old_g) <= 1e-9
    assert F.joints_deg == old_f                                           # 从臂逐位相等
    assert all(isinstance(x, float) for x in L.joints_deg + F.joints_deg)
    assert L.joints_ts > 0 and L.gripper_ts > 0 and abs(L.joints_ts - time.monotonic()) < 5.0  # monotonic 基
    assert hm.get_follower_gripper_mm() == pytest.approx(31.0, abs=1e-9)

    ws = hm.get_cam_wrist_snapshot()
    assert isinstance(ws, FrameSnapshot) and np.array_equal(ws.rgb, BGR) and ws.frame_idx >= 1   # BGR (= 旧)
    h = hm.can.health()
    assert {"frame_count", "leader_joints_alive", "follower_joints_alive", "follower_frame_count"} <= set(h)
    ch = hm.cam_wrist.health()
    assert {"name", "fps_actual", "frame_count", "drop_count", "frame_age_ms", "frame_idx", "disconnected",
            "reconnect_attempts", "reconnect_success_count"} <= set(ch)

    hm.disconnect()
    assert not hm.is_connected() and hm.can is None and hm.cam_wrist is None
    assert sdk._ctx._parser_packet_fun_list == []                       # 先摘回调
    assert all(not c._opened for _, _, c in cams)
    assert sdk.forbidden == []                                           # 无 enable / disconnect / 写调用
    assert hm.get_leader_snapshot() is None and hm.get_follower_gripper_mm() is None


def test_reconnect_rebuilds_sniffer_reuses_sdk_never_disconnects(qtbot):
    hm, sdk, created, cams = make_hm()
    assert hm.connect()
    s1 = hm.can
    assert hm.reconnect() is True
    assert hm.can is not s1                                     # 嗅探器重建 (_ctx 缓存)
    assert len(created) == 1                                    # SDK robot 只建一次, 复用 (不对同一设备开第二个)
    assert sdk.calls.count("connect") == 2                      # robot.connect() 幂等, 再调一次
    assert len(sdk._ctx._parser_packet_fun_list) == 1           # 旧回调已摘, 只剩新嗅探器
    feed(sdk)
    assert hm.get_leader_snapshot() is not None
    assert len(cams) == 4 and not cams[0][2]._opened           # 相机实例重建, 旧的已关
    hm.disconnect()
    assert sdk.forbidden == []


def test_connect_failure_releases_and_reports(qtbot):
    hm, sdk, created, _ = make_hm()

    def bad_cam(name, index, clock):
        raise RuntimeError("cam boom")
    hm._camera_factory = bad_cam
    errs = []
    hm.error_occurred.connect(lambda c, d: errs.append(c))
    assert hm.connect() is False
    assert hm._state == "error" and "connect_failed" in errs
    assert sdk.forbidden == []
    hm._camera_factory = lambda n, i, c: FakeCamera(name=n, frames=[BGR], clock=c)
    assert hm.connect() is True                                 # CAN key 已释放, 可重连; 复用同一 robot
    assert len(created) == 1
    hm.disconnect()


def test_follower_state_stale_and_can_watchdog(qtbot):
    hm, sdk, _, _ = make_hm(stale_s=0.05)
    assert hm.connect()
    from realstack.core.errors import HardwareReadError
    with pytest.raises(HardwareReadError):
        hm.read_follower_state()
    feed(sdk)
    st = hm.read_follower_state()
    np.testing.assert_array_equal(st.q, np.asarray(FOLLOWER_MRAD) * 0.001)
    assert st.gripper == pytest.approx(0.031)
    time.sleep(0.08)
    with pytest.raises(HardwareReadError):
        hm.read_follower_state()                                 # 从臂陈旧 → 读不到 (旧代码不查)
    events = []
    hm.can_disconnected.connect(lambda: events.append("down"))
    hm.can_reconnected.connect(lambda: events.append("up"))
    hm.can.disconnect_age_s = 0.01
    time.sleep(0.03)
    hm._tick_can_detect()
    hm._tick_can_detect()                                         # 边沿触发, 不重复
    feed(sdk)
    hm._tick_can_detect()
    assert events == ["down", "up"]
    hm.disconnect()


# =========================================================================== 录制控制器
class MemWriter:
    """EpisodeWriter 协议的内存实现; 可注入 end() 的异常。"""

    def __init__(self):
        self.frames, self.episodes, self.begun = [], [], []
        self.fail_next: Exception | None = None
        self.next_idx = 0
        self.finalized = 0
        self.closed = False

    def begin(self, meta):
        self.frames = []
        self.begun.append(dict(meta))

    def add(self, frame):
        self.frames.append(frame)

    def end(self, outcome, extra=None):
        if self.fail_next is not None:
            e, self.fail_next = self.fail_next, None
            if isinstance(e, CommittedError):
                self.episodes.append(self.frames)
                self.frames = []
                self.next_idx += 1
            raise e
        if not self.frames:
            raise EmptyEpisodeError("empty")
        self.episodes.append(self.frames)
        self.frames = []
        self.next_idx += 1
        return Path(f"ep{self.next_idx - 1}")

    def discard(self):
        self.frames = []

    def finalize(self):
        self.finalized += 1
        return {"episodes": len(self.episodes), "stats_path": "", "wrote": True}

    def close(self):
        self.closed = True


class _Feeder:
    """后台线程持续发 CAN 帧 (模拟 SDK 读线程调回调)。"""

    def __init__(self, sdk, leader_mdeg=LEADER_MDEG):
        self.sdk = sdk
        self.leader_mdeg = list(leader_mdeg)
        self._stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self._stop.is_set():
            feed(self.sdk, self.leader_mdeg)
            time.sleep(0.005)

    def stop(self):
        self._stop.set()
        self.t.join(1.0)


@pytest.fixture
def rig(qtbot, tmp_path):
    hm, sdk, _, _ = make_hm(stale_s=0.5)
    assert hm.connect()
    feeder = _Feeder(sdk)
    w = MemWriter()
    rc = RealstackRecorderController(hm, tmp_path, "task", 30, writer_factory=lambda d, t, f: w)
    main = threading.current_thread()
    off_main = []
    for name in ("state_changed", "frame_count_changed", "actual_fps_changed", "episode_saved", "save_failed",
                 "auto_paused", "low_fps_warning", "cannot_start_in_failed_state"):
        getattr(rc, name).connect(lambda *a, _n=name: off_main.append(_n) if threading.current_thread() is not main
                                  else None)
    yield NS(hm=hm, sdk=sdk, rc=rc, w=w, feeder=feeder, off_main=off_main, qtbot=qtbot)
    feeder.stop()
    if rc.state() != RecState.IDLE:
        rc.discard()
    hm.disconnect()
    assert off_main == [], f"信号不在主线程 emit: {off_main}"
    assert sdk.forbidden == []


def _record(r, n_frames=5):
    r.rc.start_or_resume()
    assert r.rc.state() == RecState.RECORDING
    r.qtbot.waitUntil(lambda: r.rc.frame_count() >= n_frames, timeout=3000)


def test_record_save_episode_through_realstack(rig):
    r = rig
    counts = []
    r.rc.frame_count_changed.connect(counts.append)
    _record(r)
    r.qtbot.waitUntil(lambda: any(c > 0 for c in counts), timeout=1000)   # 主线程 10 Hz 轮询 emit
    with r.qtbot.waitSignal(r.rc.episode_saved, timeout=3000) as blk:
        r.rc.save()
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.IDLE, timeout=2000)
    assert blk.args == ["ep0", 0]
    assert len(r.w.episodes) == 1 and len(r.w.episodes[0]) >= 5
    f0 = r.w.episodes[0][0]
    np.testing.assert_array_equal(f0.follower.q, np.asarray(FOLLOWER_MRAD) * 0.001)
    assert f0.follower.gripper == pytest.approx(0.031)                # state 夹爪 = 从臂实测 (copycat 修复)
    assert f0.leader.gripper == pytest.approx(GRIP_UM / 1e6)          # action 夹爪 = 主臂
    assert r.w.begun[0]["collect_mode"] == "firmware_linkage" and r.w.begun[0]["action_label"] == "leader_raw"
    assert r.rc.frame_count() == 0 and r.rc.last_save_ts() > 0


def test_pause_resume_and_zero_frame_save_is_noop(rig):
    r = rig
    _record(r, 3)
    r.rc.pause()
    assert r.rc.state() == RecState.PAUSED
    n = r.rc.frame_count()
    time.sleep(0.1)
    assert r.rc.frame_count() == n                                    # 暂停后不再录
    r.rc.start_or_resume()
    r.qtbot.waitUntil(lambda: r.rc.frame_count() > n, timeout=2000)
    r.rc.discard()
    assert r.rc.state() == RecState.IDLE and r.w.frames == []
    r.rc.save()                                                       # IDLE / 0 帧: no-op (= 旧)
    assert r.rc.state() == RecState.IDLE


def test_save_failure_then_retry(rig):
    r = rig
    _record(r, 3)
    r.w.fail_next = RuntimeError("disk full")
    with r.qtbot.waitSignal(r.rc.save_failed, timeout=3000) as blk:
        r.rc.save()
    assert "disk full" in blk.args[0]
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.SAVE_FAILED, timeout=2000)
    starts = []
    r.rc.cannot_start_in_failed_state.connect(lambda: starts.append(1))
    r.rc.start_or_resume()
    assert starts == [1] and r.rc.state() == RecState.SAVE_FAILED
    with r.qtbot.waitSignal(r.rc.episode_saved, timeout=3000):
        r.rc.save()                                                   # 重试成功 (写盘器保留了本 episode)
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.IDLE, timeout=2000)
    assert len(r.w.episodes) == 1


def test_save_empty_episode_returns_idle_with_message(rig):
    r = rig
    _record(r, 3)
    r.w.fail_next = RuntimeError("x")
    with r.qtbot.waitSignal(r.rc.save_failed, timeout=3000):
        r.rc.save()
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.SAVE_FAILED, timeout=2000)
    r.w.frames = []                                                   # 写盘器没保留 → 重试时 EmptyEpisodeError
    with r.qtbot.waitSignal(r.rc.save_failed, timeout=3000) as blk:
        r.rc.save()
    assert "没有可保存的帧" in blk.args[0]
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.IDLE, timeout=2000)


def test_committed_error_counts_as_saved(rig):
    r = rig
    _record(r, 3)
    r.w.fail_next = CommittedError("D:/ds/ep0.parquet", "sidecar io")
    msgs, saved, fails = [], [], []
    r.rc.info_message.connect(lambda t, m: msgs.append((t, m)))
    r.rc.save_failed.connect(fails.append)
    r.rc.episode_saved.connect(lambda p, i: saved.append((p, i)))
    r.rc.save()
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.IDLE and bool(msgs), timeout=3000)
    assert saved and saved[0][1] == 0 and Path(saved[0][0]) == Path("D:/ds/ep0.parquet")
    assert "已保存" in msgs[0][0] and "不要重录" in msgs[0][1] and "侧车" in msgs[0][1]
    assert fails == []                                                # 不走"录制操作失败"
    assert len(r.w.episodes) == 1


def test_linkage_divergence_auto_pauses(rig):
    r = rig
    _record(r, 3)
    reasons = []
    r.rc.auto_paused.connect(reasons.append)
    r.feeder.leader_mdeg = [m + 40000 for m in LEADER_MDEG]           # 主臂偏 40°, 从臂不跟
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.PAUSED, timeout=3000)
    assert reasons and "linkage_diverged" in reasons[0]
    # 事件在暂停请求之后才进队列, 下一次主线程轮询才排空
    r.qtbot.waitUntil(lambda: any(ev.kind == "linkage_diverged" for ev in r.rc.events), timeout=1000)
    assert r.rc._rec.skip_counts.get("linkage_diverged", 0) >= 1


def test_record_skips_when_hardware_disconnected(rig):
    r = rig
    _record(r, 3)
    r.feeder.stop()
    r.hm.disconnect()                                                  # 代理读 → 跳过, 线程不死
    time.sleep(0.15)
    n = r.rc.frame_count()
    time.sleep(0.1)
    assert r.rc.frame_count() == n and r.rc._rec.skip_counts.get("wrist_missing", 0) >= 1
    assert r.hm.connect()                                              # 重连后代理读新实例, 继续录
    r.feeder = _Feeder(r.sdk)
    r.qtbot.waitUntil(lambda: r.rc.frame_count() > n, timeout=3000)


def test_finalize_and_set_dataset(rig, tmp_path):
    r = rig
    _record(r, 3)
    with r.qtbot.waitSignal(r.rc.episode_saved, timeout=3000):
        r.rc.save()
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.IDLE, timeout=2000)
    r.w.ds = NS(meta=NS(total_episodes=1))
    assert r.rc.saved_episode_count() == 1
    with r.qtbot.waitSignal(r.rc.finalize_succeeded, timeout=3000) as blk:
        r.rc.finalize_dataset()
    assert blk.args[0]["wrote"] is True
    r.qtbot.waitUntil(lambda: not r.rc.is_finalizing(), timeout=2000)
    r.rc.set_dataset(tmp_path / "other", "t2")
    assert r.w.closed and r.rc._recorder is None and r.rc.task == "t2"


def test_requires_realstack_hardware_manager(qtbot, tmp_path):
    rc = RealstackRecorderController(None, tmp_path, "t", 30, writer_factory=lambda d, t, f: MemWriter())
    msgs = []
    rc.save_failed.connect(msgs.append)
    rc.start_or_resume()
    assert rc.state() == RecState.SAVE_FAILED and "RealstackHardwareManager" in msgs[0]
    rc.discard()
    assert rc.state() == RecState.IDLE


def test_real_lerobot_writer_episode(qtbot, tmp_path):
    """真 LeRobotWriter 端到端: parquet 里 state 夹爪 = 从臂实测 mm, action 夹爪 = 主臂 mm。"""
    pytest.importorskip("lerobot")
    import pandas as pd
    hm, sdk, _, _ = make_hm(stale_s=0.5)

    def cam_factory(name, index, clock):
        return FakeCamera(name=name, frames=[np.full((480, 640, 3), 90 if name == "high" else 30, np.uint8)],
                          clock=clock)
    hm._camera_factory = cam_factory
    assert hm.connect()
    feeder = _Feeder(sdk)
    ds = tmp_path / "ds_rs"
    rc = RealstackRecorderController(hm, None, "pick", 30)
    rc.set_dataset(ds, "pick")
    try:
        rc.start_or_resume()
        qtbot.waitUntil(lambda: rc.frame_count() >= 6, timeout=5000)
        with qtbot.waitSignal(rc.episode_saved, timeout=60000) as blk:
            rc.save()
        qtbot.waitUntil(lambda: rc.state() == RecState.IDLE, timeout=5000)
    finally:
        feeder.stop()
        hm.disconnect()
    assert blk.args[1] == 0 and rc.saved_episode_count() == 1
    df = pd.read_parquet(blk.args[0])
    st = np.stack(df["observation.state"].to_numpy())
    ac = np.stack(df["action"].to_numpy())
    np.testing.assert_allclose(st[:, 7], 31.0, atol=1e-4)
    np.testing.assert_allclose(ac[:, 7], GRIP_UM / 1000.0, atol=1e-4)
    np.testing.assert_allclose(ac[:, :7], np.tile(np.asarray(LEADER_MDEG) * 0.001, (len(ac), 1)), atol=1e-4)
    side = (ds / "meta" / "realstack_episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(side[0])["meta"]["collect_mode"] == "firmware_linkage"
    assert sdk.forbidden == []
    rc._dispose_recorder()


def test_settings_tab_backend_option_writes_config(qtbot, tmp_path, monkeypatch, clean_env):
    import nero_data_ui.app.state as st_mod
    from nero_data_ui.app.state import AppState
    from nero_data_ui.modules.tools import settings as settings_mod
    p = tmp_path / "ui_config.json"
    monkeypatch.setattr(st_mod, "_global_state", AppState(p))
    monkeypatch.setattr(settings_mod, "get_app_state", lambda: st_mod._global_state)
    shown = []
    monkeypatch.setattr(settings_mod.QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    monkeypatch.setattr(settings_mod.QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    tab = settings_mod.SettingsTab()
    qtbot.addWidget(tab)
    assert tab.cmb_backend.currentData() == "realstack"               # 源码运行默认 realstack (11-11)
    tab._apply()
    assert "hardware_backend" not in json.loads(p.read_text(encoding="utf-8"))   # 没改就不写
    tab.cmb_backend.setCurrentIndex(tab.cmb_backend.findData("legacy"))
    tab._apply()
    assert json.loads(p.read_text(encoding="utf-8"))["hardware_backend"] == "legacy"
    assert any("硬件后端" in s for s in shown)                         # 提示重启生效
    assert backend_select.config_backend(p) == "legacy"


# =========================================================================== fix round 1
def test_reconnect_keeps_follower_gripper_with_one_shot_init_effector(qtbot):
    """pyAgxArm init_effector 每实例只许一次: 重连 (复用同一 robot) 后从臂夹爪仍可读 (否则 copycat)。"""
    hm, sdk, created, _ = make_hm()
    assert hm.connect() and hm.get_follower_gripper_mm() == pytest.approx(31.0)
    errs = []
    hm.error_occurred.connect(lambda c, d: errs.append(c))
    for _ in range(2):
        assert hm.reconnect()
        assert hm.get_follower_gripper_mm() == pytest.approx(31.0)
        assert hm.effector is sdk.eff
    assert sdk.calls.count("init_effector") == 1 and "init_effector_failed" not in errs
    hm.disconnect()
    assert sdk.forbidden == []


def test_connect_after_partial_failure_keeps_follower_gripper(qtbot):
    hm, sdk, created, _ = make_hm()
    good = hm._camera_factory
    class BadOpen(FakeCamera):
        def open(self):
            raise RuntimeError("cam open boom")
    hm._camera_factory = lambda n, i, c: BadOpen(name=n, frames=[BGR], clock=c)
    assert hm.connect() is False                      # 臂已 connect + init_effector, 相机打开失败 → 整体回滚
    assert sdk._effector_kind is not None
    hm._camera_factory = good
    assert hm.connect() is True
    assert hm.get_follower_gripper_mm() == pytest.approx(31.0)
    feed(sdk)
    assert hm.read_follower_state().gripper == pytest.approx(0.031)
    hm.disconnect()


def test_frames_without_follower_gripper_are_refused(rig):
    r = rig
    r.sdk.eff.get_gripper_status = lambda: None       # 从臂夹爪读不到
    r.rc.start_or_resume()
    assert r.rc.state() == RecState.RECORDING
    r.qtbot.waitUntil(lambda: r.rc._rec.skip_counts.get("follower_gripper_missing", 0) >= 3, timeout=3000)
    assert r.rc.frame_count() == 0 and r.w.frames == []           # 不回退主臂夹爪
    r.qtbot.waitUntil(lambda: any(ev.kind == "follower_gripper_missing" for ev in r.rc.events), timeout=1000)
    assert sum(ev.kind == "follower_gripper_missing" for ev in r.rc.events) == 1   # 每 episode 只告警一次


def test_instant_linkage_check_refuses_start(rig):
    r = rig
    r.feeder.leader_mdeg = [m + 20000 for m in LEADER_MDEG]       # 主从差 20° > 5°
    time.sleep(0.03)
    msgs = []
    r.rc.save_failed.connect(msgs.append)
    t0 = time.monotonic()
    r.rc.start_or_resume()
    assert time.monotonic() - t0 < 0.2                             # 不阻塞
    assert r.rc.state() == RecState.IDLE and r.w.begun == []
    assert "拒绝开录" in msgs[0] and "固件主从联动是关着的" in msgs[0]
    r.feeder.leader_mdeg = list(LEADER_MDEG)
    time.sleep(0.03)
    r.rc.start_or_resume()
    assert r.rc.state() == RecState.RECORDING


def test_settings_backend_readonly_in_frozen_exe(qtbot, tmp_path, monkeypatch, clean_env):
    import sys
    import nero_data_ui.app.state as st_mod
    from nero_data_ui.app.state import AppState
    from nero_data_ui.modules.tools import settings as settings_mod
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\x\nero_data_collector_realstack.exe")
    p = tmp_path / "ui_config.json"
    st = AppState(p)
    st.hardware_backend = "legacy"
    monkeypatch.setattr(settings_mod, "get_app_state", lambda: st)
    monkeypatch.setattr(settings_mod.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(settings_mod.QMessageBox, "warning", lambda *a, **k: None)
    tab = settings_mod.SettingsTab()
    qtbot.addWidget(tab)
    assert tab.cmb_backend.currentData() == "realstack" and not tab.cmb_backend.isEnabled()
    assert "固定为 realstack" in tab.cmb_backend.toolTip() and "源码运行" in tab.cmb_backend.toolTip()
    tab.cmb_backend.setCurrentIndex(tab.cmb_backend.findData("legacy"))   # 即便被程序改了也不写
    tab._apply()
    assert json.loads(p.read_text(encoding="utf-8"))["hardware_backend"] == "legacy"   # 原值不变
    assert st.hardware_backend == "legacy"

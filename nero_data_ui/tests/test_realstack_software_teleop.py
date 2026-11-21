"""nero_data_ui realstack 后端的 software_teleop 采集模式 (2026-11-10: 主臂单独 USB-CAN, PC 经安全链转发)。

对标: realstack/tests/test_collect_app.py 的 software_teleop 用例 (_sw_factories: FakeArm / FakeGripper / FakeCamera 会话 +
      FakeLeader 主臂, _moving_cpv 让慢速对齐真的移动) —— UI 后端复用同一个 SoftwareTeleopRig, 这里测 UI 这层的接线:
      模式选择 / 持久化, connect -> 慢速对齐 -> 控制循环线程, START/SAVE/DISCARD -> EpisodeRecorder (TeleopGate +
      FollowerGripperGuard, 数据集 fps = collect.fps), HOLD / 恢复按钮, disconnect 清理, 拒绝原因给到 notice 信号。
差异: 全部假硬件 (无 SDK, 无 CAN); 需要 QObject 的用 pytest-qt (qtbot)。
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from nero_data_ui.controllers.hardware_manager_realstack import (DEFAULT_COLLECT_MODE, DEFAULT_COLLECT_PROFILE,
                                                                 KeyQueue, RealstackHardwareManager)
from nero_data_ui.controllers.recorder_controller import RecState
from nero_data_ui.controllers.recorder_controller_realstack import RealstackRecorderController
from nero_data_ui.tests.test_realstack_backend import MemWriter
from realstack.core.errors import HardwareError, HardwareReadError
from realstack.core.types import ArmState, Stamped
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.hw.session import HardwareSession

DEG = math.pi / 180.0
Q0 = np.full(7, 0.1)


# =========================================================================== 替身
class FakeLeader:
    """LeaderArm 替身 (= realstack test_collect_app.FakeLeader): q / grip 可改; fail 非空 -> HardwareReadError。"""

    def __init__(self, q, grip=0.04, clock=None):
        self.q = np.asarray(q, np.float64)
        self.grip = grip
        self.fail: str | None = None
        self.clock = clock
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.fail:
            raise HardwareReadError(self.fail)
        t = self.clock.now() if self.clock is not None else 0.0
        return Stamped(ArmState(q=self.q.copy(), gripper=self.grip, status={}), t_capture=t, t_receive=t,
                       seq=self.reads)


class FakeSniffer:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


def _moving_cpv(arm):
    """FakeArm.move_cpv 只记录; 慢速对齐需要它真的把该关节目标挪过去 (= test_collect_app._moving_cpv)。"""
    orig = arm.move_cpv

    def mv(joint, pos):
        orig(joint, pos)
        arm._step()
        arm._target = arm._target.copy()
        arm._target[joint - 1] = float(pos)
    arm.move_cpv = mv
    arm.speeds = []
    arm.set_speed_percent = arm.speeds.append


def make_teleop_hm(tmp_path, leader_offset=None, leader_grip=0.04, connect_error=None, overrides=(), **kw):
    st = {"main": threading.current_thread()}

    def session(profile, clk):
        arm = FakeArm(q0=Q0, tau=0.02, clock=clk)
        _moving_cpv(arm)
        if connect_error is not None:
            def boom():
                raise connect_error
            arm.connect = boom
        grip = FakeGripper(width0=0.04, tau=0.02, clock=clk)
        blank = np.zeros((48, 64, 3), np.uint8)
        cams = {n: FakeCamera(name=n, frames=[blank], clock=clk) for n in ("high", "wrist")}
        st.update(arm=arm, grip=grip, cams=cams, profile=profile)
        return HardwareSession(arm, grip, cams)

    def leader(profile, arm, clk):
        off = np.zeros(7) if leader_offset is None else np.asarray(leader_offset)
        ld = FakeLeader(Q0 + off, grip=leader_grip, clock=clk)
        sn = FakeSniffer()
        st.update(leader=ld, sniffer=sn)
        return ld, None if kw.get("no_sniffer", True) else sn

    hm = RealstackHardwareManager(can_channel="0", cam_wrist_idx=1, cam_high_idx=0,
                                  session_factory=session, leader_factory=leader,
                                  runs_root=tmp_path / "runs", profile_overrides=list(overrides))
    notices, statuses, errors, off_main = [], [], [], []
    hm.notice.connect(lambda t, x: notices.append((t, x)))
    hm.teleop_status.connect(statuses.append)
    hm.error_occurred.connect(lambda c, d: errors.append((c, d)))
    for name in ("state_changed", "notice", "error_occurred", "health_update"):
        getattr(hm, name).connect(lambda *a, _n=name: off_main.append(_n)
                                  if threading.current_thread() is not st["main"] else None)
    st.update(notices=notices, statuses=statuses, errors=errors, off_main=off_main)
    return hm, st


@pytest.fixture
def teleop(qtbot, tmp_path):
    hm, st = make_teleop_hm(tmp_path)
    assert hm.connect() is True, st["notices"]
    yield hm, st, qtbot
    hm.disconnect()
    assert st["off_main"] == [], f"信号不在主线程 emit: {st['off_main']}"


# =========================================================================== 模式选择 / 持久化
def test_default_mode_is_software_teleop_and_invalid_falls_back(qtbot):
    hm = RealstackHardwareManager()
    assert hm.collect_mode == DEFAULT_COLLECT_MODE == "software_teleop"
    assert hm.collect_profile == DEFAULT_COLLECT_PROFILE == "collect_software_fast"
    assert RealstackHardwareManager(collect_mode="bogus").collect_mode == "software_teleop"
    assert RealstackHardwareManager(collect_mode="firmware_linkage").collect_mode == "firmware_linkage"


def test_profile_overrides_from_ui_settings(qtbot, tmp_path):
    hm = RealstackHardwareManager(can_channel="1", cam_wrist_idx=3, cam_high_idx=2, runs_root=tmp_path / "r")
    p = hm.profile
    assert p.name == "collect_software_fast" and p.collect.mode == "software_teleop"
    assert p.hardware.can_channel == "1" and p.hardware.leader.source == "standalone"
    assert {c.name: c.index for c in p.hardware.cameras} == {"high": 2, "wrist": 3}
    assert p.logging.root == (tmp_path / "r") and p.control.hz == 100
    assert hm.dataset_fps() == 30                                     # collect.fps, 与 100 Hz 控制环解耦
    hm2 = RealstackHardwareManager(collect_profile="collect_software", runs_root=tmp_path / "r")
    assert hm2.profile.control.backend == "movej" and hm2.dataset_fps() == int(round(hm2.profile.control.hz))
    assert RealstackHardwareManager(collect_mode="firmware_linkage").dataset_fps() is None


def test_app_state_collect_mode_default_and_roundtrip(qtbot, tmp_path):
    from nero_data_ui.app.state import AppState
    p = tmp_path / "c.json"
    s = AppState(p)
    assert s.collect_mode == "software_teleop" and s.collect_profile == "collect_software_fast"
    s.collect_mode, s.collect_profile = "firmware_linkage", "collect_software"
    s.save()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["collect_mode"] == "firmware_linkage" and d["collect_profile"] == "collect_software"
    s2 = AppState(p)
    s2.load()
    assert (s2.collect_mode, s2.collect_profile) == ("firmware_linkage", "collect_software")
    p.write_text(json.dumps({"task": "x"}), encoding="utf-8")          # 旧 config.json 没这两键 -> 默认
    s3 = AppState(p)
    s3.load()
    assert (s3.collect_mode, s3.collect_profile) == ("software_teleop", "collect_software_fast")


def test_settings_tab_collect_mode_writes_config(qtbot, tmp_path, monkeypatch):
    import nero_data_ui.app.state as st_mod
    from nero_data_ui.app.state import AppState
    from nero_data_ui.modules.tools import settings as settings_mod
    p = tmp_path / "ui_config.json"
    st = AppState(p)
    monkeypatch.setattr(settings_mod, "get_app_state", lambda: st)
    shown = []
    monkeypatch.setattr(settings_mod.QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    monkeypatch.setattr(settings_mod.QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    tab = settings_mod.SettingsTab()
    qtbot.addWidget(tab)
    assert tab.cmb_collect_mode.currentData() == "software_teleop"
    assert tab.cmb_collect_profile.currentData() == "collect_software_fast"
    tab._apply()
    assert json.loads(p.read_text(encoding="utf-8"))["collect_mode"] == "software_teleop"
    assert not any("采集模式" in s for s in shown)
    tab.cmb_collect_mode.setCurrentIndex(tab.cmb_collect_mode.findData("firmware_linkage"))
    tab._apply()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["collect_mode"] == "firmware_linkage" and st.collect_mode == "firmware_linkage"
    assert any("采集模式" in s and "重启" in s for s in shown)
    monkeypatch.setattr(settings_mod.QMessageBox, "question", lambda *a, **k: settings_mod.QMessageBox.StandardButton.Yes)
    tab._reset_defaults()
    assert tab.cmb_collect_mode.currentData() == "software_teleop"


def test_main_window_passes_collect_mode_only_to_realstack(monkeypatch, tmp_path):
    from nero_data_ui.app.main_window import MainWindow
    monkeypatch.setenv("NERO_CONFIG", str(tmp_path / "none.json"))
    fake = NS(state=NS(collect_mode="firmware_linkage", collect_profile="collect_software"))
    monkeypatch.setenv("NERO_UI_BACKEND", "realstack")
    assert MainWindow._realstack_hw_kwargs(fake) == {"collect_mode": "firmware_linkage",
                                                     "collect_profile": "collect_software"}
    monkeypatch.setenv("NERO_UI_BACKEND", "legacy")
    assert MainWindow._realstack_hw_kwargs(fake) == {}               # 旧 HardwareManager 不收这些参数


# =========================================================================== connect -> 对齐 -> 控制循环
def test_connect_approaches_then_runs_teleop_loop_and_disconnect_cleans_up(qtbot, tmp_path):
    hm, st = make_teleop_hm(tmp_path, leader_offset=np.r_[0, 0, 10 * DEG, 0, 0, 0, 0])
    assert hm.connect() is True, st["notices"]
    try:
        arm, ld = st["arm"], st["leader"]
        assert hm.is_connected() and hm.teleop_running() and hm.safety_mode() == "RUNNING"
        assert [c for c in arm.commands if c[0] == "move_cpv"]                    # 先慢速对齐 (从臂移到主臂)
        assert arm.speeds[0] == 15
        assert arm.speeds[-1] == hm.profile.hardware.speed_percent
        assert any("慢速对齐完成" in s for s in st["statuses"])
        qtbot.waitUntil(lambda: len([c for c in arm.commands if c[0] == "move_js"]) > 20, timeout=3000)
        np.testing.assert_allclose([c for c in arm.commands if c[0] == "move_js"][-1][1], ld.q, atol=1e-6)
        qtbot.waitUntil(lambda: hm.teleop_health()["ticks"] > 20, timeout=3000)
        th = hm.teleop_health()
        assert th["running"] and th["safety_mode"] == "RUNNING" and th["source"] == "teleop"
        assert th["loop_hz"] > 10 and th["loop_hz_target"] == 100 and th["backend"] == "streaming_js"
        assert set(th["channels"]) == {"follower", "leader", "interface"} and th["dataset_fps"] == 30
        L, F = hm.get_leader_snapshot(), hm.get_follower_snapshot()
        np.testing.assert_allclose(L.joints_deg, np.degrees(ld.q), atol=1e-9)
        np.testing.assert_allclose(F.joints_deg, np.degrees(ld.q), atol=1.0)      # 从臂已跟上主臂
        assert hm.get_follower_gripper_mm() == pytest.approx(40.0, abs=1.0)
        h = hm.can_health()
        assert h["leader_joints_alive"] and h["follower_joints_alive"]
        assert hm.read_follower_state().gripper == pytest.approx(0.04, abs=1e-3)
        assert hm.cam_high is not None and hm.get_cam_wrist_snapshot().rgb is not None
        run_dir = th["run_dir"]
        t = hm._rt.thread
    finally:
        hm.disconnect()
    assert not t.is_alive() and not hm.teleop_running() and hm.state == "disconnected"
    assert not arm.connected                                        # arm.release (FakeArm 无 disconnect 方法)
    assert all(not c._opened for c in st["cams"].values())
    assert hm.cam_high is None and hm.can is None and hm.get_follower_snapshot() is None
    with pytest.raises(HardwareReadError):
        hm.read_follower_state()
    assert Path(run_dir).parent == tmp_path / "runs"
    meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    assert meta["collect_mode"] == "software_teleop" and meta["source"] == "nero_data_ui"
    assert meta["end_status"] == "ok"
    assert st["off_main"] == []


def test_disconnect_stops_sniffer_before_release(qtbot, tmp_path):
    hm, st = make_teleop_hm(tmp_path, no_sniffer=False)
    assert hm.connect()
    order = []
    sn, arm = st["sniffer"], st["arm"]
    sn.stop = lambda: order.append("sniffer.stop")
    orig_release = arm.release
    arm.release = lambda: (order.append("arm.release"), orig_release())
    hm.disconnect()
    assert order == ["sniffer.stop", "arm.release"]


@pytest.mark.parametrize("case", ["gap", "unreadable", "bus"])
def test_refusals_surface_readable_notice_and_never_move(qtbot, tmp_path, case):
    if case == "gap":
        # 采集 profile 自 11-10 起 approach_max_deg=360 (czj: 不拒绝); 这里显式设回 45 测拒绝提示本身
        hm, st = make_teleop_hm(tmp_path, leader_offset=np.r_[0, 0, 60 * DEG, 0, 0, 0, 0],
                                overrides=["teleop.approach_max_deg=45"])
    elif case == "bus":
        hm, st = make_teleop_hm(tmp_path, connect_error=HardwareError(
            "从臂总线上有主臂控制帧 (12 帧/0.3s): 主臂在这根总线上会直接驱动从臂"))
    else:
        hm, st = make_teleop_hm(tmp_path)
        orig = hm._leader_factory

        def broken(p, a, c):
            ld, sn = orig(p, a, c)
            ld.fail = "主臂帧停"
            return ld, sn
        hm._leader_factory = broken
    assert hm.connect() is False
    assert hm.state == "error" and not hm.teleop_running() and hm._rt is None
    assert len(st["notices"]) == 1
    title, text = st["notices"][0]
    assert text == hm.last_refusal
    if case == "gap":
        assert title == "软件遥操拒绝启动" and "approach_max_deg" in text and "60.0" in text
    elif case == "unreadable":
        assert title == "软件遥操拒绝启动" and "主臂读不到" in text
    else:
        assert title == "软件遥操连接失败" and "主臂控制帧" in text
    assert any(c == "teleop_refused" for c, _ in st["errors"])
    arm = st["arm"]
    assert [c for c in arm.commands if c[0].startswith("move")] == []           # 不自动大范围移动
    assert all(not c._opened for c in st["cams"].values()) and not arm.connected  # 会话已释放
    if case != "bus":
        run = next((tmp_path / "runs").iterdir())
        assert json.loads((run / "meta.json").read_text(encoding="utf-8"))["end_status"] == "refused"
    hm.disconnect()


def test_hold_resume_buttons_drive_safety_state(teleop):
    hm, st, qtbot = teleop
    assert hm.teleop_hold()
    qtbot.waitUntil(lambda: hm.safety_mode() == "HOLD", timeout=2000)
    qtbot.waitUntil(lambda: hm.teleop_health()["source"] == "hold", timeout=2000)
    assert not hm.teleop_gate_open()
    assert hm.teleop_resume()
    qtbot.waitUntil(lambda: hm.safety_mode() == "RUNNING", timeout=2000)
    qtbot.waitUntil(lambda: hm.teleop_gate_open(), timeout=3000)               # 混合过渡后回到 teleop 拍
    assert hm.teleop_clear()                                                    # 非 FAULT: no-op, 循环照常
    qtbot.wait(50)
    assert hm.teleop_running() and hm.safety_mode() == "RUNNING"
    run_dir = hm.teleop_health()["run_dir"]
    hm.disconnect()
    evs = [json.loads(x) for x in (Path(run_dir) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    acts = [e["data"]["action"] for e in evs if e["kind"] == "intervention"]
    assert acts[:3] == ["hold", "resume", "clear"]
    assert not hm.teleop_hold() and not hm.teleop_resume()                     # 断开后按钮无效 (返回 False)


def test_loop_ending_unexpectedly_notifies_on_gui_thread(qtbot, tmp_path):
    hm, st = make_teleop_hm(tmp_path, overrides=["control.max_steps=15"])
    called_in = []
    orig = hm._on_loop_ended

    def spy(gen, status):
        called_in.append(threading.current_thread() is st["main"])
        orig(gen, status)
    hm._on_loop_ended = spy
    hm._loop_ended.disconnect()
    from PyQt6.QtCore import Qt
    hm._loop_ended.connect(spy, Qt.ConnectionType.QueuedConnection)
    assert hm.connect()
    qtbot.waitUntil(lambda: hm.state == "error", timeout=3000)
    assert called_in == [True]
    assert st["notices"][-1][0] == "软件遥操已停止" and "控制循环意外结束" in st["notices"][-1][1]
    assert hm._rt is None and all(not c._opened for c in st["cams"].values())
    assert st["off_main"] == []


def test_default_teleop_session_reuses_parked_sdk_robot(qtbot, tmp_path):
    """真硬件路径 (无 session_factory): NeroSdkArm 走 _robot_factory, 进程内只建一个 SDK robot, 重连复用
    (不对同一 USB-CAN 开第二个实例)。只建对象不连接 (相机不 open, SDK 用替身)。"""
    from realstack.hw.nero.sdk_arm import NeroSdkArm, NeroSdkGripper
    created, robot = [], object()
    hm = RealstackHardwareManager(sdk_factory=lambda cfg, **kw: created.append(cfg) or robot,
                                  runs_root=tmp_path / "runs")
    s1 = hm._teleop_session(hm.profile, hm.clock)
    s2 = hm._teleop_session(hm.profile, hm.clock)
    assert isinstance(s1.arm, NeroSdkArm) and isinstance(s1.gripper, NeroSdkGripper) and s1.gripper.arm is s1.arm
    assert set(s1.cameras) == {"high", "wrist"} and s1.can_key == ("agx_cando", "0")
    assert s1.arm._create() is robot and s2.arm._create() is robot and len(created) == 1


def test_key_queue_is_fifo_and_drains():
    q = KeyQueue()
    q.push("h")
    q.push("g")
    assert q.read_available() == ["h", "g"] and q.read_available() == []


# =========================================================================== 录制: START / SAVE / DISCARD
@pytest.fixture
def rec(teleop, tmp_path):
    hm, st, qtbot = teleop
    w = MemWriter()
    made = []

    def wf(d, t, fps):
        made.append(fps)
        return w
    rc = RealstackRecorderController(hm, tmp_path, "pick", 15, writer_factory=wf)   # UI fps 15 -> 覆盖为 30
    paused = []
    rc.auto_paused.connect(paused.append)
    failed = []
    rc.save_failed.connect(failed.append)
    yield NS(hm=hm, st=st, qtbot=qtbot, rc=rc, w=w, made=made, paused=paused, failed=failed)
    if rc.state() != RecState.IDLE:
        rc.discard()


def test_start_save_episode_software_teleop(rec):
    r = rec
    r.rc.start_or_resume()
    assert r.rc.state() == RecState.RECORDING, r.failed
    r.qtbot.waitUntil(lambda: r.rc.frame_count() >= 6, timeout=3000)
    assert r.rc._buffer.duration_s() == pytest.approx(r.rc.frame_count() / 30, abs=1 / 30 + 1e-9)
    with r.qtbot.waitSignal(r.rc.episode_saved, timeout=3000):
        r.rc.save()
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.IDLE, timeout=2000)
    assert r.made == [30] and r.rc.fps == 30                                   # 数据集 fps = collect.fps
    assert len(r.w.episodes) == 1 and len(r.w.episodes[0]) >= 6
    ld = r.st["leader"]
    for fr in r.w.episodes[0]:
        np.testing.assert_allclose(fr.leader.q, ld.q)                          # action = 主臂读数
        assert fr.leader.gripper == pytest.approx(0.04)
        assert fr.follower.gripper == pytest.approx(0.04, abs=1e-3)           # state 夹爪 = 从臂实测
    m = r.w.begun[0]
    assert m["collect_mode"] == "software_teleop" and m["action_label"] == "leader_raw"
    assert m["leader_gripper_scale"] == 1.0 and m["profile"] == "collect_software_fast" and m["run_dir"]
    assert m["task"] == "pick" and m["source"] == "nero_data_ui"


def test_discard_episode_software_teleop(rec):
    r = rec
    r.rc.start_or_resume()
    r.qtbot.waitUntil(lambda: r.rc.frame_count() >= 3, timeout=3000)
    r.rc.discard()
    assert r.rc.state() == RecState.IDLE and r.w.episodes == []
    r.rc.start_or_resume()
    r.qtbot.waitUntil(lambda: r.rc.frame_count() >= 3, timeout=3000)
    r.rc.pause()
    assert r.rc.state() == RecState.PAUSED
    r.rc.start_or_resume()
    assert r.rc.state() == RecState.RECORDING


def test_hold_during_recording_auto_pauses_and_gate_blocks_frames(rec):
    r = rec
    r.rc.start_or_resume()
    r.qtbot.waitUntil(lambda: r.rc.frame_count() >= 3, timeout=3000)
    r.hm.teleop_hold()
    r.qtbot.waitUntil(lambda: r.rc.state() == RecState.PAUSED, timeout=2000)
    assert r.paused and "HOLD" in r.paused[0]
    r.rc.start_or_resume()                                                     # HOLD 中不许继续
    assert r.rc.state() == RecState.PAUSED and "无法继续录制" in r.failed[-1]
    r.hm.teleop_resume()
    r.qtbot.waitUntil(lambda: r.hm.safety_mode() == "RUNNING", timeout=2000)
    r.rc.start_or_resume()
    assert r.rc.state() == RecState.RECORDING


def test_start_refused_when_teleop_not_running_or_held(qtbot, tmp_path):
    hm, st = make_teleop_hm(tmp_path)
    rc = RealstackRecorderController(hm, tmp_path, "pick", 30, writer_factory=lambda d, t, f: MemWriter())
    msgs = []
    rc.save_failed.connect(msgs.append)
    rc.start_or_resume()
    assert rc.state() == RecState.IDLE and "拒绝开录" in msgs[-1] and "没在运行" in msgs[-1]
    assert hm.connect()
    try:
        hm.teleop_hold()
        qtbot.waitUntil(lambda: hm.safety_mode() == "HOLD", timeout=2000)
        rc.start_or_resume()
        assert rc.state() == RecState.IDLE and "HOLD" in msgs[-1]
    finally:
        hm.disconnect()


def test_frames_without_follower_gripper_refused_in_software_mode(rec):
    r = rec
    inner = r.hm._rt.follower_read      # 只让录制侧读不到夹爪 (控制循环的夹爪读数照常, 否则会 HOLD)
    r.hm._rt.follower_read = lambda: ArmState(q=inner().q, gripper=None, status={})
    r.rc.start_or_resume()
    r.qtbot.waitUntil(lambda: r.rc._rec.skip_counts.get("follower_gripper_missing", 0) >= 3, timeout=3000)
    assert r.rc.frame_count() == 0 and r.w.frames == []                        # 不回退主臂夹爪 (copycat)


# =========================================================================== Health 页
def test_health_tab_shows_teleop_rows(teleop):
    from nero_data_ui.modules.capture.health import HealthTab
    hm, st, qtbot = teleop
    tab = HealthTab(hm)
    qtbot.addWidget(tab)
    qtbot.waitUntil(lambda: hm.teleop_health()["ticks"] > 10, timeout=3000)
    tab._refresh_now()
    L = {k: v.text() for k, v in tab.status_labels.items()}
    assert "software_teleop" in L["teleop_mode"] and "跟随主臂" in L["teleop_mode"]
    assert "agx_cando chauto" in L["leader_bus"] and "alive" in L["leader_bus"]   # 假主臂没扫描 -> 显示配置值
    assert "ch0" in L["follower_bus"] and "alive" in L["follower_bus"]
    assert "/ 100 Hz" in L["control_loop"] and "streaming_js" in L["control_loop"]
    assert "RUNNING" in L["safety"]
    assert "alive" in L["follower_jnts"]                                       # 从臂不在主臂总线上也算活
    assert not tab.btn_reconnect.isEnabled()
    hm.teleop_hold()
    qtbot.waitUntil(lambda: hm.safety_mode() == "HOLD", timeout=2000)
    tab._refresh_now()
    assert "HOLD" in tab.status_labels["safety"].text()


def test_prepare_writer_before_connect_so_first_space_does_not_open_dataset(qtbot, tmp_path):
    """2026-11-10 上机: 首次 SPACE 在 GUI 线程打开已有 dataset (~4 s) → 主臂读数陈旧 → teleop_lost。
    连接前 prepare_writer 预开写盘器 (fps 已按 collect.fps 锁), 之后 start 不再调 writer_factory。"""
    hm, st = make_teleop_hm(tmp_path)
    made = []
    w = MemWriter()

    def wf(d, t, fps):
        made.append(fps)
        return w
    rc = RealstackRecorderController(hm, tmp_path, "pick", 15, writer_factory=wf)
    assert rc.prepare_writer() is None and made == [30] and rc.fps == 30       # 连接前就按 collect.fps 建好
    assert rc.prepare_writer() is None and made == [30]                        # 幂等
    assert hm.connect()
    try:
        rc.start_or_resume()
        assert rc.state() == RecState.RECORDING and made == [30]                # 开录不再开 dataset
        rc.discard()
    finally:
        hm.disconnect()
    bad = RealstackRecorderController(hm, tmp_path, "pick", 30,
                                      writer_factory=lambda d, t, f: (_ for _ in ()).throw(OSError("坏目录")))
    assert "坏目录" in bad.prepare_writer() and bad._recorder is None            # 失败不抛, 交给 SPACE 时再报


def test_app_state_software_teleop_dataset_kept_separate(tmp_path):
    """czj 11-10: software_teleop 用单独 dataset 目录; 旧 dataset_dir 原样写回; 自动 finalize 默认关。"""
    import json
    from nero_data_ui.app.state import AppState
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"dataset_dir": str(tmp_path / "v8")}), encoding="utf-8")
    s = AppState(cfg)
    s.load()
    assert s.auto_finalize_on_close is False
    sw = s.activate_software_teleop_dataset(tmp_path / "realstack_collect_software_fast")
    assert sw == tmp_path / "realstack_collect_software_fast" and s.dataset_dir == sw
    s.save()
    d = json.loads(cfg.read_text(encoding="utf-8"))
    assert d["dataset_dir"] == str(tmp_path / "v8")                       # 旧目录不变
    assert d["dataset_dir_software_teleop"] == str(sw)
    s.set_dataset(tmp_path / "other_sw")                                   # 软件模式下改目录 = 只改软件键
    s.save()
    d = json.loads(cfg.read_text(encoding="utf-8"))
    assert d["dataset_dir"] == str(tmp_path / "v8") and d["dataset_dir_software_teleop"] == str(tmp_path / "other_sw")
    s2 = AppState(cfg)
    s2.load()
    assert s2.dataset_dir == tmp_path / "v8"                                # 旧模式启动仍是旧目录
    assert s2.activate_software_teleop_dataset(tmp_path / "x") == tmp_path / "other_sw"


# =========================================================================== 11-11: 默认 B 格式 (agilex_raw8)
def test_software_teleop_default_writes_b_raw_format(teleop, tmp_path):
    """不注入写盘器: software_teleop 按 profile collect.writer = agilex_raw8 写 AgileX 原始目录 (= ref 管线)。"""
    hm, st, qtbot = teleop
    ds = tmp_path / "b_raw"
    ds.mkdir()
    rc = RealstackRecorderController(hm, ds, "pick", 30)
    assert rc.writer_name == "agilex_raw8"
    assert rc.prepare_writer() is None
    assert rc._recorder.next_idx == 0
    rc.start_or_resume()
    assert rc.state() == RecState.RECORDING
    qtbot.waitUntil(lambda: rc.frame_count() >= 6, timeout=3000)
    with qtbot.waitSignal(rc.episode_saved, timeout=3000):
        rc.save()
    qtbot.waitUntil(lambda: rc.state() == RecState.IDLE, timeout=2000)
    ep = ds / "episode_0"
    for sub in ("arm/jointState/master", "arm/jointState/puppet", "camera/color/cam_high", "camera/color/cam_wrist"):
        assert len(list((ep / sub).iterdir())) >= 3, sub
    import json
    rec0 = json.loads(next((ep / "arm/jointState/puppet").glob("*.json")).read_text())
    assert len(rec0["position"]) == 8 and rec0["position"][7] == pytest.approx(40.0, abs=1.0)   # 夹爪 raw mm
    side = [json.loads(l) for l in (ds / "realstack_episodes.jsonl").read_text().splitlines()]
    assert side[0]["meta"]["writer"] == "agilex_raw8" and side[0]["meta"]["collect_mode"] == "software_teleop"
    assert rc.saved_episode_count() == 1 and rc._recorder.next_idx == 1
    assert not (ds / "meta").exists()                                   # 不是 LeRobot


def test_b_writer_refuses_existing_a_dataset_dir(teleop, tmp_path):
    hm, st, qtbot = teleop
    ds = tmp_path / "a_ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text('{"total_episodes": 3}')
    rc = RealstackRecorderController(hm, ds, "pick", 30)
    err = rc.prepare_writer()
    assert err is not None and "A 格式" in err and "B 格式" in err


def test_main_window_drops_remembered_a_dir_when_writer_is_b(tmp_path):
    """上次记住的软件遥操目录是旧 A 格式 -> 不再沿用 (回 profile 默认 B 目录); 同格式 / 空目录照旧。"""
    from types import SimpleNamespace
    from nero_data_ui.app.main_window import MainWindow
    a = tmp_path / "realstack_collect_software_fast"; (a / "meta").mkdir(parents=True)
    (a / "meta" / "info.json").write_text("{}")
    b = tmp_path / "realstack_b_raw"; (b / "episode_0" / "arm").mkdir(parents=True)
    hw = SimpleNamespace(profile=SimpleNamespace(collect=SimpleNamespace(writer="agilex_raw8")))
    for remembered, kept in ((a, None), (b, b), (None, None)):
        fake = SimpleNamespace(hw=hw, state=SimpleNamespace(dataset_dir_software_teleop=remembered))
        MainWindow._drop_mismatched_software_dataset(fake)
        assert fake.state.dataset_dir_software_teleop == kept


def test_dead_parked_sdk_robot_is_dropped_and_recreated(qtbot, tmp_path):
    """11-11 上机: 从臂 USB-CAN 掉线重枚举后, 进程里停放的 SDK 句柄永远 0 帧 -> UI 重连永远失败, 只能关 UI。
    现在: comm 已断 (is_connected False) 或 force -> 丢弃停放 robot, 下次 _robot_factory 新建。"""
    made = []

    class Robot:
        def __init__(self):
            self.alive = True
            made.append(self)

        def is_connected(self):
            return self.alive

    hm = RealstackHardwareManager(can_channel="0", cam_wrist_idx=1, cam_high_idx=0,
                                  sdk_factory=lambda cfg, **kw: Robot(), runs_root=tmp_path / "runs")
    r1 = hm._robot_factory(None)
    assert hm._robot_factory(None) is r1                      # 活着: 复用 (不对同一 USB-CAN 建第二个实例)
    assert hm._drop_dead_parked_robot() is False and hm._parked_robot is r1
    r1.alive = False                                          # USB 掉线: SDK comm 断
    assert hm._drop_dead_parked_robot("t") is True and hm._parked_robot is None
    r2 = hm._robot_factory(None)
    assert r2 is not r1 and len(made) == 2
    assert hm._drop_dead_parked_robot("0 帧", force=True) is True   # comm 看着活但总线 0 帧 -> 强制丢
    assert hm._drop_dead_parked_robot() is False                     # 没有停放的 -> 无事

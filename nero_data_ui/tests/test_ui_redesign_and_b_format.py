"""Tests for B-format (agilex_raw8) browser/replay/delete, Space start->stop&save flow,
button state gating, shortcut focus handling, and Dark/Light theme switching."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QObject, pyqtSignal

from nero_data_ui.app.state import AppState
from nero_data_ui.app.theme import COLORS, apply_theme
from nero_data_ui.controllers.dataset_service import DatasetService
from nero_data_ui.controllers.recorder_controller import RecState
from nero_data_ui.modules.capture.live_view import LiveViewTab
from nero_data_ui.modules.dataset.replay_widget import ReplayWidget


def _make_raw_dataset(root: Path) -> Path:
    ds = root / "raw_socket_v1"
    ds.mkdir(parents=True)
    sidecar = []
    for ep_idx in (0, 1):
        ep = ds / f"episode_{ep_idx}"
        for sub in (
            "camera/color/cam_high",
            "camera/color/cam_wrist",
            "arm/jointState/master",
            "arm/jointState/puppet",
        ):
            (ep / sub).mkdir(parents=True)
        t0 = 1000.0 + ep_idx * 50.0
        for k in range(12):
            t = t0 + k * (1.0 / 30.0)
            img = np.full((48, 64, 3), 20 * (ep_idx + 1) + k, dtype=np.uint8)
            cv2.imwrite(str(ep / "camera/color/cam_high" / f"{t:.6f}.jpg"), img)
            cv2.imwrite(str(ep / "camera/color/cam_wrist" / f"{t:.6f}.jpg"), img)
            pos_m = [float(k), 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 40.0]
            pos_p = [float(k) + 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 39.5]
            (ep / "arm/jointState/master" / f"{t:.6f}.json").write_text(
                json.dumps({"position": pos_m}), encoding="utf-8"
            )
            (ep / "arm/jointState/puppet" / f"{t:.6f}.json").write_text(
                json.dumps({"position": pos_p}), encoding="utf-8"
            )
        sidecar.append({
            "episode_index": ep_idx,
            "outcome": "success",
            "counts": {"master": 12, "puppet": 12, "cam_high": 12, "cam_wrist": 12},
            "meta": {
                "fps": 30,
                "writer": "agilex_raw8",
                "task": "plug the charger",
                "t_begin": t0,
                "t_end": t0 + 4.0,
            },
        })
    (ds / "realstack_episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sidecar) + "\n", encoding="utf-8"
    )
    return ds


def test_dataset_service_supports_b_format_list_rename_delete(tmp_path):
    ds = _make_raw_dataset(tmp_path)
    svc = DatasetService()
    assert svc.detect_format(ds) == "agilex_raw8"

    eps = svc.list_episodes(ds)
    assert len(eps) == 2
    assert eps[0].format == "agilex_raw8"
    assert eps[0].ep_idx == 0
    assert eps[0].n_frames == 12
    assert eps[0].task == "plug the charger"
    assert eps[0].duration == pytest.approx(4.0)
    assert eps[0].episode_dir == ds / "episode_0"

    svc.set_alias(ds, 0, "good_insert_01")
    assert svc.get_alias(ds, 0) == "good_insert_01"

    svc.delete_episode(ds, 0)
    assert not (ds / "episode_0").exists()
    assert (ds / "episode_1").exists()
    remaining = svc.list_episodes(ds)
    assert [e.ep_idx for e in remaining] == [1]


def test_replay_widget_loads_b_format_episode(qtbot, tmp_path):
    ds = _make_raw_dataset(tmp_path)
    svc = DatasetService()
    ep0 = svc.list_episodes(ds)[0]

    w = ReplayWidget()
    qtbot.addWidget(w)
    w.load_episode_info(ep0)
    assert w.T == 12
    assert w._mode == "agilex_raw8"
    w._seek(5)
    assert w.cur_frame == 5
    assert "puppet:" in w.qpos_label.text()
    assert "master:" in w.action_label.text()


class _FakeHw(QObject):
    can_disconnected = pyqtSignal()
    collect_mode = "software_teleop"

    def is_connected(self):
        return False


class _FakeRecorder(QObject):
    state_changed = pyqtSignal(object)
    actual_fps_changed = pyqtSignal(float)
    episode_saved = pyqtSignal(str, int)
    save_failed = pyqtSignal(str)
    cannot_start_in_failed_state = pyqtSignal()
    low_fps_warning = pyqtSignal(float)
    cam_stalled = pyqtSignal(str)
    auto_paused = pyqtSignal(str)

    def __init__(self, ds: Path):
        super().__init__()
        self.dataset_dir = ds
        self.task = "plug charger"
        self.fps = 30
        self.writer_name = "agilex_raw8"
        self._state = RecState.IDLE
        self._recorder = SimpleNamespace(next_idx=0)
        self._buffer = SimpleNamespace(duration_s=lambda: 5.0)
        self.calls: list[str] = []

    def is_saving(self):
        return self._state == RecState.SAVING

    def state(self):
        return self._state

    def frame_count(self):
        return 150 if self._state != RecState.IDLE else 0

    def saved_episode_count(self):
        return 0

    def last_save_ts(self):
        return 0.0

    def set_dataset(self, d, t=None):
        self.dataset_dir = d
        if t is not None:
            self.task = t

    def start_or_resume(self):
        self.calls.append("start")
        self._state = RecState.RECORDING
        self.state_changed.emit(self._state)

    def save(self):
        self.calls.append("save")
        self._state = RecState.IDLE
        self.state_changed.emit(self._state)
        self.episode_saved.emit(str(self.dataset_dir), 0)

    def discard(self):
        self.calls.append("discard")
        self._state = RecState.IDLE
        self.state_changed.emit(self._state)


def test_live_view_space_starts_then_stops_and_saves_and_gates_buttons(qtbot, tmp_path, monkeypatch):
    import nero_data_ui.app.state as st_mod
    st = AppState(tmp_path / "cfg.json")
    st.set_dataset(tmp_path, notify=False)
    st.set_task("plug charger")
    monkeypatch.setattr(st_mod, "_global_state", st)

    hw = _FakeHw()
    rec = _FakeRecorder(tmp_path)
    lv = LiveViewTab(hw, rec)
    qtbot.addWidget(lv)

    # IDLE: discard disabled, save hidden, session bar editable
    assert not lv.btn_discard.isEnabled()
    assert not lv.btn_save.isVisible()
    assert lv.btn_pick_dir.isEnabled()
    assert lv.le_task.isEnabled()

    # First Space -> start
    lv.toggle_recording()
    assert rec.calls == ["start"]
    assert lv.btn_discard.isEnabled()
    assert not lv.btn_pick_dir.isEnabled()
    assert not lv.le_task.isEnabled()
    assert "停止并保存" in lv.btn_start.text()

    # Second Space -> stop and save directly (no pause splice)
    lv.toggle_recording()
    assert rec.calls == ["start", "save"]
    assert not lv.btn_discard.isEnabled()
    assert lv.btn_pick_dir.isEnabled()


def test_theme_updates_colors_in_place(qapp):
    apply_theme(qapp, "light")
    assert COLORS["bg"] == "#f4f6f9"
    apply_theme(qapp, "dark")
    assert COLORS["bg"] == "#0f1217"


def test_discover_datasets_and_parent_folder_auto_drill(qtbot, tmp_path):
    from nero_data_ui.modules.dataset.browser import DatasetBrowserTab
    raw_root = tmp_path / "raw"
    ds = _make_raw_dataset(raw_root / "socket")

    svc = DatasetService()
    found = svc.discover_datasets(tmp_path)
    assert any(p.resolve() == ds.resolve() and fmt == "agilex_raw8" for p, fmt in found)

    tab = DatasetBrowserTab()
    qtbot.addWidget(tab)
    tab.dataset_dir = raw_root
    tab._refresh(rescan=True)
    assert tab.dataset_dir.resolve() == ds.resolve()
    assert len(tab.episodes) == 2


def test_live_view_preview_cameras_and_undo_last_button(qtbot, tmp_path, monkeypatch):
    import nero_data_ui.app.state as st_mod
    st = AppState(tmp_path / "cfg.json")
    st.set_dataset(tmp_path, notify=False)
    st.set_task("plug charger")
    monkeypatch.setattr(st_mod, "_global_state", st)

    hw = _FakeHw()
    rec = _FakeRecorder(tmp_path)
    lv = LiveViewTab(hw, rec)
    qtbot.addWidget(lv)

    # Preview cameras tick works when hw is disconnected
    rgb = np.full((48, 64, 3), 120, dtype=np.uint8)
    fake_cam = SimpleNamespace(read=lambda: SimpleNamespace(value=SimpleNamespace(rgb=rgb)))
    lv.set_preview_cameras({"wrist": fake_cam, "high": fake_cam})
    lv._tick()
    assert lv.cam_wrist._last_rgb is not None
    assert lv.cam_high._last_rgb is not None

    # After saving episode, undo button becomes visible & enabled
    lv.toggle_recording()
    lv.toggle_recording()
    assert not lv.btn_undo_last.isHidden()
    assert lv.btn_undo_last.isEnabled()


def test_replay_widget_wall_clock_speed_skips_frames(qtbot, tmp_path):
    import time
    ds = _make_raw_dataset(tmp_path)
    svc = DatasetService()
    ep0 = svc.list_episodes(ds)[0]

    w = ReplayWidget()
    qtbot.addWidget(w)
    w.load_episode_info(ep0)
    w.fps = 30.0
    w.speed_slider.setValue(40)   # 4.0x
    assert w.speed == pytest.approx(4.0)
    w.toggle_play()
    # Simulate 0.05s elapsed at 4.0x * 30fps => expects ~6 frames advance (not 1!)
    w._play_t0 = time.monotonic() - 0.05
    w._play_frame0 = 0
    w._tick()
    assert w.cur_frame >= 5
    w.stop()


def test_async_dataset_browser_refresh_does_not_block(qtbot, tmp_path):
    from nero_data_ui.modules.dataset.browser import DatasetBrowserTab
    ds = _make_raw_dataset(tmp_path)
    tab = DatasetBrowserTab()
    qtbot.addWidget(tab)
    tab.dataset_dir = ds
    tab._combo_populated = True
    tab._refresh_async(rescan=False)
    qtbot.waitUntil(lambda: len(tab.episodes) == 2, timeout=5000)
    assert tab.list_widget.count() == 2


def test_builtin_webcam_guard_detects_integrated_camera():
    from realstack.hw.cameras.device_info import (
        VideoDeviceInfo, check_camera_mapping_safety, is_builtin_webcam, is_orbbec_camera,
    )
    assert is_builtin_webcam("Integrated Camera", r"\\?\usb#vid_174f&pid_2459")
    assert not is_builtin_webcam("Orbbec DaBai DCW RGB Camera", r"\\?\usb#vid_2bc5&pid_0559")
    assert is_orbbec_camera("Orbbec DaBai DCW RGB Camera", r"\\?\usb#vid_2bc5&pid_0559")

    devs_one = [
        VideoDeviceInfo(0, "Integrated Camera", "vid_174f", is_builtin=True, is_orbbec=False),
        VideoDeviceInfo(1, "Orbbec DaBai DCW RGB Camera", "vid_2bc5", is_builtin=False, is_orbbec=True),
    ]
    warns = check_camera_mapping_safety(0, 1, devices=devs_one)
    assert warns and any("Integrated Camera" in w for w in warns)
    assert any("1 台 Orbbec" in w for w in warns)

    devs_two = [
        VideoDeviceInfo(0, "Integrated Camera", "vid_174f", is_builtin=True, is_orbbec=False),
        VideoDeviceInfo(1, "Orbbec DaBai DCW RGB Camera", "vid_2bc5", is_builtin=False, is_orbbec=True),
        VideoDeviceInfo(2, "Orbbec DaBai DCW RGB Camera", "vid_2bc5", is_builtin=False, is_orbbec=True),
    ]
    assert check_camera_mapping_safety(1, 2, devices=devs_two) == []


def test_adaptive_camera_resolution_by_serial_and_skip_builtin(tmp_path):
    from realstack.apps.cam_map import write_cam_mapping
    from realstack.config.calib import load_cam_mapping, load_cam_mapping_full
    from realstack.config.schema import CameraCfg, HardwareCfg
    from realstack.hw.cameras.device_info import VideoDeviceInfo, resolve_adaptive_indices
    from realstack.hw.cameras.mapping import resolve_camera_indices

    # Case 1: Saved old mapping high=0, wrist=1, but index 0 became Integrated Camera and Orbbecs are on 1 & 2
    devs_shifted = [
        VideoDeviceInfo(0, "Integrated Camera", "id_0", "", is_builtin=True, is_orbbec=False),
        VideoDeviceInfo(1, "Orbbec DaBai DCW RGB Camera", "id_a", "CH2SA33006E", is_builtin=False, is_orbbec=True),
        VideoDeviceInfo(2, "Orbbec DaBai DCW RGB Camera", "id_b", "CHADB420053", is_builtin=False, is_orbbec=True),
    ]
    resolved, notes = resolve_adaptive_indices(
        ("high", "wrist"),
        saved_indices={"cam_high": 0, "cam_wrist": 1},
        devices=devs_shifted,
    )
    assert resolved == {"high": 2, "wrist": 1}
    assert notes

    # Case 2: Write mapping with serials, then swap USB ports (indices swapped 1 <-> 2) -> serial locks exact physical cam!
    mp = write_cam_mapping(tmp_path / "cam_mapping.json", {"cam_high": 1, "cam_wrist": 2}, devices=devs_shifted)
    assert load_cam_mapping(mp) == {"cam_high": 1, "cam_wrist": 2}
    idx, ser, did = load_cam_mapping_full(mp)
    assert ser == {"cam_high": "CH2SA33006E", "cam_wrist": "CHADB420053"}

    devs_swapped = [
        VideoDeviceInfo(0, "Integrated Camera", "id_0", "", is_builtin=True, is_orbbec=False),
        VideoDeviceInfo(1, "Orbbec DaBai DCW RGB Camera", "id_b_new", "CHADB420053", is_builtin=False, is_orbbec=True),
        VideoDeviceInfo(2, "Orbbec DaBai DCW RGB Camera", "id_a_new", "CH2SA33006E", is_builtin=False, is_orbbec=True),
    ]
    hw = HardwareCfg(cameras=[CameraCfg(name="high"), CameraCfg(name="wrist")], cam_mapping_file=mp)
    assert resolve_camera_indices(hw, devices=devs_swapped) == {"high": 2, "wrist": 1}

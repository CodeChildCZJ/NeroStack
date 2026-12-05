"""ReplayWidget: 同时支持 LeRobot (parquet + mp4) 与 B 格式 agilex_raw8 (JPG + JSON) 回放."""
import json
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import pandas as pd

from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QSlider,
    QCheckBox,
)
from nero_data_ui.app.theme import COLORS
from nero_data_ui.widgets.camera_view import CameraView
from nero_data_ui.widgets.collapsible import CollapsibleSection


def _sorted_ts_files(directory: Path, suffix: str) -> tuple[np.ndarray, list[Path]]:
    if not directory.is_dir():
        return np.empty(0, dtype=np.float64), []
    items: list[tuple[float, Path]] = []
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() == suffix:
            try:
                items.append((float(p.stem), p))
            except ValueError:
                continue
    items.sort(key=lambda x: x[0])
    if not items:
        return np.empty(0, dtype=np.float64), []
    return np.array([t for t, _ in items], dtype=np.float64), [p for _, p in items]


def _nearest_index(ts_arr: np.ndarray, t: float) -> int:
    if ts_arr.size == 0:
        return -1
    i = int(np.searchsorted(ts_arr, t))
    if i <= 0:
        return 0
    if i >= ts_arr.size:
        return int(ts_arr.size - 1)
    return i - 1 if abs(ts_arr[i - 1] - t) <= abs(ts_arr[i] - t) else i


class ReplayWidget(QWidget):
    def __init__(self):
        super().__init__()
        self._mode = "lerobot"   # 'lerobot' | 'agilex_raw8'
        self.cap_wrist: Optional[cv2.VideoCapture] = None
        self.cap_high: Optional[cv2.VideoCapture] = None
        self.df: Optional[pd.DataFrame] = None
        self.state_arr: Optional[np.ndarray] = None
        self.action_arr: Optional[np.ndarray] = None

        # B 格式按需读取缓存
        self._raw_primary_ts: np.ndarray = np.empty(0, dtype=np.float64)
        self._raw_high_ts: np.ndarray = np.empty(0, dtype=np.float64)
        self._raw_high_paths: list[Path] = []
        self._raw_wrist_ts: np.ndarray = np.empty(0, dtype=np.float64)
        self._raw_wrist_paths: list[Path] = []
        self._raw_puppet_ts: np.ndarray = np.empty(0, dtype=np.float64)
        self._raw_puppet_paths: list[Path] = []
        self._raw_master_ts: np.ndarray = np.empty(0, dtype=np.float64)
        self._raw_master_paths: list[Path] = []

        self.T = 0
        self.fps = 30.0
        self.cur_frame = 0
        self.is_playing = False
        self.speed = 1.0

        # ── UI ──────────────────────────────────────
        self.cam_wrist = CameraView("WRIST")
        self.cam_high = CameraView("HIGH")
        cam_row = QHBoxLayout()
        cam_row.setSpacing(10)
        cam_row.addWidget(self.cam_wrist, 1)
        cam_row.addWidget(self.cam_high, 1)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.sliderMoved.connect(self._on_slider_moved)
        self.frame_label = QLabel("Frame: 0 / 0   0.00s")
        self.frame_label.setObjectName("mutedText")

        self.btn_play = QPushButton("▶ 播放")
        self.btn_prev = QPushButton("上一帧")
        self.btn_next = QPushButton("下一帧")
        for b in (self.btn_play, self.btn_prev, self.btn_next):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_prev.clicked.connect(lambda: self._seek_relative(-1))
        self.btn_next.clicked.connect(lambda: self._seek_relative(1))

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setMinimum(1)   # 0.1x
        self.speed_slider.setMaximum(80)  # 8.0x
        self.speed_slider.setValue(10)    # 1.0x
        self.speed_label = QLabel("1.0x")
        self.speed_label.setMinimumWidth(36)
        self.speed_slider.valueChanged.connect(self._on_speed)
        self.loop_cb = QCheckBox("循环")
        self.loop_cb.setChecked(True)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        ctrl_row.addWidget(self.btn_play)
        ctrl_row.addWidget(self.btn_prev)
        ctrl_row.addWidget(self.btn_next)
        ctrl_row.addSpacing(12)
        ctrl_row.addWidget(QLabel("倍速"))
        ctrl_row.addWidget(self.speed_slider, 1)
        ctrl_row.addWidget(self.speed_label)
        ctrl_row.addWidget(self.loop_cb)

        self.details = CollapsibleSection("关节轨迹 (qpos / action / diff)", expanded=False)
        details_layout = QHBoxLayout()
        details_layout.setContentsMargins(10, 6, 10, 6)
        self.qpos_label = QLabel("qpos: -")
        self.action_label = QLabel("action: -")
        self.diff_label = QLabel("diff: -")
        mono = "font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace; font-size: 11px;"
        self.qpos_label.setStyleSheet(mono + f"color: {COLORS['mono_cyan']};")
        self.action_label.setStyleSheet(mono + f"color: {COLORS['mono_green']};")
        self.diff_label.setStyleSheet(mono + f"color: {COLORS['mono_yellow']};")
        details_layout.addWidget(self.qpos_label, 1)
        details_layout.addWidget(self.action_label, 1)
        details_layout.addWidget(self.diff_label, 1)
        self.details.set_content_layout(details_layout)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(cam_row, 1)
        layout.addWidget(self.slider)
        layout.addWidget(self.frame_label)
        layout.addLayout(ctrl_row)
        layout.addWidget(self.details)

        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)

    def load_episode_info(self, ep):
        """统一入口: 自动识别 agilex_raw8 与 LeRobot episode。"""
        if getattr(ep, "format", "lerobot") == "agilex_raw8" and getattr(ep, "episode_dir", None) is not None:
            self.load_raw_episode(Path(ep.episode_dir))
        elif getattr(ep, "parquet_path", None) is not None:
            self.load_episode(ep.parquet_path, ep.mp4_wrist_path, ep.mp4_high_path)

    def load_episode(self, parquet_path: Path, mp4_wrist: Optional[Path], mp4_high: Optional[Path]):
        """加载 LeRobot episode."""
        self.stop()
        self._release()
        self._mode = "lerobot"
        self.df = pd.read_parquet(parquet_path)
        self.state_arr = np.stack(self.df["observation.state"].values)
        self.action_arr = np.stack(self.df["action"].values)
        self.T = len(self.df)
        self.fps = 30.0
        if mp4_wrist is not None and Path(mp4_wrist).exists():
            self.cap_wrist = cv2.VideoCapture(str(mp4_wrist))
            self.fps = self.cap_wrist.get(cv2.CAP_PROP_FPS) or 30.0
        else:
            self.cam_wrist.clear_preview("无腕部视频")
        if mp4_high is not None and Path(mp4_high).exists():
            self.cap_high = cv2.VideoCapture(str(mp4_high))
        else:
            self.cam_high.clear_preview("无高位视频")
        self.slider.setMaximum(max(self.T - 1, 0))
        self.cur_frame = 0
        self._seek(0)

    def load_raw_episode(self, episode_dir: Path):
        """加载 B 格式 (agilex_raw8) episode 目录 (按需读图/JSON, 打开秒开)."""
        self.stop()
        self._release()
        self._mode = "agilex_raw8"
        ep = Path(episode_dir)
        self._raw_high_ts, self._raw_high_paths = _sorted_ts_files(ep / "camera" / "color" / "cam_high", ".jpg")
        self._raw_wrist_ts, self._raw_wrist_paths = _sorted_ts_files(ep / "camera" / "color" / "cam_wrist", ".jpg")
        self._raw_puppet_ts, self._raw_puppet_paths = _sorted_ts_files(ep / "arm" / "jointState" / "puppet", ".json")
        self._raw_master_ts, self._raw_master_paths = _sorted_ts_files(ep / "arm" / "jointState" / "master", ".json")

        if self._raw_high_ts.size > 0:
            self._raw_primary_ts = self._raw_high_ts
        elif self._raw_wrist_ts.size > 0:
            self._raw_primary_ts = self._raw_wrist_ts
        else:
            self._raw_primary_ts = self._raw_puppet_ts

        self.T = int(self._raw_primary_ts.size)
        if self.T > 1:
            dur = float(self._raw_primary_ts[-1] - self._raw_primary_ts[0])
            self.fps = max(1.0, min(60.0, (self.T - 1) / dur)) if dur > 0 else 30.0
        else:
            self.fps = 30.0

        if self._raw_wrist_ts.size == 0:
            self.cam_wrist.clear_preview("无腕部图像")
        if self._raw_high_ts.size == 0:
            self.cam_high.clear_preview("无高位图像")

        self.slider.setMaximum(max(self.T - 1, 0))
        self.cur_frame = 0
        self._seek(0)

    def _release(self):
        for c in (self.cap_wrist, self.cap_high):
            if c is not None:
                try:
                    c.release()
                except Exception:
                    pass
        self.cap_wrist = None
        self.cap_high = None
        self.df = None
        self.state_arr = None
        self.action_arr = None
        self._raw_primary_ts = np.empty(0, dtype=np.float64)
        self._raw_high_ts = np.empty(0, dtype=np.float64)
        self._raw_high_paths = []
        self._raw_wrist_ts = np.empty(0, dtype=np.float64)
        self._raw_wrist_paths = []
        self._raw_puppet_ts = np.empty(0, dtype=np.float64)
        self._raw_puppet_paths = []
        self._raw_master_ts = np.empty(0, dtype=np.float64)
        self._raw_master_paths = []

    def stop(self):
        if self.is_playing:
            self.toggle_play()

    def toggle_play(self):
        if self.T <= 0:
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            interval = max(1, int(1000.0 / (self.fps * self.speed)))
            self.timer.setInterval(interval)
            self.timer.start()
            self.btn_play.setText("⏸ 暂停")
        else:
            self.timer.stop()
            self.btn_play.setText("▶ 播放")

    def _tick(self):
        nxt = self.cur_frame + 1
        if nxt >= self.T:
            if self.loop_cb.isChecked():
                nxt = 0
            else:
                self.toggle_play()
                return
        self._seek(nxt)

    def _seek_relative(self, delta):
        if self.T <= 0:
            return
        self._seek(max(0, min(self.T - 1, self.cur_frame + delta)))

    def _on_slider_moved(self, pos):
        self._seek(pos)

    def _on_speed(self, val):
        self.speed = val / 10.0
        self.speed_label.setText(f"{self.speed:.1f}x")
        if self.is_playing:
            self.timer.setInterval(max(1, int(1000.0 / (self.fps * self.speed))))

    def _read_raw_pos(self, paths: list[Path], idx: int) -> Optional[np.ndarray]:
        if idx < 0 or idx >= len(paths):
            return None
        try:
            pos = json.loads(paths[idx].read_text(encoding="utf-8")).get("position")
            if pos and len(pos) >= 8:
                return np.asarray(pos[:8], dtype=np.float64)
        except Exception:
            return None
        return None

    def _seek(self, frame_idx: int):
        if self.T == 0:
            return
        self.cur_frame = frame_idx

        if self._mode == "agilex_raw8":
            t = float(self._raw_primary_ts[frame_idx])
            rel_t = t - float(self._raw_primary_ts[0])
            hi = _nearest_index(self._raw_high_ts, t)
            if hi >= 0:
                img = cv2.imread(str(self._raw_high_paths[hi]))
                if img is not None:
                    self.cam_high.update_frame(img)
            wi = _nearest_index(self._raw_wrist_ts, t)
            if wi >= 0:
                img = cv2.imread(str(self._raw_wrist_paths[wi]))
                if img is not None:
                    self.cam_wrist.update_frame(img)

            self.slider.blockSignals(True)
            self.slider.setValue(frame_idx)
            self.slider.blockSignals(False)
            self.frame_label.setText(f"Frame: {frame_idx}/{self.T - 1}   {rel_t:.2f}s")

            pi = _nearest_index(self._raw_puppet_ts, t)
            mi = _nearest_index(self._raw_master_ts, t)
            q = self._read_raw_pos(self._raw_puppet_paths, pi)
            a = self._read_raw_pos(self._raw_master_paths, mi)
            if q is not None and a is not None:
                d = np.abs(q[:7] - a[:7])
                self.qpos_label.setText("puppet: " + " ".join(f"{v:+5.1f}" for v in q[:7]) + f"  g{q[7]:.1f}")
                self.action_label.setText("master: " + " ".join(f"{v:+5.1f}" for v in a[:7]) + f"  g{a[7]:.1f}")
                self.diff_label.setText("diff:   " + " ".join(f"{v:4.1f}" for v in d))
            return

        # LeRobot 模式
        if self.cap_wrist is not None:
            self.cap_wrist.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, fw = self.cap_wrist.read()
            if ok and fw is not None:
                self.cam_wrist.update_frame(fw)
        if self.cap_high is not None:
            self.cap_high.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, fh = self.cap_high.read()
            if ok and fh is not None:
                self.cam_high.update_frame(fh)
        self.slider.blockSignals(True)
        self.slider.setValue(frame_idx)
        self.slider.blockSignals(False)
        ts = float(self.df["timestamp"].iloc[frame_idx]) if self.df is not None else 0.0
        self.frame_label.setText(f"Frame: {frame_idx}/{self.T - 1}   {ts:.2f}s")
        if self.state_arr is not None and self.action_arr is not None:
            q = self.state_arr[frame_idx, :8]
            a = self.action_arr[frame_idx, :8]
            d = np.abs(q[:7] - a[:7])
            self.qpos_label.setText("qpos: " + " ".join(f"{v:+5.1f}" for v in q[:7]) + f"  g{q[7]:.1f}")
            self.action_label.setText("actn: " + " ".join(f"{v:+5.1f}" for v in a[:7]) + f"  g{a[7]:.1f}")
            self.diff_label.setText("diff: " + " ".join(f"{v:4.1f}" for v in d))

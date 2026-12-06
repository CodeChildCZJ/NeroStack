"""ReplayWidget: 同时支持 LeRobot (parquet + mp4) 与 B 格式 agilex_raw8 (JPG + JSON) 回放.
播放采用真实时间轴 (wall-clock) 驱动，2x / 4x / 8x 自动跳帧，倍速真实生效。"""
import json
import os
import time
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
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return np.empty(0, dtype=np.float64), []
    suf = suffix.lower()
    items: list[tuple[float, Path]] = []
    for ent in entries:
        name = ent.name
        if not name.lower().endswith(suf):
            continue
        try:
            items.append((float(name[:-len(suf)]), Path(ent.path)))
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
        self._cap_wrist_pos: int = -1
        self._cap_high_pos: int = -1
        self.df: Optional[pd.DataFrame] = None
        self.state_arr: Optional[np.ndarray] = None
        self.action_arr: Optional[np.ndarray] = None

        # B 格式按需读取索引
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
        self._play_t0: float = 0.0
        self._play_frame0: int = 0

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
        self.speed_slider.setMinimum(5)   # 0.5x
        self.speed_slider.setMaximum(80)  # 8.0x
        self.speed_slider.setValue(10)    # 1.0x
        self.speed_label = QLabel("1.0x")
        self.speed_label.setMinimumWidth(36)
        self.speed_slider.valueChanged.connect(self._on_speed)
        self.loop_cb = QCheckBox("循环")
        self.loop_cb.setChecked(True)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(6)
        ctrl_row.addWidget(self.btn_play)
        ctrl_row.addWidget(self.btn_prev)
        ctrl_row.addWidget(self.btn_next)
        ctrl_row.addSpacing(8)
        ctrl_row.addWidget(QLabel("倍速"))
        for spd in (0.5, 1.0, 2.0, 4.0, 8.0):
            pb = QPushButton(f"{spd:g}x")
            pb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            pb.setFixedWidth(40)
            pb.clicked.connect(lambda _c=False, s=spd: self.speed_slider.setValue(int(round(s * 10))))
            ctrl_row.addWidget(pb)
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

        # 固定 30 Hz UI 重绘时钟，按墙钟时间跳帧实现真实 0.5x ~ 8.0x 倍速
        self.timer = QTimer()
        self.timer.setInterval(33)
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
            self._cap_wrist_pos = 0
            self.fps = self.cap_wrist.get(cv2.CAP_PROP_FPS) or 30.0
        else:
            self.cam_wrist.clear_preview("无腕部视频")
        if mp4_high is not None and Path(mp4_high).exists():
            self.cap_high = cv2.VideoCapture(str(mp4_high))
            self._cap_high_pos = 0
        else:
            self.cam_high.clear_preview("无高位视频")
        self.slider.setMaximum(max(self.T - 1, 0))
        self.cur_frame = 0
        self._seek(0)

    def load_raw_episode(self, episode_dir: Path):
        """加载 B 格式 (agilex_raw8) episode 目录 (os.scandir 快速索引 + 按需读图)."""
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
        self._cap_wrist_pos = -1
        self._cap_high_pos = -1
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

    def _reanchor_clock(self):
        self._play_t0 = time.monotonic()
        self._play_frame0 = self.cur_frame

    def toggle_play(self):
        if self.T <= 0:
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            if self.cur_frame >= self.T - 1:
                self._seek(0)
            self._reanchor_clock()
            self.timer.start()
            self.btn_play.setText("⏸ 暂停")
        else:
            self.timer.stop()
            self.btn_play.setText("▶ 播放")

    def _tick(self):
        if self.T <= 0:
            return
        elapsed = max(0.0, time.monotonic() - self._play_t0)
        target = self._play_frame0 + int(elapsed * self.fps * self.speed)
        if target == self.cur_frame:
            return
        if target >= self.T:
            if self.loop_cb.isChecked():
                self._seek(0)
                self._reanchor_clock()
            else:
                self._seek(self.T - 1)
                self.toggle_play()
            return
        self._seek(target)

    def _seek_relative(self, delta):
        if self.T <= 0:
            return
        self._seek(max(0, min(self.T - 1, self.cur_frame + delta)))
        if self.is_playing:
            self._reanchor_clock()

    def _on_slider_moved(self, pos):
        self._seek(pos)
        if self.is_playing:
            self._reanchor_clock()

    def _on_speed(self, val):
        self.speed = val / 10.0
        self.speed_label.setText(f"{self.speed:.1f}x")
        if self.is_playing:
            self._reanchor_clock()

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

    @staticmethod
    def _read_mp4_frame(cap: cv2.VideoCapture, cur_pos: int, target_idx: int) -> tuple[Optional[np.ndarray], int]:
        """顺序读优先，跳过少量帧用 grab()，避免每帧 CAP_PROP_POS_FRAMES 关键帧全量重解。"""
        if target_idx == cur_pos:
            ok, frame = cap.read()
            return (frame if ok else None), cur_pos + 1
        if 0 < (target_idx - cur_pos) <= 4:
            for _ in range(target_idx - cur_pos):
                cap.grab()
            ok, frame = cap.read()
            return (frame if ok else None), target_idx + 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        return (frame if ok else None), target_idx + 1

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

            # 播放中且未展开关节轨迹时跳过磁盘 JSON 读取，提升高倍速流畅度
            if (not self.is_playing) or self.details.toggle.isChecked():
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
            fw, self._cap_wrist_pos = self._read_mp4_frame(self.cap_wrist, self._cap_wrist_pos, frame_idx)
            if fw is not None:
                self.cam_wrist.update_frame(fw)
        if self.cap_high is not None:
            fh, self._cap_high_pos = self._read_mp4_frame(self.cap_high, self._cap_high_pos, frame_idx)
            if fh is not None:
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

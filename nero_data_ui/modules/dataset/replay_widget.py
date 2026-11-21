"""ReplayWidget:双 mp4 + 进度条 + 控制 + 折叠 details.
Browser 内嵌 + 全屏弹窗共用此组件.
"""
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
from nero_data_ui.widgets.camera_view import CameraView
from nero_data_ui.widgets.collapsible import CollapsibleSection


class ReplayWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.cap_wrist: Optional[cv2.VideoCapture] = None
        self.cap_high: Optional[cv2.VideoCapture] = None
        self.df: Optional[pd.DataFrame] = None
        self.state_arr: Optional[np.ndarray] = None
        self.action_arr: Optional[np.ndarray] = None
        self.T = 0
        self.fps = 30.0
        self.cur_frame = 0
        self.is_playing = False
        self.speed = 1.0

        # ── UI ──────────────────────────────────────
        # 双视频
        self.cam_wrist = CameraView("WRIST")
        self.cam_high = CameraView("HIGH")
        cam_row = QHBoxLayout()
        cam_row.addWidget(self.cam_wrist, 1)
        cam_row.addWidget(self.cam_high, 1)

        # 进度条
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.sliderMoved.connect(self._on_slider_moved)
        self.frame_label = QLabel("Frame: 0/0  0.0s")

        # 控制按钮
        self.btn_play = QPushButton("⏯")
        self.btn_prev = QPushButton("⏮")
        self.btn_next = QPushButton("⏭")
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_prev.clicked.connect(lambda: self._seek_relative(-1))
        self.btn_next.clicked.connect(lambda: self._seek_relative(1))

        # speed + loop
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setMinimum(1)   # 0.1x
        self.speed_slider.setMaximum(80)  # 8.0x
        self.speed_slider.setValue(10)    # 1.0x
        self.speed_label = QLabel("1.0x")
        self.speed_slider.valueChanged.connect(self._on_speed)
        self.loop_cb = QCheckBox("Loop")
        self.loop_cb.setChecked(True)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(self.btn_play)
        ctrl_row.addWidget(self.btn_prev)
        ctrl_row.addWidget(self.btn_next)
        ctrl_row.addSpacing(20)
        ctrl_row.addWidget(QLabel("Speed:"))
        ctrl_row.addWidget(self.speed_slider, 1)
        ctrl_row.addWidget(self.speed_label)
        ctrl_row.addWidget(self.loop_cb)

        # 折叠详情
        self.details = CollapsibleSection("Details (qpos / action / diff)", expanded=False)
        details_layout = QHBoxLayout()
        details_layout.setContentsMargins(8, 4, 8, 4)
        self.qpos_label = QLabel("qpos: -")
        self.action_label = QLabel("action: -")
        self.diff_label = QLabel("diff: -")
        mono = "font-family: Consolas, 'Courier New', monospace; font-size: 11px;"
        self.qpos_label.setStyleSheet(mono + "color: #4ec9b0;")
        self.action_label.setStyleSheet(mono + "color: #b5cea8;")
        self.diff_label.setStyleSheet(mono + "color: #dcdcaa;")
        details_layout.addWidget(self.qpos_label, 1)
        details_layout.addWidget(self.action_label, 1)
        details_layout.addWidget(self.diff_label, 1)
        self.details.set_content_layout(details_layout)

        layout = QVBoxLayout(self)
        layout.addLayout(cam_row, 1)
        layout.addWidget(self.slider)
        layout.addWidget(self.frame_label)
        layout.addLayout(ctrl_row)
        layout.addWidget(self.details)

        # 播放 timer
        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)

    def load_episode(self, parquet_path: Path, mp4_wrist: Optional[Path], mp4_high: Optional[Path]):
        """加载新 episode."""
        self.stop()
        self._release()
        self.df = pd.read_parquet(parquet_path)
        self.state_arr = np.stack(self.df["observation.state"].values)
        self.action_arr = np.stack(self.df["action"].values)
        self.T = len(self.df)
        if mp4_wrist is not None and Path(mp4_wrist).exists():
            self.cap_wrist = cv2.VideoCapture(str(mp4_wrist))
            self.fps = self.cap_wrist.get(cv2.CAP_PROP_FPS) or 30.0
        if mp4_high is not None and Path(mp4_high).exists():
            self.cap_high = cv2.VideoCapture(str(mp4_high))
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

    def stop(self):
        if self.is_playing:
            self.toggle_play()

    def toggle_play(self):
        self.is_playing = not self.is_playing
        if self.is_playing:
            interval = max(1, int(1000.0 / (self.fps * self.speed)))
            self.timer.setInterval(interval)
            self.timer.start()
            self.btn_play.setText("⏸")
        else:
            self.timer.stop()
            self.btn_play.setText("⏯")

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
        self._seek(max(0, min(self.T - 1, self.cur_frame + delta)))

    def _on_slider_moved(self, pos):
        self._seek(pos)

    def _on_speed(self, val):
        self.speed = val / 10.0
        self.speed_label.setText(f"{self.speed:.1f}x")
        if self.is_playing:
            self.timer.setInterval(max(1, int(1000.0 / (self.fps * self.speed))))

    def _seek(self, frame_idx: int):
        if self.T == 0:
            return
        self.cur_frame = frame_idx
        # 读视频帧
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
        # 更新进度
        self.slider.blockSignals(True)
        self.slider.setValue(frame_idx)
        self.slider.blockSignals(False)
        ts = float(self.df["timestamp"].iloc[frame_idx]) if self.df is not None else 0.0
        self.frame_label.setText(f"Frame: {frame_idx}/{self.T-1}  {ts:.2f}s")
        # qpos/action overlay
        if self.state_arr is not None and self.action_arr is not None:
            q = self.state_arr[frame_idx, :8]
            a = self.action_arr[frame_idx, :8]
            d = np.abs(q[:7] - a[:7])
            self.qpos_label.setText("qpos: " + " ".join(f"{v:+5.1f}" for v in q[:7]) + f"  g{q[7]:.1f}")
            self.action_label.setText("actn: " + " ".join(f"{v:+5.1f}" for v in a[:7]) + f"  g{a[7]:.1f}")
            self.diff_label.setText("diff: " + " ".join(f"{v:4.1f}" for v in d))

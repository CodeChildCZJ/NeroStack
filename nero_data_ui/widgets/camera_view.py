# nero_data_ui/widgets/camera_view.py
"""CameraView: rounded camera frame with corner title badge and recording highlight."""
from typing import Optional
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QSizePolicy

from nero_data_ui.app.theme import COLORS


class CameraView(QLabel):
    def __init__(self, title: str = ""):
        super().__init__()
        self._title = title
        self._recording = False
        self._last_rgb: Optional[np.ndarray] = None

        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText(f"{title}\n等待画面..." if title else "等待画面...")

        # Corner badge overlay
        self._badge = QLabel(title, self)
        self._badge.setVisible(bool(title))
        self._badge.move(10, 10)
        self._badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self._apply_frame_style()

    def _apply_frame_style(self):
        col = COLORS["cam_rec_border"] if self._recording else COLORS["cam_idle_border"]
        width = 2 if self._recording else 1
        self.setStyleSheet(
            f"border: {width}px solid {col}; border-radius: 8px; "
            f"background-color: {COLORS['cam_bg']}; color: {COLORS['muted']}; "
            f"font-size: 13px;"
        )
        if self._recording:
            self._badge.setText(f"● REC · {self._title}" if self._title else "● REC")
            self._badge.setStyleSheet(
                f"background-color: rgba(218, 54, 51, 0.88); color: #ffffff; "
                f"border: none; border-radius: 4px; padding: 2px 8px; "
                f"font-size: 11px; font-weight: 700;"
            )
        else:
            self._badge.setText(self._title)
            self._badge.setStyleSheet(
                "background-color: rgba(15, 18, 23, 0.72); color: #e6edf3; "
                "border: 1px solid rgba(255, 255, 255, 0.14); border-radius: 4px; "
                "padding: 2px 8px; font-size: 11px; font-weight: 600;"
            )
        self._badge.adjustSize()

    def update_frame(self, bgr: Optional[np.ndarray]):
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        # Keep ref + deep copy so QImage never sees a dangling buffer.
        self._last_rgb = np.ascontiguousarray(bgr[..., ::-1])
        qimg = QImage(
            self._last_rgb.data, w, h, w * 3, QImage.Format.Format_RGB888
        ).copy()
        target = self.contentsRect().size()
        if target.width() <= 0 or target.height() <= 0:
            target = self.size()
        pix = QPixmap.fromImage(qimg).scaled(
            target, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.setPixmap(pix)

    def set_recording(self, on: bool):
        self._recording = bool(on)
        self._apply_frame_style()

    def clear_preview(self, msg: str = "已停止"):
        self.clear()
        self._last_rgb = None
        self._recording = False
        self.setText(f"{self._title}\n{msg}" if self._title else msg)
        self._apply_frame_style()

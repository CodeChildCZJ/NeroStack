# nero_data_ui/widgets/camera_view.py
"""CameraView:QLabel 包装,BGR ndarray → QImage 显示."""
from typing import Optional
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel

from nero_data_ui.app.theme import COLORS


class CameraView(QLabel):
    def __init__(self, title: str = ""):
        super().__init__()
        self.setMinimumSize(320, 240)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText(f"[{title}] no frame yet")
        self.setStyleSheet(
            f"border: 2px solid {COLORS['cam_idle_border']};"
            f" background: {COLORS['cam_bg']};"
        )
        self._title = title
        # S7: 持上一帧 RGB 引用,防 QImage 悬空指针(详见 update_frame 注释)
        self._last_rgb: Optional[np.ndarray] = None

    def update_frame(self, bgr: Optional[np.ndarray]):
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        # S7: 持引用 + QImage.copy() 双保险。
        # 老代码用局部 rgb,出函数 refcount=0 被 GC,QImage 持悬空 ndarray.data 指针,
        # 靠 QPixmap.fromImage 内部 copy 救了但偶发花屏。改成 self._last_rgb 持引用,
        # 再调 .copy() 强制 QImage 自己持一份(双重防御也很便宜,RGB888 320*240 才 230KB)。
        self._last_rgb = np.ascontiguousarray(bgr[..., ::-1])   # BGR → RGB,持引用
        qimg = QImage(
            self._last_rgb.data, w, h, w * 3, QImage.Format.Format_RGB888
        ).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.setPixmap(pix)

    def set_recording(self, on: bool):
        col = COLORS["cam_rec_border"] if on else COLORS["cam_idle_border"]
        self.setStyleSheet(f"border: 2px solid {col}; background: {COLORS['cam_bg']};")

    def clear_preview(self, msg: str = "(已停止)"):
        """清掉最后一帧 QPixmap + 显示提示文字。

        CamCalib._CamSlot.stop_preview 后画面仍残留最后一帧静态图,看着像还在跑,
        所以 stop_preview 末尾调这个清画面。先 clear() 释放 QPixmap,再 setText 覆盖,
        最后置灰边框/背景 + 斜体 表明 idle。同时把 _last_rgb 释放,避免 stop 后还持图占内存。
        """
        self.clear()  # 清 QPixmap
        self._last_rgb = None
        self.setText(msg)
        self.setStyleSheet(
            "border: 2px solid #444; background: #1a1a1a; color: #888;"
            "font-style: italic;"
        )

"""回放相机: 读录制 mp4 (1280x480, 左 high 右 wrist) 的半幅。

对标: LeRobot cameras/opencv 的 read 语义 + ros2 bag play 的图像回放。
差异: 每次 read 懒解码下一帧 (只缓存最近一帧, 不整段进内存; 到末尾继续返回最后帧), 不看墙钟; cv2 解码为 BGR, 转 RGB 输出;
     t_capture = 帧序号 / fps, seq = 同一 0-based 帧序号, 文件缺失 -> CameraError。
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from realstack.core.errors import CameraError
from realstack.core.types import Image, Stamped
from realstack.hw.base import camera_registry


@camera_registry.register("replay")
class ReplayCamera:
    def __init__(self, name: str, mp4_path, side: Literal["left", "right"], cfg=None, **_):
        if side not in ("left", "right"):
            raise CameraError(f"side must be left/right, got {side!r}")
        self.name = name
        self.path = Path(mp4_path)
        self.side = side
        self._cap: cv2.VideoCapture | None = None
        self._last: np.ndarray | None = None  # 最近解码的一帧 (RGB 半幅)
        self._fps = 30.0
        self._i = 0  # 下一帧的 0-based 序号

    def open(self) -> None:
        if not self.path.is_file():
            raise CameraError(f"replay video not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise CameraError(f"cannot open replay video: {self.path}")
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._cap = cap
        self._last = None
        self._i = 0

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self._last = None

    def read(self) -> Stamped[Image]:
        if self._cap is None:
            raise CameraError(f"camera {self.name} has no frame (not opened)")
        i = self._i
        ok, f = self._cap.read()
        if ok:
            w = f.shape[1] // 2
            half = f[:, :w] if self.side == "left" else f[:, w:]
            self._last = np.ascontiguousarray(half[..., ::-1])  # BGR->RGB
        elif self._last is None:
            raise CameraError(f"replay video has no frames: {self.path}")
        # 播完后继续返回最后一帧; 序号停在最后一帧的 0-based 索引
        if ok:
            self._i += 1
        else:
            i = self._i - 1
        t = i / self._fps
        return Stamped(Image(rgb=self._last, camera=self.name), t_capture=t, t_receive=t, seq=i)

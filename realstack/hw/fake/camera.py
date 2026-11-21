"""假相机。

对标: LeRobot cameras/opencv 的 read 语义 (取最新帧) + 测试用 mock camera。
差异: 输入帧按 BGR 约定, 内部转 RGB (与真相机同口径); 每帧带 t_capture (注入 Clock); stall() 模拟卡死/掉线。
"""
from __future__ import annotations

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import CameraError
from realstack.core.types import DepthImage, Image, Stamped
from realstack.hw.base import camera_registry


@camera_registry.register("fake")
class FakeCamera:
    def __init__(self, name: str | None = None, frames: list[np.ndarray] | None = None,
                 clock: Clock | None = None, cfg=None, **_):
        self.name = name or cfg.name
        self.clock = clock or MonotonicClock()
        if frames is None:
            h, w = (cfg.height, cfg.width) if cfg is not None else (48, 64)
            frames = [np.zeros((h, w, 3), np.uint8)]
        self._frames = [np.ascontiguousarray(np.asarray(f, np.uint8)[..., ::-1]) for f in frames]  # BGR->RGB
        self._i = 0
        self._opened = False
        self._stalled = False
        self._last: Stamped | None = None
        self._seq = 0

    def open(self) -> None:
        self._opened = True

    def close(self) -> None:
        self._opened = False

    def stall(self) -> None:
        self._stalled = True

    def read(self) -> Stamped[Image]:
        if self._stalled and self._last is not None:
            return self._last
        if not self._opened:
            raise CameraError(f"camera {self.name} has no frame (not opened)")
        t = self.clock.now()
        img = Image(rgb=self._frames[self._i % len(self._frames)], camera=self.name)
        self._i += 1
        self._seq += 1
        self._last = Stamped(img, t_capture=t, t_receive=t, seq=self._seq)
        return self._last


@camera_registry.register("fake_depth")
class FakeDepthCamera(FakeCamera):
    """假深度相机 (2026-11-11 加, 测 Orbbec 深度通路): 彩色同 FakeCamera; 每 depth_every 次 read() 出一帧新深度
    (模拟 DCW 深度帧率 < 彩色), 深度第 k 帧 = 常数 k mm (可自校验), t_capture = 出深度那次 read 的时刻。
    camera_meta() 返回固定内参 (K 按彩色尺寸)。depth_stall() 让深度停在最后一帧 (彩色照常)。"""

    def __init__(self, name: str | None = None, frames: list[np.ndarray] | None = None, clock: Clock | None = None,
                 cfg=None, depth_every: int = 3, meta: dict | None = None, **kw):
        super().__init__(name=name, frames=frames, clock=clock, cfg=cfg, **kw)
        self.depth_every = max(1, int(depth_every))
        self._dlast: Stamped | None = None
        self._dseq = 0
        self._dstalled = False
        h, w = self._frames[0].shape[:2]
        self._meta = meta if meta is not None else {
            "backend": "fake_depth", "camera": self.name, "serial": "FAKE0001", "width": w, "height": h,
            "K": [[500.0, 0.0, w / 2], [0.0, 500.0, h / 2], [0.0, 0.0, 1.0]], "depth_unit": "mm",
            "depth_scale_m": 0.001, "depth_aligned_to": "color", "extrinsic": None}

    def depth_stall(self) -> None:
        self._dstalled = True

    def read(self) -> Stamped[Image]:
        st = super().read()
        if not self._dstalled and (st.seq - 1) % self.depth_every == 0 and st.seq != getattr(self, "_dsrc", None):
            self._dsrc = st.seq
            self._dseq += 1
            h, w = st.value.rgb.shape[:2]
            self._dlast = Stamped(DepthImage(np.full((h, w), self._dseq % 65536, np.uint16), self.name),
                                  t_capture=st.t_capture, t_receive=st.t_capture, seq=self._dseq)
        return st

    def read_depth(self):
        if self._dlast is None:
            raise CameraError(f"camera {self.name} has no depth frame")
        return self._dlast

    def camera_meta(self) -> dict | None:
        return dict(self._meta)

"""OpenCV 相机: 后台抓帧线程 + 每帧时间戳 + 自重连。

对标: LeRobot cameras/opencv (后台线程 async_read, 按 index 打开) + 旧 data_pipeline/core/cam_streamer.py
     (预热 30 帧 / BUFFERSIZE=1 / grab+retrieve 配对 / 连续 30 次失败判断连)。
差异: 每帧带 t_capture (grab 成功时 clock.now()); 重连由本线程每 1s 自行重开, 不依赖 UI 定时器;
     frame 计数 seq 重连不清零; 断连期间 read() 仍返回最后一帧 (t_capture 不前进, 陈旧判断交调用方);
     BGR->RGB 在此完成; open() 打不开 -> CameraError; open() 等到第一帧 (<= first_frame_timeout_s) 才返回,
     超时 -> CameraError (= LeRobot connect() 里 warmup 读帧后才算连上);
     可选 on_frame 回调 (抓帧线程里每帧一次, 常驻相机服务 apps/cam_service.py 用它写共享内存)。
"""
from __future__ import annotations

import logging
import sys
import threading
from typing import Any, Callable

import cv2
import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import CameraError, ConfigError
from realstack.core.types import Image, Stamped
from realstack.hw.base import camera_registry
from realstack.hw.cameras.mapping import resolve_camera_indices

log = logging.getLogger(__name__)

WARMUP_FRAMES = 30
FAIL_THRESHOLD = 30
RECONNECT_INTERVAL_S = 1.0
FIRST_FRAME_TIMEOUT_S = 3.0  # 上机实测 (2026-11-10): open 返回后立刻 snapshot, wrist 还没出第一帧 -> run 启动即挂


def _default_factory(index: int, backend: int):
    return cv2.VideoCapture(index, backend)


def _backend_flag(name: str) -> int:
    if name == "auto":
        name = "dshow" if sys.platform == "win32" else "v4l2"
    if name == "dshow":
        return cv2.CAP_DSHOW
    if name == "v4l2":
        return cv2.CAP_V4L2
    raise ConfigError(f"未知相机 backend '{name}' (应为 auto/dshow/v4l2)")


@camera_registry.register("opencv")
class OpenCVCamera:
    def __init__(self, name: str | None = None, cfg=None, clock: Clock | None = None,
                 capture_factory: Callable[[int, int], Any] = _default_factory,
                 index: int | None = None, hw=None,
                 reconnect_interval: float = RECONNECT_INTERVAL_S,
                 first_frame_timeout_s: float = FIRST_FRAME_TIMEOUT_S,
                 on_frame: Callable[[np.ndarray, float, int], None] | None = None, **_):
        self.cfg = cfg
        # on_frame(rgb, t_capture, seq): 每出一帧在抓帧线程里回调一次 (常驻相机服务用它零等待写共享内存);
        # 回调异常只记日志, 不影响抓帧。默认 None = 旧行为。
        self._on_frame = on_frame
        self.on_frame_errors = 0
        self.name = name or cfg.name
        self.clock = clock or MonotonicClock()
        self._factory = capture_factory
        self._index = index
        self._hw = hw  # HardwareCfg, cfg.index 为空时用来查映射文件
        self._reconnect_interval = reconnect_interval
        self._first_frame_timeout_s = first_frame_timeout_s
        self._first = threading.Event()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap = None
        self._last: tuple[np.ndarray, float, int] | None = None  # (rgb, t_capture, seq)
        self._seq = 0  # 重连不清零
        self.drop_count = 0
        self.reconnect_attempts = 0
        self.reconnect_success_count = 0
        self.disconnected = False

    # ---- lifecycle ----
    def _resolve_index(self) -> int:
        if self._index is not None:
            return self._index
        if self.cfg is not None and self.cfg.index is not None:
            return int(self.cfg.index)
        if self._hw is None:
            raise ConfigError(f"相机 '{self.name}' 无 index 且无 HardwareCfg 可查映射")
        return resolve_camera_indices(self._hw, adaptive=True)[self.name]

    def _backend(self) -> int:
        return _backend_flag(self.cfg.backend if self.cfg is not None else "auto")

    def _try_open_cap(self, index: int):
        try:
            cap = self._factory(index, self._backend())
        except ConfigError:
            raise
        except Exception as e:
            raise CameraError(f"相机 '{self.name}' index={index} 打开异常: {e!r}") from e
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            return None
        if self.cfg is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
            cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 驱动只缓存一帧, grab() 拿最新
        except Exception:
            pass
        for _ in range(WARMUP_FRAMES):  # DaBai 冷启动曝光未收敛
            cap.grab()
            cap.retrieve()
        return cap

    def open(self) -> None:
        if self._thread is not None:
            return
        self._index = self._resolve_index()
        self._release_cap()  # 防止重开泄漏上一个 capture
        cap = self._try_open_cap(self._index)
        if cap is None:
            raise CameraError(f"无法打开相机 index={self._index} ({self.name})")
        self._cap = cap
        self.disconnected = False  # 重置会话状态 (close 后重开)
        self.drop_count = 0
        self.reconnect_attempts = 0
        self.reconnect_success_count = 0
        with self._lock:
            self._last = None
        self._first.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"Cam[{self.name}]")
        self._thread.start()
        if self._first_frame_timeout_s > 0 and not self._first.wait(self._first_frame_timeout_s):
            self.close()
            raise CameraError(f"相机 '{self.name}' index={self._index} 打开后 {self._first_frame_timeout_s:.1f}s "
                              f"内没有出第一帧")

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                # 抓帧线程还在用 capture: 不释放 (避免并发 release), 保留 _thread 防止 open() 起第二个线程
                log.error("相机 '%s' 抓帧线程 join 超时, 保留 capture 不释放", self.name)
                return
            self._thread = None
        self._release_cap()

    def read(self) -> Stamped[Image]:
        with self._lock:
            last = self._last
        if last is None:
            raise CameraError(f"相机 '{self.name}' 还没有任何帧")
        rgb, t_cap, seq = last
        return Stamped(Image(rgb, self.name), t_capture=t_cap, t_receive=self.clock.now(), seq=seq)

    # ---- thread ----
    def _release_cap(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _loop(self):
        fails = 0
        while not self._stop.is_set():
            if self.disconnected:
                if self._stop.wait(self._reconnect_interval):
                    break
                self.reconnect_attempts += 1
                try:
                    cap = self._try_open_cap(self._index)
                except Exception:
                    cap = None
                if cap is not None:
                    self._cap = cap
                    self.disconnected = False
                    self.reconnect_success_count += 1
                    fails = 0
                continue
            ok, rgb, t = False, None, 0.0
            try:  # 整帧迭代 (含 BGR->RGB) 任何异常都算一次失败, 不让线程静默死亡
                if self._cap.grab():
                    t = self.clock.now()
                    ok, frame = self._cap.retrieve()
                    if ok and frame is not None:
                        rgb = np.ascontiguousarray(frame[..., ::-1])  # BGR->RGB
                    else:
                        ok = False
            except Exception:
                ok = False
            if ok:
                fails = 0
                self._seq += 1
                with self._lock:
                    self._last = (rgb, t, self._seq)
                self._first.set()
                if self._on_frame is not None:
                    try:
                        self._on_frame(rgb, t, self._seq)
                    except Exception:  # noqa: BLE001 — 下游 (共享内存写者) 坏了不能拖死抓帧线程
                        self.on_frame_errors += 1
                        if self.on_frame_errors == 1:  # 只记第一次, 否则 30 Hz 刷屏
                            log.exception("相机 '%s' on_frame 回调异常 (之后同类异常只计数)", self.name)
            else:
                self.drop_count += 1
                fails += 1
                if fails >= FAIL_THRESHOLD:
                    self._release_cap()
                    self.disconnected = True
                    fails = 0
                else:
                    self._stop.wait(0.005)

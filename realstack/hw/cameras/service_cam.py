"""相机服务客户端: 从常驻相机服务 (`python -m realstack cam-service`) 的共享内存取帧, 对外是普通 Camera。

对标: ROS 2 image_transport 订阅端 (只取最新帧, 发布端是谁不关心) + LeRobot cameras 的 Camera 接口
     (connect 等首帧 / async_read 取最新 / disconnect)。
差异: 不打开设备, 只 attach 共享内存 (open 毫秒级, 不受 Windows DirectShow 独占限制, 多个进程可同时用);
     语义对齐 OpenCVCamera (hw/cameras/opencv_cam.py), 调用方不用区分:
       * open(): 没有服务 (段不存在 / 已停) -> CameraError; 尺寸与 CameraCfg 不符 -> CameraError (fail fast, 不在下游
         契约里才炸); 等首帧 <= first_frame_timeout_s (3 s) 否则 CameraError;
       * read(): 最新帧 Stamped, t_capture = 服务抓帧时刻 (perf_counter, 全系统时基), t_receive = 本进程 clock.now(),
         seq = 服务 seq (服务重启后不回退: 续接);
       * 服务心跳停 > heartbeat_timeout_s (1 s) / 服务退出 / 服务那边相机断连 -> disconnected=True, read() 仍返回最后
         一帧 (t_capture 不前进, 陈旧判断交调用方, 同 OpenCVCamera 断连语义); 服务恢复 (Windows: 新服务接管同名段;
         Linux: 每 reattach_interval_s 重新 attach) 后自动续上, reconnect_success_count += 1;
       * close(): 只断开自己 (关本进程句柄), 不影响服务和其他读者。
     深度 (2026-11-11 加, 默认关): 只有 hardware.depth.enabled 且本相机在 hardware.depth.cameras 里才 attach 深度段
     `<前缀><名>__depth` + 读 `<前缀><名>__meta.json` (内参); 服务没提供 -> open() 就 CameraError (fail fast: 要深度
     的采集不能悄悄录成没深度); read_depth() / camera_meta() 语义同 read() (最新一帧, 服务停了返回最后一帧)。
     depth 关时这两个方法一个抛 CameraError、一个返回 None, 不碰任何深度段 (= 旧行为)。
"""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import CameraError
from realstack.core.types import DepthImage, Image, Stamped
from realstack.hw.base import camera_registry
from realstack.hw.cameras.shm import (HEARTBEAT_STALE_S, ShmFrame, ShmFrameReader, depth_segment_camera, read_meta,
                                      segment_name)

FIRST_FRAME_TIMEOUT_S = 3.0  # 同 OpenCVCamera
REATTACH_INTERVAL_S = 1.0

HINT = ("先起服务: python -m realstack cam-service (或 --set hardware.camera_source=direct 直连相机, "
        "但服务开着时直连会打不开: 相机被它独占)")
DEPTH_HINT = ("要深度就用 orbbec_v1 环境、同一 profile、同样的 --set hardware.depth.* 重起服务: "
              "D:\\anaconda\\envs\\orbbec_v1\\python.exe -m realstack cam-service --set hardware.depth.enabled=true "
              "(见 docs/orbbec_depth_design.md); 不要深度就别给 hardware.depth.enabled")


@camera_registry.register("service")
class ServiceCamera:
    def __init__(self, name: str | None = None, cfg=None, clock: Clock | None = None, hw=None, *,
                 first_frame_timeout_s: float = FIRST_FRAME_TIMEOUT_S,
                 heartbeat_timeout_s: float = HEARTBEAT_STALE_S,
                 reattach_interval_s: float = REATTACH_INTERVAL_S,
                 prefix: str | None = None, time_fn: Callable[[], float] = time.perf_counter, **_):
        self.cfg = cfg
        self.name = name or cfg.name
        self.clock = clock or MonotonicClock()
        self._hw = hw  # index 由服务那边的映射决定; 只用来看本相机要不要深度 (hardware.depth)
        self._want_depth = bool(hw is not None and hw.depth_enabled_for(self.name))
        self._dreader: ShmFrameReader | None = None
        self._dlatest: int | None = None
        self._dlast: tuple[np.ndarray, float, int] | None = None   # (mm (H,W) uint16, t_capture, seq)
        self._meta: dict | None = None
        self._first_frame_timeout_s = float(first_frame_timeout_s)
        self._hb_timeout = float(heartbeat_timeout_s)
        self._reattach_interval = float(reattach_interval_s)
        self._prefix = prefix
        self._time = time_fn
        self._lock = threading.Lock()  # read() 可能被多个线程调 (UI 预览定时器 + 录制线程), 状态都在锁里改
        self._reader: ShmFrameReader | None = None
        self._latest: int | None = None            # 上次取到的发布计数 (判断有没有新帧, 不重复拷贝)
        self._last: tuple[np.ndarray, float, int] | None = None  # (rgb, t_capture, seq)
        self._last_raw_seq: int | None = None
        self._was_alive = False
        self._next_reattach = 0.0
        self.service_pid: int | None = None
        self.drop_count = 0  # 与 OpenCVCamera 同名属性 (UI health 读); 服务端丢帧不在这里统计
        self.reconnect_attempts = 0
        self.reconnect_success_count = 0

    # ---- lifecycle ----
    def _attach(self) -> ShmFrameReader:
        seg = segment_name(self.name, self._prefix)
        try:
            return ShmFrameReader(self.name, prefix=self._prefix, time_fn=self._time)
        except FileNotFoundError:
            raise CameraError(f"相机 '{self.name}': 没有相机服务在跑 (共享内存 {seg} 不存在); {HINT}") from None
        except (OSError, ValueError) as e:
            raise CameraError(f"相机 '{self.name}': 打开共享内存 {seg} 失败: {e!r}") from e

    def _check_geometry(self, r: ShmFrameReader) -> None:
        if self.cfg is None:
            return
        want = (int(self.cfg.height), int(self.cfg.width), 3)
        if r.shape != want:
            raise CameraError(f"相机 '{self.name}': 服务给的帧是 {r.shape[1]}x{r.shape[0]}x{r.shape[2]}, 本进程配置要 "
                              f"{want[1]}x{want[0]}x3 (hardware.cameras 的 width/height); 用同一 profile 起服务, "
                              "或改配置")

    def open(self) -> None:
        with self._lock:
            self._open_locked()

    def _open_locked(self) -> None:
        if self._reader is not None:
            return
        r = self._attach()
        try:
            self._check_geometry(r)
            if not r.alive(self._hb_timeout):
                info = r.info()
                why = "已退出" if info.closed else f"心跳 {r.heartbeat_age():.1f}s 没动 (pid {info.pid} 卡死或被杀)"
                raise CameraError(f"相机 '{self.name}': 相机服务{why}; {HINT}")
            deadline = self._time() + self._first_frame_timeout_s
            fr = r.read()
            while fr is None:
                if self._time() > deadline:
                    raise CameraError(f"相机 '{self.name}': 相机服务 {self._first_frame_timeout_s:.1f}s 内没有出第一帧")
                time.sleep(0.005)
                fr = r.read()
            dr, dfr, meta = self._open_depth(r) if self._want_depth else (None, None, None)
        except BaseException:
            r.close()
            raise
        self._dreader, self._dlatest, self._dlast, self._meta = dr, None, None, meta
        if dfr is not None:
            self._take_depth(dfr)
        self._reader = r
        self.service_pid = r.pid
        self._last_raw_seq = None
        self._last = None
        self._latest = None
        self._was_alive = True
        self._take(fr)

    def _open_depth(self, r: ShmFrameReader):
        """attach 深度段 + 等首帧深度 + 读内参。任何一步不成 -> CameraError (调用方关彩色读者)。"""
        dname = depth_segment_camera(self.name)
        seg = segment_name(dname, self._prefix)
        try:
            dr = ShmFrameReader(dname, prefix=self._prefix, time_fn=self._time)
        except FileNotFoundError:
            raise CameraError(f"相机 '{self.name}': profile 要深度 (hardware.depth), 但相机服务 (pid {r.pid}) 没提供 "
                              f"深度共享内存 {seg}; {DEPTH_HINT}") from None
        except (OSError, ValueError, CameraError) as e:
            raise CameraError(f"相机 '{self.name}': 打开深度共享内存 {seg} 失败: {e!r}") from e
        try:
            if dr.dtype != np.uint16 or dr.shape[2] != 1 or dr.shape[:2] != r.shape[:2]:
                raise CameraError(f"相机 '{self.name}': 深度段 {seg} 是 {dr.shape} {dr.dtype}, 要 "
                                  f"{r.shape[:2] + (1,)} uint16 (对齐到彩色)")
            deadline = self._time() + self._first_frame_timeout_s
            fr = dr.read()
            while fr is None:
                if self._time() > deadline:
                    raise CameraError(f"相机 '{self.name}': 相机服务 {self._first_frame_timeout_s:.1f}s 内没有出深度帧")
                time.sleep(0.005)
                fr = dr.read()
            meta = read_meta(self.name, dr.instance, self._prefix)
            if meta is None:
                raise CameraError(f"相机 '{self.name}': 相机服务没写内参元数据 (或是上一个服务留下的旧文件); "
                                  f"{DEPTH_HINT}")
        except BaseException:
            dr.close()
            raise
        return dr, fr, meta

    def close(self) -> None:
        with self._lock:
            r, self._reader = self._reader, None
            if r is not None:
                r.close()
            dr, self._dreader = self._dreader, None
            if dr is not None:
                dr.close()

    # ---- depth ----
    def read_depth(self) -> Stamped[DepthImage]:
        """最新深度 (uint16 mm, 对齐到彩色); 本相机没开深度 / 从未有 -> CameraError。"""
        with self._lock:
            if not self._want_depth:
                raise CameraError(f"相机 '{self.name}' 没开深度 (hardware.depth)")
            dr = self._dreader
            if dr is not None:
                fr = dr.read(since=self._dlatest)
                if fr is not None:
                    self._take_depth(fr)
            last = self._dlast
        if last is None:
            raise CameraError(f"相机 '{self.name}' (服务) 还没有深度帧" + ("" if dr is not None else " (未 open)"))
        mm, t, seq = last
        return Stamped(DepthImage(mm, self.name), t_capture=t, t_receive=self.clock.now(), seq=seq)

    def camera_meta(self) -> dict | None:
        """服务写的静态元数据 (内参 K / 畸变 / D2C / 序列号); 没开深度 -> None。"""
        with self._lock:
            return None if self._meta is None else dict(self._meta)

    def _take_depth(self, fr: ShmFrame) -> None:
        self._dlatest = fr.latest
        self._dlast = (fr.data[..., 0], fr.t_capture, fr.seq)

    # ---- state ----
    @property
    def disconnected(self) -> bool:
        """服务心跳超时 / 服务已退出 / 服务那边相机断连。未 open -> False (同 OpenCVCamera 初值)。"""
        with self._lock:
            r = self._reader
            if r is None:
                return False
            return not self._observe(r)

    def _observe(self, r: ShmFrameReader) -> bool:
        """当前是否正常 (服务活着且相机没断); 断 -> 好 的跳变计一次 reconnect_success_count (UI 发 cam_reconnected)。"""
        ok = r.alive(self._hb_timeout) and not r.src_disconnected
        if ok and not self._was_alive:
            self.reconnect_success_count += 1
            self.service_pid = r.pid
        self._was_alive = ok
        return ok

    def read(self) -> Stamped[Image]:
        with self._lock:
            r = self._reader
            if r is not None:
                self._refresh(r)
            last = self._last
        if last is None:
            raise CameraError(f"相机 '{self.name}' (服务) 还没有任何帧" + ("" if r is not None else " (未 open)"))
        rgb, t_cap, seq = last
        return Stamped(Image(rgb, self.name), t_capture=t_cap, t_receive=self.clock.now(), seq=seq)

    # ---- internals ----
    def _take(self, fr: ShmFrame) -> None:
        """记下新帧; seq = 服务 seq, 服务重启 (seq 回退) 时续接成单调递增。"""
        prev_raw, prev = self._last_raw_seq, self._last
        if prev is None or prev_raw is None:
            seq = fr.seq
        elif fr.seq > prev_raw:
            seq = prev[2] + (fr.seq - prev_raw)
        elif fr.seq == prev_raw:
            seq = prev[2]
        else:
            seq = prev[2] + 1
        self._last_raw_seq = fr.seq
        self._latest = fr.latest
        self._last = (fr.rgb, fr.t_capture, seq)

    def _refresh(self, r: ShmFrameReader) -> None:
        if not r.alive(self._hb_timeout):
            r = self._maybe_reattach(r)
        self._observe(r)
        fr = r.read(since=self._latest)
        if fr is not None:
            self._take(fr)

    def _maybe_reattach(self, r: ShmFrameReader) -> ShmFrameReader:
        """服务停了: 每 reattach_interval_s 试着重新 attach 一次 (Linux 新服务建的是新段; Windows 新服务接管同名段,
        旧句柄自己就能看到恢复, 这里 attach 到的还是同一段, 不换)。"""
        now = self._time()
        if now < self._next_reattach:
            return r
        self._next_reattach = now + self._reattach_interval
        self.reconnect_attempts += 1
        try:
            new = ShmFrameReader(self.name, prefix=self._prefix, time_fn=self._time)
        except (FileNotFoundError, CameraError, OSError, ValueError):
            return r
        if new.instance == r.instance or not new.alive(self._hb_timeout) or new.shape != r.shape:
            new.close()
            return r
        r.close()
        self._reader = new
        self._latest = None
        if self._want_depth:  # 新服务 (Linux 新段): 深度段 / 内参也换成新的; 换不上就保留旧的 (read_depth 返回最后一帧)
            try:
                dr, dfr, meta = self._open_depth(new)
            except CameraError:
                pass
            else:
                if self._dreader is not None:
                    self._dreader.close()
                self._dreader, self._dlatest, self._meta = dr, None, meta
                self._take_depth(dfr)
        return new

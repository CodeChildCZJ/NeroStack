"""相机后台抓帧线程.每路相机一个线程,主循环 .snapshot() 拿最新帧.

DaBai DCW 通过 cv2.VideoCapture(index, CAP_DSHOW) 取 BGR,640x480,物理上限 30fps.
即使 fps 设 50,实际相机帧率仍是 ~30 (会被驱动 cap),所以高频主循环里
图像会重复出现(stale)— 这是物理限制,只能用 snapshot age_ms 监控.

Patch 3: 预热改成 30 帧 (DaBai 冷启动前 5 帧曝光没收敛).
Patch 7: cap.grab()+cap.retrieve() 配对 + BUFFERSIZE=1,
         防 Windows DSHOW 驱动从 OS buffer 拿旧帧.

C1 (2026-06-04): USB cam 自动重连
  - 连续 FAIL_THRESHOLD(30 次, ~1s) grab/retrieve 失败 → 标 _disconnected = True,
    关 cap 但不退线程,_loop 进 sleep 等 try_reopen
  - HardwareManager 5s 一次 timer 调 try_reopen() (从主线程),持锁重建 cap
  - 关键: frame_count 不重置,frame_idx 继续累加(LiveView A1 stale 检测靠
    frame_idx 单调递增判断有没有新帧;重置会让 A1 误判为新帧)
"""
import threading
import time
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np


@dataclass
class FrameSnapshot:
    rgb: Optional[np.ndarray] = None        # (H, W, 3) uint8 BGR  (OpenCV 原生,主循环负责转 RGB 落盘)
    capture_ts: float = 0.0                 # monotonic 时间戳
    frame_idx: int = -1


class CamStreamer:
    """单个 USB 相机后台抓帧."""

    WARMUP_FRAMES = 30
    # 连续 grab/retrieve 失败超过这个数 → 视为 USB 断开
    # 30 次 ~= 1s (主循环每帧 ~33ms)
    FAIL_THRESHOLD = 30

    def __init__(self, cam_index: int, name: str, width: int = 640, height: int = 480, fps: int = 30):
        self.cam_index = cam_index
        self.name = name
        self.width = width
        self.height = height
        self.fps = fps
        self._snap = FrameSnapshot()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.frame_count = 0
        self.drop_count = 0
        self.cap: Optional[cv2.VideoCapture] = None
        self.start_ts = 0.0
        # C1: 断连/重连状态
        # _reopen_lock 同时保护 self.cap 的读写 + try_reopen 与 _loop 互斥
        self._disconnected = False
        self._reopen_lock = threading.Lock()
        self.reconnect_attempts = 0
        self.reconnect_success_count = 0

    def start(self):
        self.cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开相机 index={self.cam_index} ({self.name})")
        self._apply_cap_props(self.cap)
        # 预热 30 帧 (DaBai 冷启动曝光收敛慢)
        print(f"[cam {self.name}] warming up {self.WARMUP_FRAMES} frames ...")
        for _ in range(self.WARMUP_FRAMES):
            self.cap.grab()
            self.cap.retrieve()
        self.start_ts = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"Cam[{self.name}]")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        # _reopen_lock 持锁释放 cap,防 try_reopen 同时进行
        with self._reopen_lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

    def snapshot(self) -> FrameSnapshot:
        with self._lock:
            if self._snap.rgb is None:
                return FrameSnapshot()
            # 浅拷贝 ndarray 引用(主循环若要写盘自己再 .copy())
            return FrameSnapshot(rgb=self._snap.rgb,
                                 capture_ts=self._snap.capture_ts,
                                 frame_idx=self._snap.frame_idx)

    def health(self) -> dict:
        now = time.monotonic()
        snap = self.snapshot()
        uptime = max(now - self.start_ts, 1e-6)
        return {
            "name": self.name,
            "frame_count": self.frame_count,
            "drop_count": self.drop_count,
            "fps_actual": self.frame_count / uptime,
            "frame_age_ms": (now - snap.capture_ts) * 1000 if snap.capture_ts else -1,
            "frame_idx": snap.frame_idx,
            "disconnected": self._disconnected,
            "reconnect_attempts": self.reconnect_attempts,
            "reconnect_success_count": self.reconnect_success_count,
        }

    def is_disconnected(self) -> bool:
        """C1: USB 断开标志.HardwareManager watchdog 据此决定 try_reopen."""
        return self._disconnected

    # ---- C1: reopen API ----
    def try_reopen(self) -> bool:
        """主线程(HardwareManager timer)调用,重建 cap.
        持 _reopen_lock 期间 _loop 不会动 cap(会在循环顶端看到 _disconnected/cap=None 走 sleep)."""
        with self._reopen_lock:
            if not self._disconnected:
                return True
            self.reconnect_attempts += 1
            # 先释放旧 cap 句柄(虽然 _mark_disconnected 已 release,double release 也无害)
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            # Windows DSHOW: 等驱动彻底释放再重开,直接重开常见 isOpened=False
            time.sleep(0.1)
            try:
                new_cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
            except Exception as e:
                print(f"[cam {self.name}] reopen VideoCapture raised: {e!r}")
                return False
            if not new_cap.isOpened():
                try:
                    new_cap.release()
                except Exception:
                    pass
                return False
            try:
                self._apply_cap_props(new_cap)
                # 预热 30 帧 — 同 start();失败也继续(物理重连后第一帧可能 ok)
                for _ in range(self.WARMUP_FRAMES):
                    new_cap.grab()
                    new_cap.retrieve()
            except Exception as e:
                print(f"[cam {self.name}] reopen warmup raised: {e!r}")
                try:
                    new_cap.release()
                except Exception:
                    pass
                return False
            self.cap = new_cap
            self._disconnected = False
            self.reconnect_success_count += 1
            # frame_count 不重置:LiveView A1 stale 检测依赖 frame_idx 单调递增
            print(f"[cam {self.name}] reopened OK (attempt #{self.reconnect_attempts}, "
                  f"frame_count keeps at {self.frame_count})")
        return True

    # ---- internal ----
    def _apply_cap_props(self, cap: cv2.VideoCapture):
        """这些 set 必须在 read/grab 之前生效."""
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # BUFFERSIZE=1 → 驱动只缓存一帧,grab() 一定拿到最新
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    def _mark_disconnected_locked(self):
        """已持 _reopen_lock 时调用.关 cap + 置 _disconnected."""
        if self._disconnected:
            return
        print(f"[cam {self.name}] disconnected (>{self.FAIL_THRESHOLD} consec grab/retrieve fails)")
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self._disconnected = True

    def _loop(self):
        # Patch 7: grab + retrieve 分离 — grab() 只取最新,retrieve() 解码,
        # 比 read() 在 Windows DSHOW 下更不容易拿到 stale 帧
        # C1: 持锁 grab/retrieve 以与 try_reopen 互斥
        consec_fail = 0
        while not self._stop.is_set():
            # 断连/未就绪 → sleep,等 try_reopen 重建 cap
            if self._disconnected or self.cap is None:
                time.sleep(0.1)
                continue
            with self._reopen_lock:
                # 二次检查 — try_reopen 可能在 acquire 之前清掉 cap
                if self._disconnected or self.cap is None:
                    continue
                try:
                    ok = self.cap.grab()
                except Exception as e:
                    print(f"[cam {self.name}] grab raised: {e!r}")
                    ok = False
                if not ok:
                    self.drop_count += 1
                    consec_fail += 1
                    if consec_fail >= self.FAIL_THRESHOLD:
                        self._mark_disconnected_locked()
                        consec_fail = 0
                    # 释放锁后 sleep,不要持锁 sleep
                    pass_after = "grab_fail"
                else:
                    ts = time.monotonic()
                    try:
                        ok2, frame = self.cap.retrieve()
                    except Exception as e:
                        print(f"[cam {self.name}] retrieve raised: {e!r}")
                        ok2, frame = False, None
                    if not ok2 or frame is None:
                        self.drop_count += 1
                        consec_fail += 1
                        if consec_fail >= self.FAIL_THRESHOLD:
                            self._mark_disconnected_locked()
                            consec_fail = 0
                        pass_after = "retrieve_fail"
                    else:
                        consec_fail = 0
                        self.frame_count += 1
                        # 拿到 frame 后释放 _reopen_lock,再去更新 snapshot
                        # (snapshot 用独立 _lock,避免持双锁)
                        pass_after = "ok"
            # ---- 出 _reopen_lock ----
            if pass_after == "ok":
                with self._lock:
                    self._snap.rgb = frame
                    self._snap.capture_ts = ts
                    self._snap.frame_idx = self.frame_count
            else:
                # grab/retrieve 失败 — 让出 CPU,避免狂转
                time.sleep(0.005)

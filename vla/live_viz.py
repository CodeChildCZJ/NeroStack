"""Realtime visualization for VLA inference.

cv2.imshow 单窗口实时显示:
  - 左半: cam_high
  - 右半上: cam_wrist
  - 右半下: state / action / chunk / timing 数字 overlay

用法 (从 nero_env 内调用):
    viz = LiveViz()  # 启动一次
    viz.update(cam_wrist, cam_high, state, action_safe, action_raw, infer_ms, fps)
    viz.close()  # 退出时

数据流:
  - get_observation 调 viz.feed_obs(cam_wrist, cam_high, state)
  - apply_action 调 viz.feed_action(raw, safe, infer_ms)
  - 主循环 / Runtime 调 viz.render() (cv2.imshow + waitKey)

cv2.waitKey(1) 必须在主线程, 我们靠 apply_action (主线程) tick.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


class LiveViz:
    """实时推理可视化窗口."""

    WIN = "VLA Live (q=quit)"

    def __init__(self):
        if cv2 is None:
            raise ImportError("cv2 needed for LiveViz")
        self._wrist: Optional[np.ndarray] = None
        self._high: Optional[np.ndarray] = None
        self._state: Optional[np.ndarray] = None
        self._raw: Optional[np.ndarray] = None
        self._safe: Optional[np.ndarray] = None
        self._infer_ms: float = 0.0
        self._tick_count = 0
        self._t_last_tick = time.perf_counter()
        self._fps_smoothed = 0.0
        self._clip_count = 0
        self.last_key = -1   # render() 每帧把 waitKey 结果存这, 上层读它做 intervention 键 (c/o/j/k/r)
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN, 1280, 720)

    def feed_obs(self, wrist: np.ndarray, high: np.ndarray, state: np.ndarray):
        """每次 get_observation 调."""
        self._wrist = wrist
        self._high = high
        self._state = state

    def feed_action(
        self,
        raw: np.ndarray,
        safe: np.ndarray,
        infer_ms: float = 0.0,
    ):
        """每次 apply_action 调."""
        self._raw = raw
        self._safe = safe
        if infer_ms > 0:
            self._infer_ms = infer_ms
        # 统计 clip 数 (action 跟 raw 差 > 0.5° 视为 clip)
        if raw is not None and safe is not None:
            try:
                if np.any(np.abs(raw - safe) > 0.5):
                    self._clip_count += 1
            except Exception:
                pass
        # fps
        now = time.perf_counter()
        dt = now - self._t_last_tick
        self._t_last_tick = now
        inst = 1.0 / max(dt, 1e-3)
        # EMA
        self._fps_smoothed = 0.8 * self._fps_smoothed + 0.2 * inst if self._fps_smoothed > 0 else inst
        self._tick_count += 1

    def render(self) -> bool:
        """渲染一帧并 waitKey. 返回 False 表示用户按 q 退出."""
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 左半: cam_high
        if self._high is not None:
            h = cv2.cvtColor(self._high, cv2.COLOR_RGB2BGR) if self._high.shape[-1] == 3 else self._high
            h = cv2.resize(h, (640, 480))
            canvas[120:600, 0:640] = h
            cv2.putText(canvas, "cam_high", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        # 右上: cam_wrist
        if self._wrist is not None:
            w = cv2.cvtColor(self._wrist, cv2.COLOR_RGB2BGR) if self._wrist.shape[-1] == 3 else self._wrist
            w = cv2.resize(w, (480, 360))
            canvas[10:370, 770:1250] = w
            cv2.putText(canvas, "cam_wrist", (780, 5+18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # 右下: 数字 overlay
        y0 = 390
        line_h = 22
        FONT = cv2.FONT_HERSHEY_SIMPLEX

        def put(y, text, color=(220, 220, 220)):
            cv2.putText(canvas, text, (660, y0 + y), FONT, 0.5, color, 1)

        i = 0
        put(i * line_h, f"tick {self._tick_count}  loop {self._fps_smoothed:5.1f}Hz  infer {self._infer_ms:5.0f}ms  clipped {self._clip_count}",
            (180, 255, 180))
        i += 1

        if self._state is not None:
            s = self._state[:8]
            put(i * line_h, "STATE  j[0..6]+grip:", (255, 255, 180))
            i += 1
            for k in range(2):
                seg = s[k * 4:(k + 1) * 4]
                put(i * line_h, "  " + "  ".join(f"{v:+7.1f}" for v in seg), (255, 255, 180))
                i += 1
        if self._raw is not None:
            r = self._raw[:8]
            put(i * line_h, "RAW    j[0..6]+grip:", (180, 255, 255))
            i += 1
            for k in range(2):
                seg = r[k * 4:(k + 1) * 4]
                put(i * line_h, "  " + "  ".join(f"{v:+7.1f}" for v in seg), (180, 255, 255))
                i += 1
        if self._safe is not None and self._state is not None:
            sf = self._safe[:8]
            put(i * line_h, "SAFE   j[0..6]+grip:", (255, 180, 180))
            i += 1
            for k in range(2):
                seg = sf[k * 4:(k + 1) * 4]
                put(i * line_h, "  " + "  ".join(f"{v:+7.1f}" for v in seg), (255, 180, 180))
                i += 1
            # delta vs state
            d = sf - self._state[:8]
            put(i * line_h, "Δ(safe-state):", (200, 200, 255))
            i += 1
            for k in range(2):
                seg = d[k * 4:(k + 1) * 4]
                put(i * line_h, "  " + "  ".join(f"{v:+7.1f}" for v in seg), (200, 200, 255))
                i += 1

        cv2.imshow(self.WIN, canvas)
        key = cv2.waitKey(1) & 0xFF
        self.last_key = key   # 暴露给上层 (client_b intervention 键)
        # q 或 ESC (27) 都退出
        return key != ord("q") and key != 27

    def close(self):
        try:
            cv2.destroyWindow(self.WIN)
        except Exception:
            pass

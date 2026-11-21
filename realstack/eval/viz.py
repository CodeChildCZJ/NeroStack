"""只渲染的实时可视化窗口 (左 high、右 wrist 并排, 底部状态栏; 独立线程渲染)。

对标: vla/live_viz.py 的版式; LeRobot record_loop 的 rerun 可视化 (渲染与控制解耦)。
差异: 只画图, 不返回控制信号, 不保存按键 (旧版 last_key/返回 False=退出 全部删除; 键盘接管由 InterventionSource
      负责); waitKey(1) 仅为刷新窗口。snap 鸭子类型 (.images: name -> Stamped[Image], .arm), eval 不 import 感知层。
"""
from __future__ import annotations

import threading
import time

import numpy as np

from realstack.core.events import TickRecord
from realstack.core.units import M2MM, RAD2DEG

# 必须等于 realstack.perception.contracts.base.CAM_HIGH / CAM_WRIST (eval 不得 import perception; 由测试断言相等)
CAM_HIGH = "high"
CAM_WRIST = "wrist"

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _img(snap, name: str):
    try:
        st = snap.images.get(name)
        return None if st is None else np.asarray(st.value.rgb)
    except Exception:
        return None


VIZ_W, CAM_H, BAR_H = 1280, 480, 110


class LiveViz:
    """左 high / 右 wrist 并排原尺寸 (各 640x480), 底部一条状态栏。

    11-11 czj: 旧版 (720x1280 黑底, wrist 缩小放右上, 文字堆右下) 看着怪且卡 -> 改并排 + 渲染挪到独立线程
    (render() 只交接最新一帧, 控制环不再等 imshow/waitKey; 窗口按 hz (默认 30 = 相机帧率) 刷新, 跟不上就跳帧)。"""

    def __init__(self, window: str = "realstack", threaded: bool = True, hz: float = 30.0):
        if cv2 is None:
            raise ImportError("cv2 needed for LiveViz")
        self.window = window
        self._opened = False
        self.threaded = threaded
        self.hz = float(hz)
        self._latest = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def _ensure_window(self) -> None:
        if not self._opened:
            cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
            self._opened = True

    def compose(self, snap, rec: TickRecord) -> np.ndarray:
        """返回 BGR canvas ((480+110) x 1280), 无副作用, 便于测试。"""
        canvas = np.zeros((CAM_H + BAR_H, VIZ_W, 3), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        for x0, name in ((0, CAM_HIGH), (640, CAM_WRIST)):
            img = _img(snap, name)
            if img is None:
                cv2.putText(canvas, f"{name}: no frame", (x0 + 20, 240), font, 0.8, (0, 0, 255), 2)
                continue
            if img.shape[:2] != (CAM_H, 640):
                img = cv2.resize(img, (640, CAM_H))
            canvas[0:CAM_H, x0:x0 + 640] = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.putText(canvas, name, (x0 + 8, 22), font, 0.6, (255, 255, 255), 2)

        y0 = CAM_H + 24
        mode_col = (120, 255, 120) if str(rec.safety_mode).upper().endswith("NORMAL") else (80, 80, 255)
        cv2.putText(canvas, f"tick {rec.tick}   loop {1.0 / max(rec.loop_dt, 1e-3):5.1f} Hz   infer {rec.infer_ms:4.0f} ms"
                            f"   src {rec.source}   safety {rec.safety_mode}", (10, y0), font, 0.55, mode_col, 1)

        def row(label, q, g, y, color):
            v = list(np.asarray(q, float) * RAD2DEG) + [float("nan") if g is None else g * M2MM]
            txt = f"{label:<7}" + " ".join(f"{x:+7.1f}" for x in v[:7]) + f"  | grip {v[7]:5.1f} mm"
            cv2.putText(canvas, txt, (10, y), font, 0.55, color, 1)
        row("STATE", rec.state_q, rec.state_grip, y0 + 26, (255, 255, 180))
        row("TARGET", rec.safe_q, rec.safe_grip, y0 + 50, (180, 255, 255))
        if rec.safety_changes:
            cv2.putText(canvas, "safety: " + ",".join(rec.safety_changes)[:110], (10, y0 + 74), font, 0.5,
                        (200, 200, 255), 1)
        return canvas

    def render(self, snap, rec: TickRecord) -> None:
        if not self.threaded:
            self._ensure_window()
            cv2.imshow(self.window, self.compose(snap, rec))
            cv2.waitKey(1)  # 仅为刷新窗口, 结果丢弃
            return
        with self._lock:
            self._latest = (snap, rec)
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="LiveViz")
            self._thread.start()

    def _loop(self) -> None:
        """窗口的创建 / imshow / waitKey 全在这个线程 (HighGUI 窗口属于创建它的线程)。"""
        period = 1.0 / max(self.hz, 1.0)
        last = None
        while not self._stop.is_set():
            t0 = time.monotonic()
            with self._lock:
                item = self._latest
            if item is not None and item is not last:
                last = item
                try:
                    self._ensure_window()
                    cv2.imshow(self.window, self.compose(*item))
                except Exception:  # noqa: BLE001 — 可视化坏了不影响控制
                    pass
            cv2.waitKey(max(1, int(1000 * (period - (time.monotonic() - t0)))))
        try:
            cv2.destroyWindow(self.window)
        except Exception:
            pass

    def close(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
            return
        try:
            cv2.destroyWindow(self.window)
        except Exception:
            pass

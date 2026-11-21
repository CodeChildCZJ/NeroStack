"""相机延迟探针: 屏幕显示单调时钟二维码, 相机拍屏幕, 解码得 "显示时刻", 与帧到达时刻相减。

对标: 业界 "屏幕时钟" 玻璃到玻璃延迟测量法 (如 UMI / DexUMI 的相机延迟标定: 拍屏幕上的时间戳)。
差异: 用 cv2.QRCodeEncoder/QRCodeDetector 编码时钟 (cv2 4.13 实测可用, 不加依赖), 数字文本同时大号显示便于人眼核对;
     时间一律用注入的 Clock.now() (单调秒), 测量结果包含显示器刷新延迟 (60Hz 屏约 8-16 ms), 属偏大估计;
     解码失败帧单独计数、不进样本; 样本 < 30 直接 ConfigError, 不给统计量 (宁可不给也不给假数)。
"""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from realstack.core.clock import Clock
from realstack.core.errors import CameraError, ConfigError
from realstack.hw.base import Camera

MIN_SAMPLES = 30
ROUND_PERIOD_S = 1.0 / 30.0


def render_clock_frame(t: float, size: int = 720) -> np.ndarray:
    """白底 BGR 画面: 上方大号数字 + 下方二维码 (内容 f"{t:.6f}")。"""
    text = f"{t:.6f}"
    qr = cv2.QRCodeEncoder.create().encode(text)
    if qr is None or qr.size == 0:
        raise ConfigError("二维码编码失败")
    qr = np.asarray(qr, np.uint8)
    side = int(size * 0.68)
    scale = max(1, side // qr.shape[0])
    qr = cv2.resize(qr, (qr.shape[1] * scale, qr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    img = np.full((size, size, 3), 255, np.uint8)
    cv2.putText(img, text, (int(size * 0.04), int(size * 0.14)), cv2.FONT_HERSHEY_SIMPLEX,
                size / 520.0, (0, 0, 0), max(2, size // 240), cv2.LINE_AA)
    y0 = int(size * 0.2)
    h = min(qr.shape[0], size - y0)
    w = min(qr.shape[1], size)
    x0 = (size - w) // 2
    patch = qr[:h, :w]
    if patch.ndim == 2:
        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    img[y0:y0 + h, x0:x0 + w] = patch
    return img


def decode_clock(bgr: np.ndarray) -> float | None:
    # QRCodeDetectorAruco 对干净渲染 300 帧 0 失败; 经典 QRCodeDetector 约 2% 失败 (实测), 故作首选, 经典作后备
    for det in (cv2.QRCodeDetectorAruco(), cv2.QRCodeDetector()):
        try:
            text, _pts, _ = det.detectAndDecode(bgr)
        except cv2.error:
            continue
        try:
            v = float(text)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            return v
    return None


def summarize(samples_s: list[float]) -> dict:
    if len(samples_s) < MIN_SAMPLES:
        raise ConfigError(f"有效样本不足: {len(samples_s)} < {MIN_SAMPLES} (检查相机是否对准屏幕、亮度、对焦)")
    a = np.asarray(samples_s, float) * 1000.0
    return {"n": int(a.size), "median_ms": float(np.median(a)), "p10_ms": float(np.percentile(a, 10)),
            "p90_ms": float(np.percentile(a, 90)), "p99_ms": float(np.percentile(a, 99)),
            "std_ms": float(np.std(a))}


def measure(camera: Camera, display: Callable[[np.ndarray], None], clock: Clock, duration_s: float) -> dict:
    """循环 (约 30Hz): 显示当前时刻 -> 读相机最新帧 -> 解码 -> 样本 = frame.t_capture - 显示时刻 (与 hub 应用口径一致)。

重复 seq 跳过; 单轮 CameraError 计 n_read_fail 后继续。"""
    samples: list[float] = []
    n_fail = n_read_fail = n_dup = 0
    last_seq = None
    n_rounds = 0
    t_start = clock.now()
    while clock.now() - t_start < duration_s:
        t_round = clock.now()
        display(render_clock_frame(t_round))
        n_rounds += 1
        try:
            frame = camera.read()
        except CameraError:
            n_read_fail += 1
            clock.sleep_until(t_round + ROUND_PERIOD_S)
            continue
        if frame.seq == last_seq:  # 同一帧不重复计
            n_dup += 1
            clock.sleep_until(t_round + ROUND_PERIOD_S)
            continue
        last_seq = frame.seq
        bgr = np.ascontiguousarray(frame.value.rgb[..., ::-1])
        t_shown = decode_clock(bgr)
        if t_shown is None:
            n_fail += 1
        else:
            samples.append(frame.t_capture - t_shown)
        clock.sleep_until(t_round + ROUND_PERIOD_S)
    out = summarize(samples)
    out["n_decode_fail"] = n_fail
    out["n_rounds"] = n_rounds
    out["n_read_fail"] = n_read_fail
    out["n_dup"] = n_dup
    return out

"""冻结参照: client_b.build_b_obs 的纯函数版 (不依赖 env)。

对标: experiments/agilex_route/client_b.py:101-121 build_b_obs。
差异: 状态与图像由参数传入而非从 env 读取; 逻辑逐行一致。
"""
from __future__ import annotations

import cv2
import numpy as np


def build_b_obs_from(state8, high_bgr, wrist_bgr, prompt: str) -> dict:
    def _raw_rgb(bgr):
        if bgr is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.uint8)

    return {
        "observation/image": _raw_rgb(high_bgr),
        "observation/wrist_image": _raw_rgb(wrist_bgr),
        "observation/state": np.asarray(state8).astype(np.float32),
        "prompt": prompt,
    }

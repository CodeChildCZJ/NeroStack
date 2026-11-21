"""冻结参照 (只读, 永不修改): B 线原始目录写盘器 RawEpisodeWriter + 夹爪归一 norm_grip。

来源: experiments/agilex_route/record_b_raw.py @ commit 3f3693e532ad6b5c2bb10b70e4dcd397fc079df5,
      取自 HEAD 树 (git show 3f3693e:<path>), 非工作区; 该文件在 3f3693e 与 HEAD 0aa802a 之间无改动,
      主工作区版本内容相同 (仅行尾 CRLF)。
      norm_grip = 源 L123-130, RawEpisodeWriter = 源 L134-172, 机械摘取, 函数体逐字节不改。

对标: experiments/agilex_route/record_b_raw.py::RawEpisodeWriter / norm_grip。
差异: 只摘这两个符号 + 它们需要的 import (json/Path/cv2/numpy); 硬件 bring-up、主循环、
      CLI 全部不带 (它们 sys.path 注入 data_pipeline/core, 在测试里不可用也不需要)。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def norm_grip(mm, open_mm, closed_mm):
    """raw mm → [0,1] (若给了 open/closed 边界), 否则原样 raw mm。"""
    if mm is None:
        return None
    if open_mm is None or closed_mm is None:
        return float(mm)
    lo, hi = (closed_mm, open_mm) if open_mm >= closed_mm else (open_mm, closed_mm)
    return float(np.clip((mm - lo) / (hi - lo + 1e-9), 0.0, 1.0))


class RawEpisodeWriter:
    """一条 episode 的 B 原始目录写盘器 (各路独立时间戳, 去重)。"""

    STREAMS = ("master", "puppet")
    CAMS = ("cam_high", "cam_wrist")

    def __init__(self, episode_dir: Path):
        self.dir = episode_dir
        self.arm_dirs = {s: self.dir / "arm" / "jointState" / s for s in self.STREAMS}
        self.cam_dirs = {c: self.dir / "camera" / "color" / c for c in self.CAMS}
        for d in (*self.arm_dirs.values(), *self.cam_dirs.values()):
            d.mkdir(parents=True, exist_ok=True)
        self._last_ts = {k: -1.0 for k in (*self.STREAMS, *self.CAMS)}
        self.counts = {k: 0 for k in (*self.STREAMS, *self.CAMS)}

    def write_arm(self, stream: str, ts: float, position):
        if ts <= 0 or ts == self._last_ts[stream]:
            return
        self._last_ts[stream] = ts
        n = len(position)
        rec = {
            "position": [float(x) for x in position],
            "velocity": [0.0] * n,
            "effort":   [0.0] * n,
        }
        with open(self.arm_dirs[stream] / f"{ts:.6f}.json", "w") as f:
            json.dump(rec, f)
        self.counts[stream] += 1

    def write_cam(self, cam: str, ts: float, bgr):
        if ts <= 0 or ts == self._last_ts[cam] or bgr is None:
            return
        self._last_ts[cam] = ts
        # 存 BGR jpg (cv2.imwrite 原生 BGR); hdf5_to_lerobot 读时 BGR2RGB → 训练得 RGB
        cv2.imwrite(str(self.cam_dirs[cam] / f"{ts:.6f}.jpg"), bgr)
        self.counts[cam] += 1

    def summary(self) -> str:
        return " ".join(f"{k}={v}" for k, v in self.counts.items())

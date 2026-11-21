"""两个 LeRobot 数据集 (内容应相同、视频各自编码) 的视频逐帧对齐检查, 2026-11-11。

按 state 内容配对 episode (同 compare_lerobot), 对每 --stride 帧比较 B 第 i 帧与 A 第 i-1 / i / i+1 帧的
平均像素差: 对齐正确时"同帧差"应在三者中最小 (比例接近 100%) 且明显低于相邻帧差。
编码噪声 (不同线程数 / 编码器) 只抬高同帧差, 不改变谁最小; 错一帧则同帧不再最小。
用法: python check_video_alignment.py <A> <B> [--episodes 8] [--stride 3] [--min-win 0.9]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_lerobot as c  # noqa: E402


def _frames(p: Path):
    with av.open(str(p)) as f:
        return [x.to_ndarray(format="rgb24").astype(np.int16) for x in f.decode(video=0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--min-win", type=float, default=0.9)
    x = ap.parse_args()
    A, B = Path(x.a), Path(x.b)
    ia, _, _, da = c._load(A)
    ib, _, _, db = c._load(B)
    kb = {c._key(df): e for e, df in db.items()}
    vks = [k for k, f in ia["features"].items() if f.get("dtype") == "video"]
    worst = 1.0
    for ea in list(da)[: x.episodes]:
        eb = kb[c._key(da[ea])]
        for vk in vks:
            fa = _frames(A / ia["video_path"].format(episode_chunk=0, video_key=vk, episode_index=ea))
            fb = _frames(B / ib["video_path"].format(episode_chunk=0, video_key=vk, episode_index=eb))
            d = []
            for i in range(1, min(len(fa), len(fb)) - 1, x.stride):
                d.append([np.abs(fb[i] - fa[j]).mean() for j in (i - 1, i, i + 1)])
            d = np.array(d)
            win = float(np.mean(d[:, 1] <= d[:, [0, 2]].min(1)))
            worst = min(worst, win)
            print(f"A ep{ea:>3} / B ep{eb:>3} {vk.split('.')[-1]:10s} 同帧差 {d[:, 1].mean():.2f}  "
                  f"相邻帧差 {d[:, [0, 2]].mean():.2f}  同帧最小 {100 * win:.0f}%")
    print(f"\n最差同帧最小比例 {100 * worst:.0f}% -> {'对齐' if worst >= x.min_win else '疑似错位'}")
    sys.exit(0 if worst >= x.min_win else 1)


if __name__ == "__main__":
    main()

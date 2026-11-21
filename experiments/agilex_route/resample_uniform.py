"""把每条 episode 按时间戳重采样到均匀网格 (默认 30 Hz), 2026-11-12。位置: data_to_hdf5 (及 trim_static_start) 之后、
hdf5_to_lerobot 之前, 与 trim_static_start 同一层。

原因: 11-11 蓝方块 48 条采于采集修复 5623c3d 之前, 录制节拍与相机是两个独立 30 Hz 时钟 -> 实际 27.7 fps, 8% 帧间隔
~67 ms (漏一帧), 最长 ~100 ms; 但 LeRobot 数据集标 30 fps, 训练把每步当 33.3 ms -> 速度偏 ~8% + 掉帧处一步跨两帧。
LeRobot 要求时间戳落在 1/fps 网格上, 官方建议写入前重采样 (状态/动作插值或保持, 图像重复或丢弃)。
规则: 网格 t_k = t_0 + k / hz, 到最后一帧时间为止;
     arm/* 下所有 (N, D) 数值数据 (master/puppet 的 position/velocity/effort) 按 hdf5 timestamp 线性插值;
     camera/color/<cam> 取该相机自身时间戳 (文件名) 最近的一帧 (不合成图像; 漏帧处复用相邻帧);
     timestamp = 网格; size = 新帧数; 其余数据集 / attrs 原样; camera/ 等其他文件硬链接 (同 trim_static_start)。
     next_qpos 动作由 hdf5_to_lerobot 在重采样后的序列上计算 = 网格上的下一格。
输出 resample_report.json: 每条 原帧数 / 新帧数 / 原实际 fps / 最大原间隔 / 图像复用帧数。
用法 (A800): python resample_uniform.py --raw <raw_trim> --out <raw_trim_u30> [--hz 30]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np


def _cam_ts(paths) -> np.ndarray:
    """camera/color/<cam> 里的相对路径 'camera/color/cam_high/129620.193416.jpg' -> 129620.193416。"""
    out = []
    for p in paths:
        s = p.decode() if isinstance(p, bytes) else str(p)
        out.append(float(Path(s).stem))
    return np.asarray(out, np.float64)


def nearest_idx(src_t: np.ndarray, grid: np.ndarray) -> np.ndarray:
    j = np.clip(np.searchsorted(src_t, grid), 1, len(src_t) - 1)
    left = src_t[j - 1]
    right = src_t[j]
    return np.where(grid - left <= right - grid, j - 1, j)


def resample_episode(src: Path, dst: Path, hz: float) -> dict:
    with h5py.File(src / "data.hdf5", "r") as f:
        ts = f["timestamp"][:].astype(np.float64)
        n = len(ts)
        if n < 2 or not np.all(np.diff(ts) > 0):
            raise SystemExit(f"{src}: timestamp 不是严格递增, 不处理")
        k = int(np.floor((ts[-1] - ts[0]) * hz + 1e-9)) + 1
        grid = ts[0] + np.arange(k) / hz
        reuse = {}
        dst.mkdir(parents=True, exist_ok=False)
        with h5py.File(dst / "data.hdf5", "w") as g:
            def copy(name, obj):
                if isinstance(obj, h5py.Group):
                    g.require_group(name)
                    return
                if name == "timestamp":
                    g.create_dataset(name, data=grid, dtype=obj.dtype)
                    return
                if name == "size":
                    g.create_dataset(name, data=np.int64(k), dtype=obj.dtype)
                    return
                if obj.shape != () and obj.shape[0] == n and name.startswith("arm/"):
                    a = obj[:].astype(np.float64)
                    a2 = a[:, None] if a.ndim == 1 else a
                    out = np.stack([np.interp(grid, ts, a2[:, c]) for c in range(a2.shape[1])], 1)
                    g.create_dataset(name, data=out.reshape((k,) + a.shape[1:]).astype(obj.dtype), dtype=obj.dtype)
                    return
                if obj.shape != () and obj.shape[0] == n and name.startswith("camera/color/"):
                    paths = obj[:]
                    idx = nearest_idx(_cam_ts(paths), grid)
                    reuse[name.split("/")[-1]] = int(k - len(np.unique(idx)))
                    g.create_dataset(name, data=paths[idx], dtype=obj.dtype)
                    return
                if obj.shape != () and obj.shape[0] == n:
                    raise SystemExit(f"{src}: 未处理的逐帧数据集 {name} {obj.shape}")
                g.create_dataset(name, data=obj[()], dtype=obj.dtype)
            f.visititems(copy)
            for key, v in f.attrs.items():
                g.attrs[key] = v
    for item in src.iterdir():  # camera/ arm/ 等原样硬链接, data.hdf5 已重写
        if item.name == "data.hdf5":
            continue
        if item.is_dir():
            shutil.copytree(item, dst / item.name, copy_function=os.link)
        else:
            os.link(item, dst / item.name)
    dt = np.diff(ts)
    return {"episode": src.name, "frames": n, "frames_new": k, "fps_actual": float((n - 1) / (ts[-1] - ts[0])),
            "max_gap_ms": float(dt.max() * 1000), "gaps_gt_50ms": int((dt > 0.05).sum()), "image_reused": reuse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=30.0)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} 已存在")
    eps = sorted((d for d in raw.iterdir() if d.is_dir() and d.name.startswith("episode_")),
                 key=lambda d: int(d.name.split("_")[-1]))
    rep = [resample_episode(e, out / e.name, a.hz) for e in eps]
    summary = {"episodes": len(rep), "hz": a.hz, "frames_before": sum(r["frames"] for r in rep),
               "frames_after": sum(r["frames_new"] for r in rep),
               "fps_actual_median": float(np.median([r["fps_actual"] for r in rep])),
               "image_reused_high": sum(r["image_reused"].get("cam_high", 0) for r in rep),
               "image_reused_wrist": sum(r["image_reused"].get("cam_wrist", 0) for r in rep)}
    (out / "resample_report.json").write_text(json.dumps({"summary": summary, "episodes": rep}, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

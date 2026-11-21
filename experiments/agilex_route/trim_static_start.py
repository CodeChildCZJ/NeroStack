"""裁掉每条 episode 开头的静止段 (data_to_hdf5 之后、hdf5_to_lerobot 之前), 2026-11-11。

原因 (真机 11-11): 48 条蓝方块数据每条开头在 home 静止 1.1-2.0 s (中位 1.33 s), 这段画面几乎不变、ref 标签 =
"原地不动", 结束时刻没有视觉线索 -> 模型学成"home 静止 -> 继续等"; streaming 后端下 j2 重力下垂到 -100.72
= 训练开头静止态 (-100.7, 采集也是 streaming) -> 4/5 次 30-80 s 不出发 (kick 起步位只是绕开)。
规则: onset = 第一帧任一关节离首帧 > --onset-deg (默认 0.3 deg); 新起点 = max(0, onset - --keep) (默认留 3 帧,
     约 0.1 s 静止, 让"刚起动"仍有样本)。只裁开头 —— 闭爪后停顿实测中位 0.37 s (max 0.53), 不裁;
     结尾回 home 静止也不裁 (画面里方块已在盘中, 与开头可区分, 且教"做完就停")。
做法: 输入 raw (每个 episode_*/data.hdf5 + camera/ 里的 jpg), 输出新目录: data.hdf5 重写 (所有首维 = 帧数 N
     的数据集按 [start:] 切, size 改成新帧数, 其余原样), camera/ 等其他文件硬链接 (hdf5 里图像存的是相对路径,
     切片后仍指向原 jpg)。ref 约定的 action (next_qpos) 由 hdf5_to_lerobot 在切片后的序列上重新算, 自洽。
输出 trim_report.json: 每条 原帧数 / onset / 裁掉帧数。
用法 (A800): python trim_static_start.py --raw <raw> --out <raw_trim> [--onset-deg 0.3] [--keep 3] [--trim-end]
2026-11-19 加 --trim-end (默认关 = 旧行为逐字节不变; DAgger 接管段用): 也裁每条结尾的静止 —— 接管段结尾是 "纠正完停住
     等交还", 画面里任务没做完 (不同于原数据结尾 "做完回 home"), 留着会教 "做到一半就停"。规则与开头对称: settle =
     最后一帧 "任一关节离末帧 > --onset-deg 或夹爪离末帧 > --end-grip-mm" ; 新终点 = settle + 1 + --keep。
     夹爪算进去 (结尾常是松爪 / 闭爪动作, 不能当静止裁掉); 开头规则不变 (只看关节)。中间停顿一律不裁 (同原数据)。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np

POS = "arm/jointStatePosition/puppet"


def onset_frame(q: np.ndarray, onset_deg: float) -> int:
    d = np.abs(q[:, :7] - q[0, :7]).max(1)
    hit = np.flatnonzero(d > onset_deg)
    return int(hit[0]) if len(hit) else 0


def settle_frame(q: np.ndarray, onset_deg: float, grip_mm: float) -> int | None:
    """最后一帧 "任一关节离末帧 > onset_deg 或夹爪 (第 8 列, raw mm) 离末帧 > grip_mm"; 全程不动 -> None。"""
    d = np.abs(q[:, :7] - q[-1, :7]).max(1) > onset_deg
    if q.shape[1] > 7:
        d |= np.abs(q[:, 7] - q[-1, 7]) > grip_mm
    hit = np.flatnonzero(d)
    return int(hit[-1]) if len(hit) else None


def trim_episode(src: Path, dst: Path, onset_deg: float, keep: int, trim_end: bool = False,
                 end_grip_mm: float = 1.0) -> dict:
    with h5py.File(src / "data.hdf5", "r") as f:
        q = f[POS][:]
        n = len(q)
        on = onset_frame(q, onset_deg)
        start = max(0, on - keep)
        end = n
        settle = None
        if trim_end:
            settle = settle_frame(q, onset_deg, end_grip_mm)
            if settle is not None and settle + 1 + keep > start:
                end = min(n, settle + 1 + keep)
        dst.mkdir(parents=True, exist_ok=False)
        with h5py.File(dst / "data.hdf5", "w") as g:
            def copy(name, obj):
                if isinstance(obj, h5py.Group):
                    g.require_group(name)
                    return
                data = obj[()] if obj.shape == () else obj[:]
                if obj.shape != () and len(obj.shape) >= 1 and obj.shape[0] == n:
                    data = data[start:end]
                if name == "size":
                    data = np.int64(end - start)
                g.create_dataset(name, data=data, dtype=obj.dtype)
            f.visititems(copy)
            for k, v in f.attrs.items():
                g.attrs[k] = v
    for item in src.iterdir():  # camera/ arm/ 等原样硬链接 (同盘), data.hdf5 已重写
        if item.name == "data.hdf5":
            continue
        if item.is_dir():
            shutil.copytree(item, dst / item.name, copy_function=os.link)
        else:
            os.link(item, dst / item.name)
    r = {"episode": src.name, "frames": n, "onset": on, "start": start, "removed": start + (n - end), "kept": end - start}
    if trim_end:
        r.update({"settle": settle, "end": end, "removed_end": n - end})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--onset-deg", type=float, default=0.3)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--trim-end", action="store_true", help="也裁结尾静止 (DAgger 接管段用; 默认关 = 旧行为)")
    ap.add_argument("--end-grip-mm", type=float, default=1.0, help="--trim-end: 夹爪离末帧超过它算 '在动' (raw mm)")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} 已存在")
    eps = sorted((d for d in raw.iterdir() if d.is_dir() and d.name.startswith("episode_")),
                 key=lambda d: int(d.name.split("_")[-1]))
    rep = [trim_episode(e, out / e.name, a.onset_deg, a.keep, a.trim_end, a.end_grip_mm) for e in eps]
    rm = np.array([r["removed"] for r in rep])
    tot = sum(r["frames"] for r in rep)
    summary = {"episodes": len(rep), "frames_before": tot, "frames_after": tot - int(rm.sum()),
               "removed": int(rm.sum()), "removed_median": float(np.median(rm)), "removed_min": int(rm.min()),
               "removed_max": int(rm.max()), "onset_deg": a.onset_deg, "keep": a.keep}
    if a.trim_end:
        re_ = np.array([r["removed_end"] for r in rep])
        summary.update({"trim_end": True, "end_grip_mm": a.end_grip_mm, "removed_end": int(re_.sum()),
                        "removed_end_median": float(np.median(re_)), "removed_end_max": int(re_.max())})
    (out / "trim_report.json").write_text(json.dumps({"summary": summary, "episodes": rep}, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

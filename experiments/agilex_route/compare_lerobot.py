"""对照两个 LeRobot v2.1 数据集是否"内容相同" (串行版 vs 并行/提速版), 2026-11-11。

episode 编号不一定一致 (hdf5_to_lerobot 按 os.listdir 顺序编号), 所以按内容配对:
  key = observation.state 整段的字节哈希。配对后逐条比:
  * parquet: observation.state / action / timestamp / frame_index / task_index 逐元素完全相等;
  * episodes.jsonl: length / tasks 相等; episodes_stats: 除 episode_index / index 外全部相等;
  * 视频: 帧数相等; 每隔 --stride 帧解码比较 (编码器多线程码流可不同 -> 报像素平均/最大绝对差,
    阈值 --max-mean-diff, 默认 3.0 / 255 灰度级。11-11 实测: 同参数两次编码 (原版单线程 vs 方案1 多线程)
    同帧平均差 1.4-1.6, 抽样最大 2.19 = crf23 量化噪声; 错一帧时 1.8-4.5 (高位相机场景慢, 与噪声接近!)
    -> 视频是否错位要用 check_video_alignment.py (同帧差是否在 i-1/i/i+1 中最小) 判, 不能只看这个阈值)。
  * 两边全局: total_frames / total_episodes / tasks.jsonl 相等。
退出码 0 = 全部通过。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def _jl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load(ds: Path):
    import pandas as pd
    info = json.loads((ds / "meta/info.json").read_text(encoding="utf-8"))
    eps = {r["episode_index"]: r for r in _jl(ds / "meta/episodes.jsonl")}
    stats = {r["episode_index"]: r["stats"] for r in _jl(ds / "meta/episodes_stats.jsonl")}
    dfs = {e: pd.read_parquet(ds / info["data_path"].format(episode_chunk=0, episode_index=e)) for e in eps}
    return info, eps, stats, dfs


def _key(df) -> str:
    return hashlib.sha1(np.stack(df["observation.state"].values).astype(np.float32).tobytes()).hexdigest()


def _frames(path: Path, stride: int):
    import av
    out, n = [], 0
    with av.open(str(path)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i % stride == 0:
                out.append(fr.to_ndarray(format="rgb24"))
            n += 1
    return n, out


def _strip(st: dict) -> dict:
    return {k: v for k, v in st.items() if k not in ("episode_index", "index")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--max-mean-diff", type=float, default=3.0)
    ap.add_argument("--video-episodes", type=int, default=0, help="只解码前 N 对 (0 = 全部)")
    x = ap.parse_args()
    A, B = Path(x.a), Path(x.b)
    ia, ea, sa, da = _load(A)
    ib, eb, sb, db = _load(B)
    errs = []
    for k in ("total_episodes", "total_frames", "total_tasks", "fps", "features"):
        if ia.get(k) != ib.get(k):
            errs.append(f"info.{k}: {ia.get(k) if k != 'features' else '...'} != {ib.get(k) if k != 'features' else '...'}")
    if _jl(A / "meta/tasks.jsonl") != _jl(B / "meta/tasks.jsonl"):
        errs.append("tasks.jsonl 不同")
    ka = {_key(df): e for e, df in da.items()}
    kb = {_key(df): e for e, df in db.items()}
    if len(ka) != len(da) or len(kb) != len(db):
        errs.append("有两条 episode 的 state 完全相同, 无法按内容配对")
    pairs = [(ka[k], kb[k]) for k in ka if k in kb]
    only_a = [ka[k] for k in ka if k not in kb]
    only_b = [kb[k] for k in kb if k not in ka]
    if only_a or only_b:
        errs.append(f"配不上: 只在 A {only_a} / 只在 B {only_b}")
    cols = ["observation.state", "action", "timestamp", "frame_index", "task_index"]
    for ea_, eb_ in pairs:
        fa, fb = da[ea_], db[eb_]
        for c in cols:
            va, vb = np.stack(fa[c].values) if fa[c].dtype == object else fa[c].values, \
                     np.stack(fb[c].values) if fb[c].dtype == object else fb[c].values
            if va.shape != vb.shape or not np.array_equal(va, vb):
                errs.append(f"A ep{ea_} / B ep{eb_}: 列 {c} 不同")
        if ea[ea_]["length"] != eb[eb_]["length"] or ea[ea_]["tasks"] != eb[eb_]["tasks"]:
            errs.append(f"A ep{ea_} / B ep{eb_}: episodes.jsonl 不同")
        if json.dumps(_strip(sa[ea_]), sort_keys=True) != json.dumps(_strip(sb[eb_]), sort_keys=True):
            errs.append(f"A ep{ea_} / B ep{eb_}: episodes_stats 不同")
    vks = [k for k, f in ia["features"].items() if f.get("dtype") == "video"]
    worst_mean, worst_max, nvid = 0.0, 0, 0
    for j, (ea_, eb_) in enumerate(pairs):
        if x.video_episodes and j >= x.video_episodes:
            break
        for vk in vks:
            pa = A / ia["video_path"].format(episode_chunk=0, video_key=vk, episode_index=ea_)
            pb = B / ib["video_path"].format(episode_chunk=0, video_key=vk, episode_index=eb_)
            na, fa = _frames(pa, x.stride)
            nb, fb = _frames(pb, x.stride)
            nvid += 1
            if na != nb or na != ea[ea_]["length"]:
                errs.append(f"A ep{ea_} / B ep{eb_} {vk}: 帧数 {na} vs {nb} (length {ea[ea_]['length']})")
                continue
            for u, v in zip(fa, fb):
                d = np.abs(u.astype(np.int16) - v.astype(np.int16))
                worst_mean, worst_max = max(worst_mean, float(d.mean())), max(worst_max, int(d.max()))
    if worst_mean > x.max_mean_diff:
        errs.append(f"视频像素平均差 {worst_mean:.2f} > {x.max_mean_diff}")
    print(f"配对 {len(pairs)} 条 (A {len(da)} / B {len(db)}), 帧 {ia['total_frames']} vs {ib['total_frames']}")
    print(f"parquet/meta/stats 逐元素比较: {'通过' if not [e for e in errs if '视频' not in e and '帧数' not in e] else '有差异'}")
    print(f"视频: 解码比较 {nvid} 个, 像素平均差最大 {worst_mean:.3f}, 单像素最大差 {worst_max} (0-255)")
    if errs:
        print("\n差异:")
        for e in errs[:40]:
            print("  -", e)
        sys.exit(1)
    print("\n全部通过")


if __name__ == "__main__":
    main()

"""ref 约定 LeRobot 数据集验收 (next_qpos / rad / 夹爪 [0,1]), 2026-11-11。

检查: episode 数 / 总帧; NaN; 关节量级像弧度 (|q| < 3.2 且不像度); 夹爪 ∈ [0,1] 且真在开合;
      action[t] == state[t+1] (next_qpos 签名, 每条末帧被丢); prompt (tasks.jsonl);
      与 raw 对照: 每条帧数 vs raw/<ep>/data.hdf5 同步后帧数 - 1 (按帧数多重集合比对);
      视频帧数 == length; 抽 3 条中间帧拼图存 sheet.jpg 供人眼看。
用法: python verify_ref_dataset.py <dataset> [--raw <raw_dir>] [--task "..."] [--expect-episodes 48]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--expect-episodes", type=int, default=None)
    a = ap.parse_args()
    import av
    import pandas as pd
    ds = Path(a.ds)
    info = json.loads((ds / "meta/info.json").read_text(encoding="utf-8"))
    eps = [json.loads(l) for l in (ds / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks = [json.loads(l)["task"] for l in (ds / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = []
    print(f"episodes {info['total_episodes']}  frames {info['total_frames']}  fps {info['fps']}  tasks {tasks}")
    if a.expect_episodes is not None and info["total_episodes"] != a.expect_episodes:
        bad.append(f"episode 数 {info['total_episodes']} != {a.expect_episodes}")
    if a.task is not None and tasks != [a.task]:
        bad.append(f"task {tasks} != [{a.task!r}]")
    lens, nan, shift_err, qmax, g_lo, g_hi, g_open_close = [], 0, 0.0, 0.0, 1e9, -1e9, []
    states = []
    for r in eps:
        e = r["episode_index"]
        df = pd.read_parquet(ds / info["data_path"].format(episode_chunk=0, episode_index=e))
        s = np.stack(df["observation.state"].values).astype(np.float64)
        ac = np.stack(df["action"].values).astype(np.float64)
        lens.append(len(df))
        states.append(s)
        nan += int(np.isnan(s).sum() + np.isnan(ac).sum())
        shift_err = max(shift_err, float(np.abs(ac[:-1] - s[1:]).max()))
        qmax = max(qmax, float(np.abs(s[:, :7]).max()), float(np.abs(ac[:, :7]).max()))
        g_lo, g_hi = min(g_lo, s[:, 7].min(), ac[:, 7].min()), max(g_hi, s[:, 7].max(), ac[:, 7].max())
        g_open_close.append((float(s[:, 7].min()), float(s[:, 7].max())))
        for vk in [k for k, f in info["features"].items() if f.get("dtype") == "video"]:
            p = ds / info["video_path"].format(episode_chunk=0, video_key=vk, episode_index=e)
            with av.open(str(p)) as c:
                st = c.streams.video[0]
                n = st.frames or sum(1 for _ in c.decode(video=0))
            if n != len(df):
                bad.append(f"ep{e} {vk} 视频帧 {n} != {len(df)}")
    print(f"每条帧数 {min(lens)}~{max(lens)} (均 {np.mean(lens):.0f})  NaN {nan}")
    print(f"next_qpos 签名: max|action[t] - state[t+1]| = {shift_err:.2e}  (应 ≈ 0)")
    print(f"关节 max|q| = {qmax:.3f}  (弧度应 < 3.2; 若是度会是几十上百)")
    print(f"夹爪范围 [{g_lo:.3f}, {g_hi:.3f}]  每条 state 夹爪 min 中位 {np.median([x[0] for x in g_open_close]):.3f} "
          f"max 中位 {np.median([x[1] for x in g_open_close]):.3f}")
    if nan:
        bad.append(f"NaN {nan}")
    if shift_err > 1e-6:
        bad.append(f"action 不是下一帧 state (max 差 {shift_err:.3g})")
    if not (0.5 < qmax < 3.2):
        bad.append(f"关节量级不像弧度 ({qmax:.2f})")
    if g_lo < -1e-6 or g_hi > 1 + 1e-6:
        bad.append(f"夹爪超出 [0,1]: [{g_lo}, {g_hi}]")
    if sum(1 for lo, hi in g_open_close if hi - lo > 0.3) < 0.9 * len(eps):
        bad.append("超过 10% 的 episode 夹爪没有明显开合")
    if len({s.tobytes() for s in states}) != len(states):
        bad.append("有重复的 episode (state 完全相同)")
    if a.raw:
        import h5py
        raw_lens = []
        for d in sorted(Path(a.raw).glob("episode_*")):
            with h5py.File(d / "data.hdf5", "r") as f:
                ks = []
                f.visit(lambda k: ks.append(k) if isinstance(f[k], h5py.Dataset) else None)
                n = max(f[k].shape[0] for k in ks if f[k].ndim >= 1)
            raw_lens.append(n)
        need = Counter(n - 1 for n in raw_lens)
        got = Counter(lens)
        print(f"与 raw 对照: raw {len(raw_lens)} 条, 帧数多重集合 {'一致 (每条丢末帧)' if need == got else '不一致'}")
        if need != got:
            got_minus = Counter(n for n in lens)
            same = Counter(raw_lens) == got_minus
            bad.append("帧数与 raw(每条 -1) 不一致" + (" (但与 raw 原长一致: 不是 next_qpos 转的?)" if same else ""))
    try:
        import cv2
        tiles = []
        for e in (0, len(eps) // 2, len(eps) - 1):
            row = []
            for vk in ("observation.images.cam_high", "observation.images.cam_wrist"):
                p = ds / info["video_path"].format(episode_chunk=0, video_key=vk, episode_index=e)
                with av.open(str(p)) as c:
                    mid = eps[e]["length"] // 2
                    for i, fr in enumerate(c.decode(video=0)):
                        if i == mid:
                            row.append(cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR))
                            break
            tiles.append(np.hstack(row))
        cv2.imwrite(str(ds.parent / f"{ds.name}_sheet.jpg"), cv2.resize(np.vstack(tiles), None, fx=0.5, fy=0.5))
        print(f"抽帧拼图: {ds.parent / (ds.name + '_sheet.jpg')}")
    except Exception as e:
        print(f"(拼图失败 {e!r})")
    if bad:
        print("\n不通过:")
        for b in bad:
            print("  -", b)
        sys.exit(1)
    print("\n全部通过")


if __name__ == "__main__":
    main()

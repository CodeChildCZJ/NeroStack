"""裁剪数据集 vs 原数据集逐条核对 (按 state 内容配对: 裁剪条 = 原条[start:start+len], 11-19 起兼容 --trim-end)。"""
import json, sys
from pathlib import Path
import av, numpy as np, pandas as pd
A, B, REP = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])   # 原 / 裁剪 / trim_report
ia = json.loads((A/"meta/info.json").read_text()); ib = json.loads((B/"meta/info.json").read_text())
def eps(ds, info):
    out = {}
    for l in (ds/"meta/episodes.jsonl").read_text().splitlines():
        e = json.loads(l)["episode_index"]
        out[e] = pd.read_parquet(ds/info["data_path"].format(episode_chunk=0, episode_index=e))
    return out
da, db = eps(A, ia), eps(B, ib)
rep = {r["episode"]: r for r in json.loads(REP.read_text())["episodes"]}
starts = sorted(set(r["start"] for r in rep.values()))
errs = []; pairs = []
sa = {e: np.stack(df["observation.state"].values) for e, df in da.items()}
for eb, dfb in db.items():
    s_b = np.stack(dfb["observation.state"].values)
    hit = None
    for ea, s_a in sa.items():
        for st in starts:
            if len(s_a) - st >= len(s_b) and np.array_equal(s_a[st:st+5], s_b[:5]) and np.array_equal(s_a[st:st+len(s_b)], s_b):
                hit = (ea, st); break
        if hit: break
    if not hit:
        errs.append(f"B ep{eb}: 找不到原条"); continue
    ea, st = hit; pairs.append((ea, eb, st))
    b_act = np.stack(dfb["action"].values); a_act = np.stack(da[ea]["action"].values)[st:st+len(b_act)]
    if not np.array_equal(a_act, b_act): errs.append(f"ep{eb}: action 不等")
    if not np.allclose(b_act[:-1], s_b[1:], atol=1e-6): errs.append(f"ep{eb}: action != state[t+1] (next_qpos 约定破了)")
    if not (dfb["frame_index"].values == np.arange(len(dfb))).all(): errs.append(f"ep{eb}: frame_index")
    if abs(dfb["timestamp"].values[0]) > 1e-9: errs.append(f"ep{eb}: timestamp 不从 0 开始")
print(f"配对 {len(pairs)}/{len(db)}  parquet 逐元素: {'通过' if not errs else '有差异'}")
# 开头静止: 裁剪后首帧到起动 (>0.3 deg) 的帧数
on = []
for ea, eb, st in pairs:
    s = np.degrees(np.stack(db[eb]["observation.state"].values)[:, :7]); d = np.abs(s - s[0]).max(1)
    on.append(int(np.argmax(d > 0.3)))
print("裁剪后 首帧->起动 帧数: 中位", np.median(on), "max", max(on))
# 视频: 抽 6 对, 裁剪第 i 帧 vs 原第 st+i 帧 (i-1/i/i+1 里同帧差最小 = 没错位)
def frames(p):
    with av.open(str(p)) as c: return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
vk = [k for k, f in ia["features"].items() if f.get("dtype") == "video"]
bad = 0; tot = 0; means = []
for ea, eb, st in pairs[::8]:
    for k in vk:
        fa = frames(A/ia["video_path"].format(episode_chunk=0, video_key=k, episode_index=ea))
        fb = frames(B/ib["video_path"].format(episode_chunk=0, video_key=k, episode_index=eb))
        if len(fb) != len(db[eb]): errs.append(f"ep{eb} {k}: 视频帧数 {len(fb)} != {len(db[eb])}")
        for i in range(1, len(fb) - 1, 25):
            dd = [np.abs(fb[i].astype(int) - fa[st+i+o].astype(int)).mean() for o in (-1, 0, 1)]
            tot += 1; bad += int(np.argmin(dd) != 1); means.append(dd[1])
print(f"视频对齐: 抽 {tot} 帧, 同帧差最小的比例 {(tot-bad)/tot:.0%}, 同帧平均差 {np.mean(means):.2f}")
print("总帧", ia["total_frames"], "->", ib["total_frames"])
for e in errs[:20]: print(" -", e)
sys.exit(1 if errs else 0)

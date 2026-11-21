"""离线开环评估: 训练集帧 -> server -> 预测 chunk, 与训练真值 (ref 约定 action[t..t+7] = state[t+1..t+8]) 对比。

2026-11-11 加, 诊断 b3_ref 真机"在方块上方 0.21-0.24 m 悬停不下抓" (训练抓取高度 0.168-0.194 m):
  离线也不下抓 -> 模型/数据本身没学会这段; 离线会下抓、真机不下 -> 闭环分布偏移 (要 recovery 数据)。

server = *_serve config (wire deg + mm, H=10)。数据集 = ref 约定 LeRobot (rad + 夹爪 [0,1], 76 mm = 1)。
指标 (每 --stride 帧一次请求, 只用前 8 步):
  * 关节误差: mean |pred - gt| (deg), 整体 + 按阶段;
  * 下降段: gt 在 8 步内 link7 高度降 > 1 cm 且当前高度 < 0.27 m 的帧, 预测降幅 / 真值降幅;
  * 抓取前悬停区 (当前高度 0.195-0.25 m 且夹爪开): 预测 8 步末高度 vs 真值;
  * 闭爪: gt 8 步内夹爪降 > 0.2 的帧里, 预测也降 > 0.2 的比例 (recall); 反之 precision。
用法 (A800): python offline_open_loop_eval.py --ds <lerobot ds> --port 9231 --episodes 0,6,12,18,24,30,36,42
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd

GRIP_MM = 76.0
H = 8


def decode(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9231)
    ap.add_argument("--episodes", default="0,6,12,18,24,30,36,42")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--prompt", default="put the blue block on the blue plate")
    ap.add_argument("--urdf-repo", default=None, help="real_machine 仓库根 (用 realstack.dynamics 做 FK); 缺省用简化 FK")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from openpi_client import websocket_client_policy as W
    fk = None
    if a.urdf_repo:
        sys.path.insert(0, a.urdf_repo)
        from realstack.dynamics.gravity import load_default_model
        m = load_default_model()
        fk = lambda q: float(m.link_transforms(np.asarray(q, float))["link7"][2, 3])  # noqa: E731
    ds = Path(a.ds)
    info = json.loads((ds / "meta/info.json").read_text())
    cli = W.WebsocketClientPolicy(a.host, a.port)
    rows = []
    t_all = time.time()
    for e in [int(x) for x in a.episodes.split(",")]:
        df = pd.read_parquet(ds / info["data_path"].format(episode_chunk=0, episode_index=e))
        s = np.stack(df["observation.state"].values).astype(np.float64)       # rad + grip[0,1]
        hi = decode(ds / info["video_path"].format(episode_chunk=0, video_key="observation.images.cam_high", episode_index=e))
        wr = decode(ds / info["video_path"].format(episode_chunk=0, video_key="observation.images.cam_wrist", episode_index=e))
        n = len(df)
        for t in range(0, n - H - 1, a.stride):
            st = np.concatenate([np.degrees(s[t, :7]), [s[t, 7] * GRIP_MM]]).astype(np.float32)
            out = cli.infer({"observation/image": hi[t], "observation/wrist_image": wr[t],
                             "observation/state": st, "prompt": a.prompt})["actions"]
            p = np.asarray(out, np.float64)[:H]
            pred = np.concatenate([np.radians(p[:, :7]), p[:, 7:8] / GRIP_MM], 1)
            gt = s[t + 1:t + 1 + H]
            r = {"ep": e, "t": t, "phase": t / n,
                 "jerr": float(np.degrees(np.abs(pred[:, :7] - gt[:, :7])).mean()),
                 "g_now": float(s[t, 7]), "g_gt": float(gt[-1, 7]), "g_pred": float(pred[-1, 7])}
            if fk:
                r.update(z_now=fk(s[t, :7]), z_gt=fk(gt[-1, :7]), z_pred=fk(pred[-1, :7]),
                         zmin_gt=min(fk(x) for x in gt[:, :7]), zmin_pred=min(fk(x) for x in pred[:, :7]))
            rows.append(r)
        print(f"ep{e}: {n} 帧, 累计请求 {len(rows)}, {time.time() - t_all:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    if a.out:
        R.to_csv(a.out, index=False)
    print(f"\n== 关节误差 (8 步平均, deg): 整体 {R.jerr.mean():.2f}  中位 {R.jerr.median():.2f}")
    for lo, hi_ in ((0, .3), (.3, .6), (.6, 1.01)):
        sel = R[(R.phase >= lo) & (R.phase < hi_)]
        print(f"   相位 {lo:.1f}-{hi_:.1f}: {sel.jerr.mean():.2f} (n={len(sel)})")
    if fk:
        dsc = R[(R.z_now - R.z_gt > 0.01) & (R.z_now < 0.27)]
        if len(dsc):
            ratio = (dsc.z_now - dsc.z_pred) / (dsc.z_now - dsc.z_gt)
            print(f"\n== 下降段 (真值 8 步内降 >1 cm, 当前 <0.27 m; n={len(dsc)}): 预测降幅/真值降幅 中位 {ratio.median():.2f} "
                  f"(1 = 跟训练一样下去; ≈0 = 不下去)  预测降 >5 mm 的比例 {np.mean(dsc.z_now - dsc.z_pred > 0.005):.0%}")
        hov = R[(R.z_now > 0.195) & (R.z_now < 0.25) & (R.g_now > 0.8)]
        if len(hov):
            print(f"== 抓取前悬停区 (0.195-0.25 m 且夹爪开; n={len(hov)}): 真值 8 步末 中位 {hov.z_gt.median():.3f} m / "
                  f"预测 {hov.z_pred.median():.3f} m; 预测 8 步内最低 中位 {hov.zmin_pred.median():.3f} vs 真值 {hov.zmin_gt.median():.3f}")
    cl = R[R.g_now - R.g_gt > 0.2]
    pc = R[R.g_now - R.g_pred > 0.2]
    if len(cl):
        hit = np.mean(cl.g_now - cl.g_pred > 0.2)
        prec = np.mean(pc.g_now - pc.g_gt > 0.2) if len(pc) else float("nan")
        print(f"== 闭爪: 真值要闭的帧 n={len(cl)}, 模型也闭 {hit:.0%}; 模型预测闭的帧 n={len(pc)}, 其中真值也闭 {prec:.0%}")


if __name__ == "__main__":
    main()

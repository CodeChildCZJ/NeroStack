"""批量审查 LeRobot dataset:列每条 episode 的关键指标,标红异常.

用法:
  python audit_dataset.py --dataset_dir ./nero_data/cube_to_box_v0

标准:
  - actual_fps < 25Hz                       (要求 30Hz 主循环)
  - qpos vs action mean diff > 10 deg       (主从异常 / 录到坏帧)
  - mp4 帧数 != parquet 行数                 (编码丢帧)
  - 时长 < 3s 或 > 60s                       (太短/太长)
  - max inter-frame dt > 100 ms              (主循环卡过)
"""
import argparse, io, json, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import cv2
import numpy as np
import pandas as pd


RED   = "\033[31m"
YEL   = "\033[33m"
GRN   = "\033[32m"
END   = "\033[0m"


def color(s, c):
    return f"{c}{s}{END}"


def audit_episode(dataset_dir: str, ep_idx: int) -> dict:
    ep = f"{ep_idx:06d}"
    pq = os.path.join(dataset_dir, "data", "chunk-000", f"episode_{ep}.parquet")
    mp4_w = os.path.join(dataset_dir, "videos", "chunk-000",
                         "observation.images.cam_wrist", f"episode_{ep}.mp4")
    mp4_h = os.path.join(dataset_dir, "videos", "chunk-000",
                         "observation.images.cam_high", f"episode_{ep}.mp4")
    res = {"idx": ep_idx, "issues": []}

    if not os.path.exists(pq):
        res["issues"].append(f"MISSING parquet")
        return res

    df = pd.read_parquet(pq)
    state = np.stack(df["observation.state"].values)
    action = np.stack(df["action"].values)
    ts = df["timestamp"].values
    T = len(df)
    duration = float(ts[-1] - ts[0]) if T > 1 else 0
    actual_fps = (T - 1) / duration if duration > 0 else 0

    res["T"] = T
    res["duration"] = duration
    res["actual_fps"] = actual_fps
    res["qpos_action_diff_mean"] = float(np.abs(state[:, :7] - action[:, :7]).mean())
    res["qpos_action_diff_max"] = float(np.abs(state[:, :7] - action[:, :7]).max())

    # 关节范围
    res["joint_range"] = (float(state[:, :7].min()), float(state[:, :7].max()))
    res["gripper_range"] = (float(state[:, 7].min()), float(state[:, 7].max()))

    # 帧间 dt 抖动
    if T > 2:
        dt = np.diff(ts)
        res["max_dt_ms"] = float(dt.max() * 1000)
    else:
        res["max_dt_ms"] = 0

    # mp4 帧数对照
    for name, mp4 in [("wrist", mp4_w), ("high", mp4_h)]:
        if not os.path.exists(mp4):
            res["issues"].append(f"MISSING mp4 {name}")
            continue
        cap = cv2.VideoCapture(mp4)
        n_mp4 = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        res[f"mp4_{name}_frames"] = n_mp4
        if n_mp4 != T:
            res["issues"].append(f"mp4_{name}={n_mp4} != parquet={T}")

    # 异常判定
    if actual_fps > 0 and actual_fps < 25:
        res["issues"].append(f"LOW_FPS={actual_fps:.1f}")
    if duration < 3:
        res["issues"].append(f"TOO_SHORT={duration:.1f}s")
    if duration > 60:
        res["issues"].append(f"TOO_LONG={duration:.1f}s")
    if res["qpos_action_diff_mean"] > 10:
        res["issues"].append(f"HIGH_DIFF_MEAN={res['qpos_action_diff_mean']:.1f}deg")
    if res["max_dt_ms"] > 100:
        res["issues"].append(f"DT_SPIKE={res['max_dt_ms']:.0f}ms")

    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    args = p.parse_args()

    info_json = os.path.join(args.dataset_dir, "meta", "info.json")
    if not os.path.exists(info_json):
        print(f"[err] not a LeRobot dataset: missing {info_json}")
        sys.exit(1)
    with open(info_json) as f:
        info = json.load(f)
    n_ep = info["total_episodes"]
    target_fps = info["fps"]
    print(f"\n=== {args.dataset_dir} ===")
    print(f"episodes: {n_ep}  target_fps: {target_fps}\n")

    print(f"{'ep':>3}  {'T':>5}  {'dur':>5}  {'fps':>5}  "
          f"{'L-F mean':>9}  {'L-F max':>8}  {'maxdt':>6}  "
          f"{'joint_rng':>16}  {'grip_rng':>13}  issues")
    print("-" * 130)
    bad = []
    for i in range(n_ep):
        r = audit_episode(args.dataset_dir, i)
        if "T" not in r:
            print(color(f"  {i:>3d}  [{', '.join(r['issues'])}]", RED))
            bad.append(i)
            continue
        line = (
            f"{r['idx']:>3d}  {r['T']:>5d}  {r['duration']:>5.1f}  "
            f"{r['actual_fps']:>5.1f}  {r['qpos_action_diff_mean']:>9.2f}  "
            f"{r['qpos_action_diff_max']:>8.2f}  {r['max_dt_ms']:>6.0f}  "
            f"[{r['joint_range'][0]:>+5.0f},{r['joint_range'][1]:>+5.0f}]  "
            f"[{r['gripper_range'][0]:>4.0f},{r['gripper_range'][1]:>4.0f}]  "
        )
        if r["issues"]:
            print(color(line + " ".join(r["issues"]), RED))
            bad.append(i)
        else:
            print(color(line + "OK", GRN))

    print()
    print(f"summary: total={n_ep}, OK={n_ep-len(bad)}, BAD={len(bad)}")
    if bad:
        print(f"BAD episodes: {bad}")
        print("  → consider deleting these or re-recording.")


if __name__ == "__main__":
    main()

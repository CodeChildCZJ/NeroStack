"""回放 LeRobot episode:左右拼接 2 路 mp4 + 实时 overlay qpos/action/gripper 数值.

用法:
  python replay_episode.py --dataset_dir ./nero_data/test_v0_lerobot --episode 0
  python replay_episode.py --dataset_dir ./nero_data/test_v0_lerobot   # 默认 episode 0
  python replay_episode.py --dataset_dir ./nero_data/test_v0_lerobot --episode 5 --speed 2.0

按键:
  SPACE  暂停 / 继续
  A/D    单帧后退/前进 (暂停时,Windows 上方向键不 work 用这俩)
  +/-    加速/减速
  ESC/q  退出
"""
import argparse, io, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import cv2
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--speed", type=float, default=1.0, help="播放倍速")
    args = p.parse_args()

    ep_str = f"{args.episode:06d}"
    pq = os.path.join(args.dataset_dir, "data", "chunk-000", f"episode_{ep_str}.parquet")
    mp4_wrist = os.path.join(args.dataset_dir, "videos", "chunk-000",
                             "observation.images.cam_wrist", f"episode_{ep_str}.mp4")
    mp4_high = os.path.join(args.dataset_dir, "videos", "chunk-000",
                            "observation.images.cam_high", f"episode_{ep_str}.mp4")
    for path in [pq, mp4_wrist, mp4_high]:
        if not os.path.exists(path):
            print(f"[err] missing {path}")
            return

    df = pd.read_parquet(pq)
    T = len(df)
    state = np.stack(df["observation.state"].values)   # (T, 16)
    action = np.stack(df["action"].values)             # (T, 16)
    ts = df["timestamp"].values

    cap_w = cv2.VideoCapture(mp4_wrist)
    cap_h = cv2.VideoCapture(mp4_high)
    fps = cap_w.get(cv2.CAP_PROP_FPS)
    print(f"[replay] episode {args.episode}  T={T} frames  fps={fps:.1f}")
    print(f"         duration: {ts[-1]:.2f}s")
    print(f"         state[0:7] joint range: [{state[:,:7].min():.1f}, {state[:,:7].max():.1f}] deg")
    print(f"         state[7]   gripper range: [{state[:,7].min():.1f}, {state[:,7].max():.1f}] mm")
    print(f"         action vs state J1-J7 mean diff: {np.abs(state[:,:7] - action[:,:7]).mean():.2f} deg")
    print()
    print("[keys] SPACE pause/play  A/D step  +/- speed  ESC quit")

    speed = args.speed
    paused = False
    t = 0
    # 当前帧缓存,seek 后或顺序读后填入
    cur_fw = None
    cur_fh = None
    need_seek = True   # 第一次或←/→ 后需要 seek

    while True:
        if need_seek:
            cap_w.set(cv2.CAP_PROP_POS_FRAMES, t)
            cap_h.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok_w, cur_fw = cap_w.read()
            ok_h, cur_fh = cap_h.read()
            need_seek = False
            if not ok_w or not ok_h:
                t = max(0, t - 1)
                need_seek = True
                continue
        # 正常播放:顺序读下一帧(快速,无 seek 开销)
        elif not paused:
            ok_w, nw = cap_w.read()
            ok_h, nh = cap_h.read()
            if ok_w and ok_h:
                cur_fw, cur_fh = nw, nh
                t = (t + 1) % T
                if t == 0:
                    need_seek = True   # 循环时 seek 回 0
            else:
                t = 0
                need_seek = True
                continue

        # 渲染当前缓存
        preview = np.concatenate([cur_fw, cur_fh], axis=1)

        lines = []
        lines.append(f"Episode {args.episode}  Frame {t}/{T-1}  t={ts[t]:.2f}s  speed={speed:.1f}x")
        if paused:
            lines.append(f"[PAUSED]")
        lines.append(f"qpos J1-J7: " + " ".join(f"{v:+6.1f}" for v in state[t, :7]))
        lines.append(f"actn J1-J7: " + " ".join(f"{v:+6.1f}" for v in action[t, :7]))
        lines.append(f"gripper qpos={state[t,7]:6.2f} mm  action={action[t,7]:6.2f} mm")
        diff = np.abs(state[t, :7] - action[t, :7]).mean()
        lines.append(f"avg |L-F| diff this frame: {diff:.2f} deg")

        y = 24
        for line in lines:
            cv2.putText(preview, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 2, cv2.LINE_AA)
            y += 24
        cv2.putText(preview, "WRIST", (10, preview.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(preview, "HIGH", (cur_fw.shape[1]+10, preview.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow(f"LeRobot Episode Replay", preview)

        delay = max(1, int(1000.0 / (fps * speed))) if not paused else 0
        key = cv2.waitKey(delay) & 0xFFFF
        if key == 27 or key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
        elif key in (83, ord('d'), ord('l'), 2555904):    # right (DSHOW: 2555904; ASCII d/l)
            t = min(T - 1, t + 1)
            need_seek = True
        elif key in (81, ord('a'), ord('j'), 2424832):    # left
            t = max(0, t - 1)
            need_seek = True
        elif key == ord('+') or key == ord('='):
            speed = min(8.0, speed * 1.5)
        elif key == ord('-') or key == ord('_'):
            speed = max(0.1, speed / 1.5)
        # 顺序播放由前面的 elif not paused 分支处理 (cap.read 已经推进了 t)

    cap_w.release()
    cap_h.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

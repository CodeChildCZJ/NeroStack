"""record_b_raw — B 线"读臂 shim": 把 NERO 流落成 AgileX 官方原始目录格式。

为什么需要这一截 (也只需要这一截):
  官方采集 `data_publish.py` 是 ROS + Piper, 订阅 /master/joint_* topic — NERO 走
  candleLight CAN、协议方言不同, 物理上驱不动。所以【只】把"读臂+读相机"这段换成
  我们验证过的 NERO CAN (CanStreamer + effector + CamStreamer), 落盘格式 100% 照官方,
  下游 data_sync → data_to_hdf5 → hdf5_to_lerobot 一行不改地吃。

落盘格式 (从官方 data_sync.py / data_to_hdf5.py 反推, 文件名=采集时间戳 float 秒):
  <out>/<episode_i>/camera/color/cam_high/<ts>.jpg     (BGR jpg; hdf5_to_lerobot 读时 BGR2RGB)
  <out>/<episode_i>/camera/color/cam_wrist/<ts>.jpg
  <out>/<episode_i>/arm/jointState/master/<ts>.json    {"position":[8],"velocity":[8],"effort":[8]}
  <out>/<episode_i>/arm/jointState/puppet/<ts>.json

state/action 语义 (= v8 recorder_controller 的修复版, 也 = 官方 puppet/master split):
  master(→action) = [leader 7 关节 deg, leader 夹爪]      (遥操作命令)
  puppet(→state)  = [follower 7 关节 deg, follower 夹爪 readback]   (真实反馈, 破 copycat)
  夹爪: 默认存 raw mm; 给 --grip-open-mm/--grip-closed-mm 则线性归一到 [0,1]
        (对齐官方 PUPPET_GRIPPER_NORMALIZE + 修闭合点非线性, Linux 建议)。

多路异步落盘 + 官方 30ms 同步:
  各路按自己的采集时间戳写 (leader ~200Hz / follower ~60Hz / cam ~30Hz), 仅当该路 ts
  前进才写 (去重)。data_sync 再按最近邻 30ms 对齐成 ~30Hz (相机受限), 真正跑官方同步逻辑。

⚠️ 急停在手 (czj 跑); 只读不发命令, 不 enable/disable 臂。

用法:
  python -m experiments.agilex_route.record_b_raw --out nero_data/pick_pink_sponge_b1_raw
  # 归一夹爪 (先看 overlay 实测开/合 mm):
  python -m experiments.agilex_route.record_b_raw --out ... --grip-open-mm 70 --grip-closed-mm 2
键:
  SPACE  开始/暂停录当前 episode      S  保存当前 episode 进下一条
  BACKSPACE  丢弃当前 episode         ESC  退出
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 复用 data_pipeline 的硬件层 (与 v8 采集同一套 CanStreamer / CamStreamer)
_CORE = str(Path(__file__).resolve().parent.parent.parent / "data_pipeline" / "core")
sys.path.insert(0, _CORE)
from can_streamer import CanStreamer        # noqa: E402
from cam_streamer import CamStreamer        # noqa: E402


# ───────────────────────── 硬件 bring-up ─────────────────────────
def setup_hardware(can_channel: str, cam_wrist_idx: int, cam_high_idx: int):
    """NERO robot + AGX 夹爪句柄 (读 follower 夹爪) + CanStreamer + 2 相机。
    任何中间步骤失败, 释放已起资源再 raise。"""
    robot = effector = can = cam_wrist = cam_high = None
    try:
        print("[init] connecting NERO via pyAgxArm ...")
        from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW
        cfg = create_agx_arm_config(
            robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
            interface="agx_cando", channel=can_channel,
        )
        robot = AgxArmFactory.create_arm(cfg)
        robot.connect()
        time.sleep(0.3)

        # follower 夹爪 readback 句柄 (= hardware_manager 同款; 只读, 不 enable)
        try:
            effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        except Exception as e:
            effector = None
            print(f"[init WARN] init_effector 失败, follower 夹爪将兜底 leader: {e!r}")

        bus = robot._ctx.get_comm().recv_bus
        print("[init] starting CanStreamer (leader + follower sniff) ...")
        can = CanStreamer(bus)
        can.start()

        print(f"[init] opening cam_wrist index={cam_wrist_idx} ...")
        cam_wrist = CamStreamer(cam_wrist_idx, "wrist", fps=30)
        cam_wrist.start()
        print(f"[init] opening cam_high  index={cam_high_idx} ...")
        cam_high = CamStreamer(cam_high_idx, "high", fps=30)
        cam_high.start()
        return robot, effector, can, cam_wrist, cam_high
    except BaseException as e:
        print(f"[init FAIL] {e!r} — releasing partial resources ...")
        teardown_hardware(robot, can, cam_wrist, cam_high)
        raise


def teardown_hardware(robot, can, cam_wrist, cam_high):
    # 顺序同 hardware_manager: cam → can.stop → robot.disconnect (让 SDK 自己关 bus)
    for label, fn in (
        ("cam_wrist", lambda: cam_wrist and cam_wrist.stop()),
        ("cam_high",  lambda: cam_high and cam_high.stop()),
        ("can",       lambda: can and can.stop()),
        ("robot",     lambda: robot and robot.disconnect(join_timeout=2.0)),
    ):
        try:
            fn()
        except Exception as e:
            print(f"[teardown:{label}] {e!r}")


def read_follower_gripper_mm(effector):
    """follower 真实夹爪 mm (SDK get_gripper_status, m→mm); 读不到 None。"""
    if effector is None:
        return None
    try:
        gs = effector.get_gripper_status()
        if gs is not None and getattr(gs, "msg", None) is not None:
            return float(gs.msg.value) * 1000.0
    except Exception:
        return None
    return None


def norm_grip(mm, open_mm, closed_mm):
    """raw mm → [0,1] (若给了 open/closed 边界), 否则原样 raw mm。"""
    if mm is None:
        return None
    if open_mm is None or closed_mm is None:
        return float(mm)
    lo, hi = (closed_mm, open_mm) if open_mm >= closed_mm else (open_mm, closed_mm)
    return float(np.clip((mm - lo) / (hi - lo + 1e-9), 0.0, 1.0))


# ───────────────────────── 原始落盘 ─────────────────────────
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


def parse_args():
    p = argparse.ArgumentParser(description="B 线读臂 shim: NERO → AgileX 原始格式")
    p.add_argument("--out", required=True, help="原始数据输出根目录 (含各 episode 子目录)")
    p.add_argument("--cam-wrist-idx", type=int, default=None)
    p.add_argument("--cam-high-idx", type=int, default=None)
    p.add_argument("--cam-mapping", default=None, help="cam_mapping.json (默认读 nero_data/)")
    p.add_argument("--can-channel", default="0")
    p.add_argument("--loop-hz", type=float, default=60.0, help="采样轮询频率 (各路按自身 ts 去重写)")
    p.add_argument("--grip-open-mm", type=float, default=None, help="夹爪全开 mm (给了则归一[0,1])")
    p.add_argument("--grip-closed-mm", type=float, default=None, help="夹爪全合 mm")
    p.add_argument("--start-index", type=int, default=None, help="起始 episode 序号 (默认接着已有的)")
    return p.parse_args()


def _resolve_cams(args):
    if args.cam_wrist_idx is not None and args.cam_high_idx is not None:
        return args.cam_wrist_idx, args.cam_high_idx
    mp = args.cam_mapping
    if mp is None:
        env = os.environ.get("NERO_DATA_DIR")
        root = Path(env) if env else Path(__file__).resolve().parent.parent.parent / "nero_data"
        mp = str(root / "cam_mapping.json")
    try:
        with open(mp) as f:
            m = json.load(f)
        return (args.cam_wrist_idx if args.cam_wrist_idx is not None else m.get("cam_wrist"),
                args.cam_high_idx if args.cam_high_idx is not None else m.get("cam_high"))
    except Exception:
        raise SystemExit(f"未指定相机 index 且读不到 {mp};请用 --cam-wrist-idx / --cam-high-idx")


def _next_index(out: Path, start) -> int:
    if start is not None:
        return start
    existing = [int(d.name.split("_")[-1]) for d in out.glob("episode_*") if d.is_dir()
                and d.name.split("_")[-1].isdigit()]
    return (max(existing) + 1) if existing else 0


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cam_wrist_idx, cam_high_idx = _resolve_cams(args)
    if cam_wrist_idx is None or cam_high_idx is None:
        raise SystemExit("相机 index 未确定")
    do_norm = args.grip_open_mm is not None and args.grip_closed_mm is not None
    print(f"[cfg] out={out}  cams wrist={cam_wrist_idx} high={cam_high_idx}  "
          f"grip={'norm[0,1]' if do_norm else 'raw mm'}")

    robot = effector = can = cam_wrist = cam_high = None
    try:
        robot, effector, can, cam_wrist, cam_high = setup_hardware(
            args.can_channel, cam_wrist_idx, cam_high_idx)
        time.sleep(0.3)

        ep_index = _next_index(out, args.start_index)
        print("=" * 60)
        print("  SPACE 开始/暂停   S 保存进下一条   BACKSPACE 丢弃   ESC 退出")
        print(f"  起始 episode = {ep_index}")
        print("=" * 60)

        writer: RawEpisodeWriter | None = None
        recording = False
        dt = 1.0 / args.loop_hz
        next_tick = time.monotonic()

        col_w, col_g, col_r, col_y = (255, 255, 255), (0, 255, 0), (0, 0, 255), (0, 255, 255)

        while True:
            now = time.monotonic()
            leader = can.leader_snapshot()
            follower = can.follower_snapshot()
            ws = cam_wrist.snapshot()
            hs = cam_high.snapshot()
            fg_mm = read_follower_gripper_mm(effector)

            if recording and writer is not None:
                # master(→action): leader 7 关节 + leader 夹爪命令
                lg = norm_grip(leader.gripper_mm, args.grip_open_mm, args.grip_closed_mm)
                master_pos = list(leader.joints_deg[:7]) + [lg if lg is not None else 0.0]
                writer.write_arm("master", leader.joints_ts, master_pos)
                # puppet(→state): follower 7 关节 + follower 夹爪 readback (兜底 leader)
                fg = fg_mm if fg_mm is not None else leader.gripper_mm
                fgn = norm_grip(fg, args.grip_open_mm, args.grip_closed_mm)
                puppet_pos = list(follower.joints_deg[:7]) + [fgn if fgn is not None else 0.0]
                writer.write_arm("puppet", follower.ts, puppet_pos)
                writer.write_cam("cam_high", hs.capture_ts, hs.rgb)
                writer.write_cam("cam_wrist", ws.capture_ts, ws.rgb)

            # ── overlay ──
            lines = [
                (f"[B-raw] episode #{ep_index}  out={out.name}", col_w),
                ("[REC]" if recording else "[IDLE]", col_r if recording else col_y),
                (f"Leader J: " + " ".join(f"{v:+6.1f}" for v in leader.joints_deg)
                 + f"  grip={leader.gripper_mm:6.1f}mm", col_w),
                (f"Follow J: " + " ".join(f"{v:+6.1f}" for v in follower.joints_deg)
                 + f"  grip={fg_mm if fg_mm is not None else -1:6.1f}mm(readback)", col_w),
            ]
            if writer is not None:
                lines.append((f"frames: {writer.summary()}", col_g))
            lines.append(("SPACE rec  S save  BKSP discard  ESC quit", col_y))

            il = ws.rgb if ws.rgb is not None else np.zeros((480, 640, 3), np.uint8)
            ir = hs.rgb if hs.rgb is not None else np.zeros((480, 640, 3), np.uint8)
            h = min(il.shape[0], ir.shape[0])
            canvas = np.concatenate([il[:h], ir[:h]], axis=1)
            y = 22
            for txt, c in lines:
                cv2.putText(canvas, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)
                y += 24
            cv2.imshow("B-raw recorder (NERO)", canvas)

            key = cv2.waitKey(1) & 0xFFFF
            if key == 27:                                  # ESC
                if recording and writer is not None:
                    print(f"\n[quit] 保存当前 episode #{ep_index}: {writer.summary()}")
                break
            elif key == ord(' '):                          # SPACE
                recording = not recording
                if recording and writer is None:
                    writer = RawEpisodeWriter(out / f"episode_{ep_index}")
                    print(f"\n[REC START] episode #{ep_index} -> {writer.dir}")
                elif recording:
                    print(f"\n[REC RESUME] #{ep_index}")
                else:
                    print(f"\n[REC PAUSE] #{ep_index}: {writer.summary() if writer else ''}")
            elif key in (ord('s'), ord('S')):              # S = save → next
                if writer is None or sum(writer.counts.values()) == 0:
                    print("\n[SAVE] 当前为空, 跳过")
                else:
                    print(f"\n[SAVED] episode #{ep_index}: {writer.summary()}  -> {writer.dir}")
                    ep_index += 1
                    writer = None
                    recording = False
            elif key in (8, 127):                          # BACKSPACE
                if writer is not None:
                    print(f"\n[DISCARD] 删 {writer.dir}")
                    try:
                        shutil.rmtree(writer.dir)
                    except Exception as e:
                        print(f"  rmtree warn: {e!r}")
                    writer = None
                recording = False

            next_tick += dt
            sl = next_tick - time.monotonic()
            if sl > 0:
                time.sleep(sl)
            else:
                next_tick = time.monotonic()

    except KeyboardInterrupt:
        print("\n[Ctrl-C]")
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        teardown_hardware(robot, can, cam_wrist, cam_high)
        print("[clean exit]")


if __name__ == "__main__":
    main()

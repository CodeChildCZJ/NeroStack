"""VLA 数据采集主程序.

主时钟 time.monotonic() (防 NTP 跳变),默认 50Hz.
DP 风格 UX:
  SPACE     开始 / 暂停录制(可中途暂停继续 — 仍在同一 episode buffer 累积)
  S         保存当前 episode 到 hdf5,清缓冲,准备下一条
  BACKSPACE 物理删除当前 episode(buffer 清空,不写盘)
  ESC       退出

--dry_run:不开 cv2 窗口,只跑 N 秒采样,打印健康度 + ticks/sec.

数据源(BLOCKER 2 fix):
  Leader joints/gripper 和 Follower joints 都从 CanStreamer 单 bus reader sniff.
  SDK get_joint_angles 与 CanStreamer 共享 bus 会偷 reply → 已禁用.
  只有低频 get_arm_status (~2Hz) 仍走 SDK,即使偶尔 timeout 不影响数据.
"""
import argparse
import io
import os
import sys
import time
from typing import Dict, Tuple

# 强制 UTF-8 输出(Windows 控制台默认 GBK 会爆中文)
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except Exception:
    pass

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from can_streamer import CanStreamer
from cam_streamer import CamStreamer
from recorder import EpisodeBuffer, LeRobotRecorder, DIAG_SRCS


# 主从态判定阈值
MASTER_SLAVE_LOSS_MS = 500    # arm_status != 0x00 持续 > 此值 → UI 红字
STALE_AGE_MS = 100            # 任一源 age_ms > 此值 → UI 黄字
LOW_FPS_RATIO = 0.85          # 实际 fps < target * 此值 → 弹警告


# ---------------------------------------------------------------------------
# qpos / action 严格 16 维布局
# ---------------------------------------------------------------------------
def build_qpos(follower_joints_7_deg, leader_gripper_mm) -> np.ndarray:
    """[0:7]=follower joints deg, [7]=leader gripper mm (主从硬件级跟随),
    [8:16]=0 (左臂占位)."""
    q = np.zeros(16, dtype=np.float32)
    q[0:7] = np.asarray(follower_joints_7_deg, dtype=np.float32)[:7]
    q[7] = float(leader_gripper_mm)
    return q


def build_action(leader_joints_7_deg, leader_gripper_mm) -> np.ndarray:
    """[0:7]=leader joints deg, [7]=leader gripper mm, [8:16]=0."""
    a = np.zeros(16, dtype=np.float32)
    a[0:7] = np.asarray(leader_joints_7_deg, dtype=np.float32)[:7]
    a[7] = float(leader_gripper_mm)
    return a


# ---------------------------------------------------------------------------
# Diagnostics: 每源 age_ms
# ---------------------------------------------------------------------------
def build_diagnostics(
    now: float, leader_snap, follower_snap, cam_wrist_snap, cam_high_snap
) -> Dict[str, float]:
    def age(ts):
        return (now - ts) * 1000.0 if ts > 0 else -1.0
    return {
        "leader_joints": age(leader_snap.joints_ts),
        "leader_gripper": age(leader_snap.gripper_ts),
        "follower_joints": age(follower_snap.ts),
        "cam_wrist": age(cam_wrist_snap.capture_ts),
        "cam_high": age(cam_high_snap.capture_ts),
    }


# ---------------------------------------------------------------------------
# 主从态检测
# ---------------------------------------------------------------------------
def query_master_slave_alive(robot) -> Tuple[bool, str]:
    """返回 (alive, label).alive=True 当 ctrl_mode=0x06 且 arm_status=0x00."""
    try:
        ret = robot.get_arm_status()
        if ret is None or not hasattr(ret, "msg"):
            return False, "no status"
        msg = ret.msg
        ctrl = getattr(msg, "ctrl_mode", None)
        if ctrl is None and isinstance(msg, dict):
            ctrl = msg.get("ctrl_mode")
        st = getattr(msg, "arm_status", None)
        if st is None and isinstance(msg, dict):
            st = msg.get("arm_status")
        if ctrl == 0x06 and st == 0x00:
            return True, "ctrl=0x06 st=0x00"
        return False, f"ctrl={ctrl} st={st}"
    except Exception as e:
        return False, f"err:{type(e).__name__}"


# ---------------------------------------------------------------------------
# Hardware bring-up (BLOCKER 1: setup_hardware 自身保证部分失败不泄漏)
# ---------------------------------------------------------------------------
def setup_hardware(can_channel: str, cam_wrist_idx: int, cam_high_idx: int,
                   cam_fps_hint: int = 30):
    """启动 NERO SDK + CanStreamer (leader + follower sniff) + 2 路相机.
    返回 (robot, can_streamer, cam_wrist, cam_high).

    cam_wrist  = 腕部相机 (装在 follower 末端)
    cam_high   = 第三视角相机 (高位俯视)

    BLOCKER 1 fix: 任何中间步骤失败,把已起的资源全部 stop/release 再 raise.
    """
    robot = None
    can_streamer = None
    cam_wrist = None
    cam_high = None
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
        bus = robot._ctx.get_comm().recv_bus

        print("[init] starting CanStreamer (leader + follower sniff) ...")
        can_streamer = CanStreamer(bus)
        can_streamer.start()

        print(f"[init] opening cam_wrist index={cam_wrist_idx} (fps_hint={cam_fps_hint}) ...")
        cam_wrist = CamStreamer(cam_wrist_idx, "wrist", fps=cam_fps_hint)
        cam_wrist.start()

        print(f"[init] opening cam_high  index={cam_high_idx} (fps_hint={cam_fps_hint}) ...")
        cam_high = CamStreamer(cam_high_idx, "high", fps=cam_fps_hint)
        cam_high.start()

        return robot, can_streamer, cam_wrist, cam_high
    except BaseException as e:
        print(f"[init FAIL] {e!r} — releasing partially-initialised resources ...")
        teardown_hardware(robot, can_streamer, cam_wrist, cam_high)
        raise


def teardown_hardware(robot, can_streamer, cam_wrist, cam_high):
    for label, fn in (
        ("cam_wrist",    lambda: cam_wrist and cam_wrist.stop()),
        ("cam_high",     lambda: cam_high and cam_high.stop()),
        ("can_streamer", lambda: can_streamer and can_streamer.stop()),
        ("robot",        lambda: robot and robot.disconnect()),
    ):
        try:
            fn()
        except Exception as e:
            print(f"[teardown:{label}] {e!r}")


# ---------------------------------------------------------------------------
# Dry-run
# ---------------------------------------------------------------------------
def run_dry(args):
    print(f"[dry_run] target fps={args.fps}, duration={args.dry_run_seconds}s")
    robot = can_streamer = cam_wrist = cam_high = None
    try:
        robot, can_streamer, cam_wrist, cam_high = setup_hardware(
            args.can_channel, args.cam_wrist, args.cam_high,
            cam_fps_hint=min(args.fps, 30),
        )
        time.sleep(0.3)   # 给后台线程几跳

        print("=" * 70)
        print(f"[run] sampling {args.dry_run_seconds}s at {args.fps}Hz ticks (no GUI) ...")
        print("=" * 70)

        t0 = time.monotonic()
        dt = 1.0 / args.fps
        next_tick = t0
        tick_count = 0
        deadline = t0 + args.dry_run_seconds
        stale_counts = {s: 0 for s in DIAG_SRCS}

        leader = can_streamer.leader_snapshot()
        follower = can_streamer.follower_snapshot()

        while time.monotonic() < deadline:
            now = time.monotonic()
            leader = can_streamer.leader_snapshot()
            follower = can_streamer.follower_snapshot()
            wrist_snap = cam_wrist.snapshot()
            high_snap = cam_high.snapshot()
            ages = build_diagnostics(now, leader, follower, wrist_snap, high_snap)
            for s, ag in ages.items():
                if ag < 0 or ag > STALE_AGE_MS:
                    stale_counts[s] += 1

            tick_count += 1
            next_tick += dt
            sleep_left = next_tick - time.monotonic()
            if sleep_left > 0:
                time.sleep(sleep_left)
            else:
                next_tick = time.monotonic()

        elapsed = time.monotonic() - t0
        print()
        print(f"[ticks]  {tick_count} / {elapsed:.2f}s = {tick_count/elapsed:.1f} Hz (target {args.fps})")
        print()
        print(f"[CAN]            {can_streamer.health()}")
        print(f"[CAM wrist]      {cam_wrist.health()}")
        print(f"[CAM high]       {cam_high.health()}")
        ms_alive, ms_label = query_master_slave_alive(robot)
        print(f"[MasterSlave]    alive={ms_alive}  ({ms_label})")
        print()
        print(f"[follower deg]   {[f'{v:+6.1f}' for v in follower.joints_deg]}")
        print(f"[leader deg]     {[f'{v:+6.1f}' for v in leader.joints_deg]}")
        print(f"[leader grip mm] {leader.gripper_mm:.2f}")
        print()
        print("[staleness (>100ms or missing) per source, ticks]")
        for s, c in stale_counts.items():
            pct = 100.0 * c / max(tick_count, 1)
            flag = "  OK" if pct < 5 else " WARN"
            print(f"  {s:<18s} {c:5d}  ({pct:5.1f}%) {flag}")
        cam_wrist_fps = cam_wrist.health()["fps_actual"]
        cam_high_fps = cam_high.health()["fps_actual"]
        if args.fps > 30 and (cam_wrist_fps < args.fps * 0.9 or cam_high_fps < args.fps * 0.9):
            print()
            print(f"[NOTE] DaBai DCW USB physical cap ~30fps; wrist={cam_wrist_fps:.1f} high={cam_high_fps:.1f}.")
            print("       Target fps > 30 will produce repeated image frames (joints still 100Hz).")
    finally:
        teardown_hardware(robot, can_streamer, cam_wrist, cam_high)
        print("[clean exit]")


# ---------------------------------------------------------------------------
# Interactive collection
# ---------------------------------------------------------------------------
def make_preview(img_l, img_r, overlay_lines) -> np.ndarray:
    """左右拼图 + 多行 overlay."""
    if img_l is None:
        img_l = np.zeros((480, 640, 3), dtype=np.uint8)
    if img_r is None:
        img_r = np.zeros((480, 640, 3), dtype=np.uint8)
    h = min(img_l.shape[0], img_r.shape[0])
    canvas = np.concatenate([img_l[:h], img_r[:h]], axis=1)
    y = 22
    for line, color in overlay_lines:
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        y += 22
    return canvas


def _waiting_sources(leader, follower, wrist_snap, high_snap) -> list:
    """BLOCKER 3: 列出哪些源还没收到首帧(ts=0 或 rgb=None)."""
    waiting = []
    if leader.joints_ts <= 0:
        waiting.append("leader_joints")
    if leader.gripper_ts <= 0:
        waiting.append("leader_gripper")
    if follower.ts <= 0:
        waiting.append("follower_joints")
    if wrist_snap.rgb is None:
        waiting.append("cam_wrist")
    if high_snap.rgb is None:
        waiting.append("cam_high")
    return waiting


def run_interactive(args):
    if args.fps > 30:
        print(f"[WARN] DaBai DCW physical cap ~30fps; --fps {args.fps} → 图像将有重复帧 "
              "(关节数据 OK,只是图像 stale).")

    robot = can_streamer = cam_wrist = cam_high = None
    try:
        robot, can_streamer, cam_wrist, cam_high = setup_hardware(
            args.can_channel, args.cam_wrist, args.cam_high,
            cam_fps_hint=min(args.fps, 30),
        )
        time.sleep(0.3)

        recorder = LeRobotRecorder(args.dataset_dir, args.task, fps=args.fps)
        print(f"[Recorder] dataset_dir = {args.dataset_dir}")
        print(f"[Recorder] task        = '{args.task}'")
        print(f"[Recorder] next idx    = {recorder.next_idx}")
        print(f"[Recorder] target fps  = {args.fps}")
        print()
        print("=" * 60)
        print("  SPACE     start / pause recording (same episode buffer)")
        print("  S         save current episode -> LeRobot mp4+parquet -> next")
        print("  BACKSPACE discard current episode (buffer wiped)")
        print("  ESC       quit")
        print("=" * 60)

        buf = EpisodeBuffer()
        recording = False
        dt = 1.0 / args.fps
        next_tick = time.monotonic()
        last_fps_calc = time.monotonic()
        tick_count = 0
        actual_fps = 0.0
        skipped_for_waiting = 0     # BLOCKER 3 diag: 因等首帧而 skip 的 tick 数

        ms_lost_since: float = 0.0   # 主从态丢失起始时间(0=未丢)
        ms_label = ""

        # 后台 save 线程状态
        import threading
        save_thread: "threading.Thread | None" = None
        save_result = {"ok": None, "path": None, "err": None, "ep_idx": -1, "n_frames": 0, "start_ts": 0.0}
        save_lock = threading.Lock()

        def _is_saving() -> bool:
            return save_thread is not None and save_thread.is_alive()

        col_red = (0, 0, 255)
        col_grn = (0, 255, 0)
        col_wht = (255, 255, 255)
        col_yel = (0, 255, 255)
        col_orng = (0, 165, 255)

        while True:
            now = time.monotonic()
            leader = can_streamer.leader_snapshot()
            follower = can_streamer.follower_snapshot()
            wrist_snap = cam_wrist.snapshot()
            high_snap = cam_high.snapshot()
            ages = build_diagnostics(now, leader, follower, wrist_snap, high_snap)

            qpos = build_qpos(follower.joints_deg, leader.gripper_mm)
            action = build_action(leader.joints_deg, leader.gripper_mm)

            # 主从态检测(每 ~0.5s 实际 query 一次,不每帧 — get_arm_status 也是阻塞)
            if int(now * 2) != int((now - dt) * 2):
                ms_alive, ms_label = query_master_slave_alive(robot)
                if ms_alive:
                    ms_lost_since = 0.0
                else:
                    if ms_lost_since == 0.0:
                        ms_lost_since = now

            # --- 录制 gate (BLOCKER 3: 所有源都收到首帧才 append) ---
            # FIX: saving 期间禁止 add_frame,LeRobotDataset 内部 episode_buffer
            # 不能并发(主线程 add_frame 跟后台 save_episode 共享同一 dict)
            waiting = _waiting_sources(leader, follower, wrist_snap, high_snap)
            if recording and _is_saving():
                # saving 中不应该 recording,理论上 SPACE 被禁了不会到这
                pass
            elif recording:
                if not waiting:
                    # cam_streamer 返回 BGR;LeRobot 要 RGB
                    rgb_wrist = cv2.cvtColor(wrist_snap.rgb, cv2.COLOR_BGR2RGB)
                    rgb_high = cv2.cvtColor(high_snap.rgb, cv2.COLOR_BGR2RGB)
                    try:
                        recorder.add_frame(qpos, action, rgb_wrist, rgb_high)
                    except Exception as e:
                        # LeRobot validate_frame 失败 — 不让一帧崩掉整个 session
                        print(f"[add_frame FAIL] {e!r} — skipping frame")
                    else:
                        buf.note_frame(now, ages)
                else:
                    skipped_for_waiting += 1

            # --- overlay ---
            lines = []
            lines.append((f"Task: {args.task}", col_wht))
            lines.append((
                f"Episode #{recorder.next_idx}  frames={len(buf)}  "
                f"target={args.fps}Hz  actual={actual_fps:5.1f}Hz",
                col_wht,
            ))
            rec_label = "[REC]" if recording else "[IDLE]"
            rec_color = col_red if recording else col_yel
            lines.append((rec_label, rec_color))

            # BLOCKER 3: 等首帧 UI 提示
            if waiting:
                lines.append((
                    f"WAITING FOR: {' '.join(waiting)} (no frames buffered)",
                    col_orng,
                ))

            # freq 警告
            if recording and not waiting and actual_fps > 0 and actual_fps < args.fps * LOW_FPS_RATIO:
                lines.append((
                    f"!! FREQ LOW ({actual_fps:.1f}<{args.fps*LOW_FPS_RATIO:.0f}Hz) consider BACKSPACE re-record",
                    col_red,
                ))

            # 主从态
            if ms_lost_since > 0 and (now - ms_lost_since) * 1000 > MASTER_SLAVE_LOSS_MS:
                lost_ms = (now - ms_lost_since) * 1000
                lines.append((f"!! MASTER/SLAVE LOST {lost_ms:.0f}ms ({ms_label})", col_red))
            else:
                lines.append(("MasterSlave: OK", col_grn))

            # staleness(每源,排除尚未到首帧的源 — 那些已在 WAITING 行显示)
            stale_list = []
            for s, ag in ages.items():
                if ag < 0:
                    continue   # 没首帧的源不重复报
                if ag > STALE_AGE_MS:
                    stale_list.append(f"{s}={ag:.0f}ms")
            if stale_list:
                lines.append((f"STALE: " + " ".join(stale_list), col_orng))

            lines.append((
                f"Leader  J: " + " ".join(f"{v:+6.1f}" for v in leader.joints_deg) +
                f"  grip={leader.gripper_mm:5.1f}mm",
                col_wht,
            ))
            lines.append((
                f"Follow J: " + " ".join(f"{v:+6.1f}" for v in follower.joints_deg),
                col_wht,
            ))
            # 后台 save 状态(显示 + 完成处理)
            if _is_saving():
                elapsed = time.monotonic() - save_result["start_ts"]
                lines.append((
                    f"SAVING ep #{save_result['ep_idx']} ({save_result['n_frames']} frames) ... {elapsed:.1f}s",
                    col_yel,
                ))
            else:
                # 检查刚完成的 save 结果
                with save_lock:
                    if save_result["ok"] is True:
                        print(f"\n[SAVED] {save_result['path']}  "
                              f"(ep #{save_result['ep_idx']}, {save_result['n_frames']} frames)")
                        save_result["ok"] = None   # 清,避免重复 print
                    elif save_result["ok"] is False:
                        print(f"\n[SAVE FAIL ep #{save_result['ep_idx']}] {save_result['err']}")
                        save_result["ok"] = None

            lines.append((
                "[SPACE] rec  [S] save  [BKSP] discard  [ESC] quit",
                col_yel,
            ))

            preview = make_preview(wrist_snap.rgb, high_snap.rgb, lines)
            cv2.imshow("VLA Data Collector (NERO)", preview)

            # --- 键盘 ---
            key = cv2.waitKey(1) & 0xFFFF
            if key == 27:                                # ESC
                print("\n[quit]")
                break
            elif key == ord(' '):                        # SPACE
                if _is_saving():
                    print("\n[SPACE] ignored — still SAVING previous episode, please wait.")
                    continue
                recording = not recording
                if recording:
                    if len(buf) == 0:
                        skipped_for_waiting = 0
                        print(f"\n[REC START] episode #{recorder.next_idx}")
                        if waiting:
                            print(f"           (still waiting for first frame from: {waiting} — "
                                  f"buffer will start accumulating once all sources alive)")
                    else:
                        print(f"\n[REC RESUME] continuing episode "
                              f"#{recorder.next_idx} ({len(buf)} frames so far)")
                else:
                    print(f"\n[REC PAUSE] {len(buf)} frames buffered "
                          f"({buf.duration_s():.1f}s, {buf.actual_fps():.1f}Hz, "
                          f"{skipped_for_waiting} ticks skipped waiting)")
            elif key in (ord('s'), ord('S')):            # S = save (后台线程)
                if _is_saving():
                    print("\n[SAVE] previous save still in progress, waiting for it ...")
                    save_thread.join()    # 等前一条编码完再保存这条
                    with save_lock:
                        if save_result["ok"] is True:
                            print(f"[SAVED prev] {save_result['path']}")
                            save_result["ok"] = None
                        elif save_result["ok"] is False:
                            print(f"[SAVE FAIL prev ep #{save_result['ep_idx']}] {save_result['err']}")
                            save_result["ok"] = None
                if len(buf) == 0:
                    print("\n[SAVE] buffer empty, nothing to save")
                else:
                    af = buf.actual_fps()
                    if af > 0 and af < args.fps * LOW_FPS_RATIO:
                        print(f"\n[SAVE] !! FREQ LOW: actual {af:.1f}Hz < {args.fps*LOW_FPS_RATIO:.0f}Hz.")
                        print("           saving anyway (operator decision).")
                    recording = False
                    n_frames = len(buf)
                    ep_idx_at_save = recorder.next_idx
                    print(f"\n[SAVE] dispatch background save: ep #{ep_idx_at_save} ({n_frames} frames) ...")

                    def _bg_save(_buf=buf, _ep=ep_idx_at_save, _n=n_frames):
                        with save_lock:
                            save_result["ok"] = None
                            save_result["path"] = None
                            save_result["err"] = None
                            save_result["ep_idx"] = _ep
                            save_result["n_frames"] = _n
                            save_result["start_ts"] = time.monotonic()
                        try:
                            p = recorder.save(_buf)
                            with save_lock:
                                save_result["ok"] = True
                                save_result["path"] = p
                        except Exception as e:
                            with save_lock:
                                save_result["ok"] = False
                                save_result["err"] = repr(e)

                    # 立刻把 EpisodeBuffer 给后台线程,主线程换新 buf 准备下一条
                    # (新 buf 立刻可用,主循环可继续录,但 recorder.next_idx 在 save 完成后递增)
                    buf_for_save = buf
                    buf = EpisodeBuffer()
                    save_thread = threading.Thread(
                        target=_bg_save,
                        kwargs={"_buf": buf_for_save},
                        daemon=False,
                        name=f"save-ep{ep_idx_at_save}",
                    )
                    save_thread.start()
                    skipped_for_waiting = 0
            elif key in (8, 127):                        # BACKSPACE
                recording = False
                n = len(buf)
                try:
                    recorder.discard()
                except Exception as e:
                    print(f"\n[DISCARD warn] {e!r}")
                buf.clear()
                skipped_for_waiting = 0
                print(f"\n[DISCARD] wiped {n} frames; buffer empty.")

            # --- fps 统计 ---
            tick_count += 1
            if now - last_fps_calc >= 1.0:
                actual_fps = tick_count / (now - last_fps_calc)
                tick_count = 0
                last_fps_calc = now

            # --- 节拍 ---
            next_tick += dt
            sleep_left = next_tick - time.monotonic()
            if sleep_left > 0:
                time.sleep(sleep_left)
            else:
                next_tick = time.monotonic()

    except KeyboardInterrupt:
        print("\n[Ctrl-C]")
    finally:
        # 等后台 save 完成(若有)
        if save_thread is not None and save_thread.is_alive():
            print(f"\n[exit] waiting for background save to finish ...")
            save_thread.join(timeout=30.0)
            with save_lock:
                if save_result["ok"] is True:
                    print(f"[SAVED] {save_result['path']}")
                elif save_result["ok"] is False:
                    print(f"[SAVE FAIL] {save_result['err']}")
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        teardown_hardware(robot, can_streamer, cam_wrist, cam_high)
        print("[clean exit]")


def _default_cam_mapping_path() -> str:
    """避免跨包依赖 nero_data_ui — inline 同样的逻辑."""
    import os
    from pathlib import Path
    env = os.environ.get("NERO_DATA_DIR")
    if env:
        return str(Path(env) / "cam_mapping.json")
    project_root = Path(__file__).resolve().parent.parent.parent
    return str(project_root / "nero_data" / "cam_mapping.json")


DEFAULT_CAM_MAPPING = _default_cam_mapping_path()


def _load_cam_mapping(path: str) -> dict:
    """读 cam_mapping.json,失败返回空 dict."""
    try:
        import json
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, help="自然语言任务描述")
    p.add_argument("--dataset_dir", required=True, help="LeRobotDataset 输出根目录 (含 meta/ data/ videos/)")
    p.add_argument("--cam_wrist", type=int, default=None,
                   help=f"腕部相机 cv2 index;默认读 {DEFAULT_CAM_MAPPING}")
    p.add_argument("--cam_high", type=int, default=None,
                   help="第三视角相机 cv2 index;默认读 cam_mapping.json")
    p.add_argument("--cam_mapping", default=DEFAULT_CAM_MAPPING,
                   help="相机映射 json 路径")
    p.add_argument("--fps", type=int, default=30,
                   help="主循环目标 fps (默认 30,跟 DaBai DCW 物理上限对齐).")
    p.add_argument("--can_channel", default="0", help="candleLight CAN channel")
    p.add_argument("--dry_run", action="store_true",
                   help="跑 N 秒采样打印健康度,不开 cv2,不写盘")
    p.add_argument("--dry_run_seconds", type=int, default=5)
    args = p.parse_args()

    # 命令行不传 -> 读 mapping json
    mapping = _load_cam_mapping(args.cam_mapping)
    if args.cam_wrist is None:
        args.cam_wrist = mapping.get("cam_wrist")
    if args.cam_high is None:
        args.cam_high = mapping.get("cam_high")
    if args.cam_wrist is None or args.cam_high is None:
        p.error(
            f"未指定相机 index 且 {args.cam_mapping} 没记录.\n"
            f"  先跑: python tools/setup_cam_mapping.py\n"
            f"  或:   --cam_wrist N --cam_high N"
        )
    print(f"[cam] wrist={args.cam_wrist}  high={args.cam_high}  (source: "
          f"{'cli' if args.cam_wrist != mapping.get('cam_wrist') else args.cam_mapping})")
    return args


def main():
    args = parse_args()
    if args.dry_run:
        run_dry(args)
    else:
        run_interactive(args)


if __name__ == "__main__":
    main()

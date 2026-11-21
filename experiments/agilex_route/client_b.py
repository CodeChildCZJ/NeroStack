"""client_b — B 线 (agilex openpi) 真机部署 client。

对接 Linux 的 pi05_nero_b1 (官方 openpi-agilex 单臂 DROID 模板, 原生 8 维)。
与 A 线 (vla/client + nero_env.get_observation/apply_action) 的差异 = 严格按 Linux 定死的部署契约:

  obs (平级键, 不嵌套):
    observation/image        = cam_high  480x640 RGB uint8 原图 (server 内部 resize_with_pad, client 不 resize)
    observation/wrist_image  = cam_wrist 480x640 RGB uint8 原图
    observation/state        = 8 维 float32 [follower j1..j7 deg 原生, follower 夹爪 raw mm]  (★follower 不是 leader)
    prompt                   = 'pick the pink sponge and place it in the blue bucket'
  action:
    server 返回【已是绝对值】(关节绝对 deg = server 内部 AbsoluteActions delta+我们发的 follower state;
    夹爪 dim7 绝对 mm)。client 直接下发, 绝不再自己 +state。chunk=10 帧 (horizon=10) 消费完再 re-infer。

复用 nero_env 的硬件层 (cameras / _read_arm_state follower readback / _send_arm_action 绝对下发 / reset SAFE_HOME),
只换 obs 构造 (8 维 + 480x640 原图 + 平级键) 和 action 解码 (直接绝对下发)。

⚠️ 真机: czj 急停在手。
用法:
  python -m experiments.agilex_route.client_b --host 127.0.0.1 --port 9096 --live-viz --log-trajectory --traj-tag b1_3k
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from vla.protocol import HOST, CONTROL_HZ, ACTION_HORIZON as _PROTOCOL_ACTION_HORIZON
from vla.safety import SafetyFilter
from vla.nero_env import NeroEnvironment
from vla.async_prefetch_broker import AsyncPrefetchBroker

try:
    from openpi_client import action_chunk_broker, websocket_client_policy
except ImportError as e:
    print(f"[client_b] 缺 openpi-client: pip install openpi-client ({e!r})", file=sys.stderr)
    sys.exit(1)

PROMPT_DEFAULT = "pick the pink sponge and place it in the blue bucket"
# 2026-08-13 czj: 单一真相源 —— 跟 vla/protocol.py 走, 别在这儿再定一个。
# 原来这里写死 10 ("Linux 契约: B chunk = 10 帧"), 结果 czj 定的"方案C 全体统一 8"改了 protocol.py
# 却对本文件完全无效, 不显式带 --action-horizon 就静悄悄按 10 跑, 日志里看不出来。
# ⚠️ chunk 长度(server 吐几帧) ≠ horizon(client 消费几帧再 re-infer); B chunk=10, 取前 8 用没问题。
# 要复现 6 月 ref 生产线的历史成绩, 命令行显式 --action-horizon 10。
ACTION_HORIZON_B = _PROTOCOL_ACTION_HORIZON


class _Mp4Recorder:
    """把每帧 (cam_high | cam_wrist) 并排写 mp4 —— 存的就是模型真看到的那两张原图。

    2026-08-13 czj 要看录像才加的。原来 B 线一帧都不录 (client_b 不走 nero_env.get_observation,
    而 A 线的 mp4 写帧挂在那里面), 所以 6 月 ref 那批只有 npz 没视频 —— 设计如此, 不是故障。
    这里自己写一份, 不去动 nero_env (那是 A 线共用代码, 改了会波及 ref 的输入路径)。
    """

    def __init__(self, path: Path, fps: float):
        self.path = path
        self.fps = float(fps)
        self._w = None
        self._dead = False      # 开不了就永久放弃, 不每帧重试 (A 线 nero_env:592 就是这个 bug)
        self.n = 0

    def write(self, high_rgb: np.ndarray, wrist_rgb: np.ndarray) -> None:
        if self._dead:
            return
        try:
            if wrist_rgb.shape[:2] != high_rgb.shape[:2]:
                wrist_rgb = cv2.resize(wrist_rgb, (high_rgb.shape[1], high_rgb.shape[0]))
            frame = cv2.cvtColor(np.hstack([high_rgb, wrist_rgb]), cv2.COLOR_RGB2BGR)
            if self._w is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                h, w = frame.shape[:2]
                self._w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (w, h))
                if not self._w.isOpened():
                    print(f"[client_b] ⚠ mp4 打不开 {self.path}, 本次不录像 (npz 不受影响)")
                    self._w, self._dead = None, True
                    return
                print(f"[client_b] mp4 录像 -> {self.path}  ({w}x{h} @ {self.fps:g}fps, 左=high 右=wrist)")
            self._w.write(frame)
            self.n += 1
        except Exception as e:
            print(f"[client_b] ⚠ mp4 写帧失败 {e!r}, 停止录像 (npz 不受影响)")
            self._dead = True

    def close(self) -> None:
        if self._w is not None:
            self._w.release()
            self._w = None
            print(f"[client_b] mp4 saved -> {self.path} ({self.n} 帧)")


def build_b_obs(env: NeroEnvironment, prompt: str) -> dict:
    """按 B 契约构造 obs: 8 维 follower state + 480x640 原图 + 平级键。"""
    # state: follower readback [j0..j6 deg, follower 夹爪 mm] —— nero_env._read_arm_state 正是这个
    state8 = env._read_arm_state().astype(np.float32)   # (8,)
    env._last_state = state8

    # 图像: CamStreamer 原生 BGR 640x480 → RGB 480x640, 不 resize (server 内部 resize_with_pad)
    def _raw_rgb(streamer):
        snap = streamer.snapshot()
        if snap.rgb is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        return cv2.cvtColor(snap.rgb, cv2.COLOR_BGR2RGB).astype(np.uint8)

    high_rgb = _raw_rgb(env._cam_high)
    wrist_rgb = _raw_rgb(env._cam_wrist)
    return {
        "observation/image": high_rgb,
        "observation/wrist_image": wrist_rgb,
        "observation/state": state8,
        "prompt": prompt,
    }


def parse_args():
    p = argparse.ArgumentParser(description="client_b — B 线 agilex openpi 真机部署")
    p.add_argument("--host", default=HOST)
    p.add_argument("--port", type=int, default=9096)
    p.add_argument("--prompt", default=PROMPT_DEFAULT)
    p.add_argument("--action-horizon", type=int, default=ACTION_HORIZON_B)
    p.add_argument("--control-hz", type=float, default=float(CONTROL_HZ))
    p.add_argument("--cam-wrist-idx", type=int, default=None)
    p.add_argument("--cam-high-idx", type=int, default=None)
    p.add_argument("--cam-mapping", default=None)
    p.add_argument("--can-channel", default="0")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--latch", action="store_true",
                   help="开夹爪 latch (默认关; B 首测裸模型看夹爪时序, 危险/抖再开兜底)")
    p.add_argument("--live-viz", action="store_true")
    p.add_argument("--log-trajectory", action="store_true")
    p.add_argument("--traj-tag", default="b1")
    p.add_argument("--intervention", action="store_true",
                   help="开实验用人工干预键 (需 live-viz 窗口聚焦): "
                        "c=强制闭爪0mm / o=强制张爪76mm / j,k=j7 mp5° / u,i=j4 mp5° / n,m=j2 mp5° / r=还原。"
                        "各轴 bias 走 ramp<=3°/帧 再过 safety; 默认关, 不影响正常 policy。多轴=对齐 Linux b2 多轴结论。")
    p.add_argument("--safe-home", default=None, help="8 维 SAFE_HOME 覆盖文件")
    p.add_argument("--prefetch", action="store_true",
                   help="用 AsyncPrefetchBroker 后台预取下一 chunk, 消除 chunk 边界推理 stall "
                        "(默认关=同步 ActionChunkBroker)。动作语义不变(整 chunk 硬切), 只是边界不顿。")
    p.add_argument("--prefetch-lead", type=int, default=6,
                   help="剩 N 帧时后台起下一发 infer (默认 6 = 200ms@30Hz, 藏住 infer p99~154ms)。需配 --prefetch")
    return p.parse_args()


def _resolve_cams(args):
    if args.cam_wrist_idx is not None and args.cam_high_idx is not None:
        return args.cam_wrist_idx, args.cam_high_idx
    import json, os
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
        raise SystemExit(f"未指定相机 index 且读不到 {mp}; 用 --cam-wrist-idx/--cam-high-idx")


def main():
    args = parse_args()
    if cv2 is None:
        raise SystemExit("[client_b] 需要 opencv-python")
    cam_wrist_idx, cam_high_idx = _resolve_cams(args)

    if args.safe_home:
        from vla import nero_env as _ne
        ov = [float(x) for x in Path(args.safe_home).read_text(encoding="utf-8").split()]
        assert len(ov) == 8, f"--safe-home 应 8 维, 收到 {len(ov)}"
        _ne.SAFE_HOME_POSE = ov
        print(f"[client_b] SAFE_HOME_POSE 覆盖: {ov}")

    print(f"[client_b] connecting ws://{args.host}:{args.port} (B / agilex openpi, 8维)")
    policy = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    try:
        print(f"[client_b] server metadata: {policy.get_server_metadata()}")
    except Exception as e:
        print(f"[client_b] WARN get_server_metadata: {e!r}")
    if args.prefetch:
        broker = AsyncPrefetchBroker(policy=policy, action_horizon=args.action_horizon,
                                     prefetch_lead=args.prefetch_lead)
        print(f"[client_b] chunk broker = AsyncPrefetchBroker (后台预取 lead={args.prefetch_lead}帧, "
              f"消除边界 stall, 动作语义不变)")
    else:
        broker = action_chunk_broker.ActionChunkBroker(policy=policy, action_horizon=args.action_horizon)
        print("[client_b] chunk broker = 同步 ActionChunkBroker (默认, 全消费 chunk 再 infer)")

    if args.intervention and not args.live_viz:
        print("[client_b] --intervention 需要 viz 窗口接收按键 → 自动开 --live-viz")
        args.live_viz = True

    safety = SafetyFilter(control_hz=args.control_hz, use_latch=args.latch)
    print(f"[client_b] SafetyFilter: delta-clip ON, EMA off, gripper latch {'ON' if args.latch else 'OFF (裸模型夹爪时序)'}")
    if args.intervention:
        print("[client_b] ★ INTERVENTION 开 (焦点在 viz 窗口): c=闭爪 o=张爪 | j/k=j7干5 u/i=j4干5 n/m=j2干5 | r=还原 (各轴 ramp<=3°/帧)")
    env = NeroEnvironment(
        prompt=args.prompt,
        cam_wrist_idx=cam_wrist_idx,
        cam_high_idx=cam_high_idx,
        can_channel=args.can_channel,
        safety_filter=safety,
        dry_run=args.dry_run,
        live_viz=args.live_viz,
        # A-path 的 log/dump 不开, B 自己记 (避免 get_observation/apply_action A 格式副作用)
    )

    # B 自己的 traj log (schema 同 A: t/state/raw/safe, 给 vla._analyze_smoke_traj 用)
    # intervention 开时多记 j7_bias / force_grip 两列 (raw=模型原始未叠 bias, safe=实际下发含干预)
    traj = ({"t": [], "state": [], "raw": [], "safe": [],
             "j2_bias": [], "j4_bias": [], "j7_bias": [], "force_grip": []}
            if args.log_trajectory else None)
    intervention_events = []   # 每次按键一条 (即使没开 log-trajectory 也存)

    # 一次性时间戳: mp4 / npz / intervention json 三个文件用同一个 stamp, 方便配对
    import datetime as _dt
    run_stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    _runs = Path(__file__).resolve().parent.parent.parent / "vla" / "runs"
    # 录像跟着 --log-trajectory 走, 不另加 flag (少一个"忘了带就静默丢失"的坑)
    rec = (_Mp4Recorder(_runs / "videos" / f"video_{run_stamp}_{args.traj_tag}.mp4", args.control_hz)
           if args.log_trajectory else None)

    dt = 1.0 / args.control_hz
    print(f"[client_b] ★ B 契约: 8维 follower state + 480x640 原图 + 平级键; "
          f"action 绝对直发; horizon={args.action_horizon}; {args.control_hz}Hz")
    print(f"[client_b] prompt = {args.prompt!r}")

    try:
        env.reset()
        step = 0
        # ── intervention 状态 (默认关) 多轴 bias: j2(reach深度)/j4(腕pitch)/j7(腕roll) ──
        AX = {"j2": 1, "j4": 3, "j7": 6}           # 名 -> 关节 index (1-indexed jN)
        bias_tgt = {k: 0.0 for k in AX}            # 按键改的目标 bias (deg)
        bias_app = {k: 0.0 for k in AX}            # 实际叠加 (每帧朝 tgt ramp<=3°/帧, czj 限速)
        force_grip = None                          # c=0.0(闭) / o=76.0(张) / r=None(还原)
        KEYMAP = {ord('j'): ("j7", -5.0), ord('k'): ("j7", +5.0),
                  ord('u'): ("j4", -5.0), ord('i'): ("j4", +5.0),
                  ord('n'): ("j2", -5.0), ord('m'): ("j2", +5.0)}
        next_tick = time.monotonic()
        while True:
            obs = build_b_obs(env, args.prompt)
            if rec is not None:
                rec.write(obs["observation/image"], obs["observation/wrist_image"])
            raw8 = np.asarray(broker.infer(obs)["actions"], dtype=np.float32)[:8]  # 模型原始绝对 8 维
            state_grip = float(env._last_state[7]) if env._last_state is not None else None

            # ── intervention: 多轴 bias (各轴 ramp<=3°/帧) 叠加到 raw 再过 safety; force_grip 覆盖夹爪 ──
            work = raw8.copy()
            if args.intervention:
                for _nm, _idx in AX.items():
                    _db = float(np.clip(bias_tgt[_nm] - bias_app[_nm], -3.0, 3.0))
                    bias_app[_nm] += _db
                    work[_idx] += bias_app[_nm]
            safe8 = safety.filter(work, state_gripper_mm=state_grip)
            if args.intervention and force_grip is not None:
                safe8[7] = float(force_grip)               # 夹爪覆盖 (force close/open)
            env._send_arm_action(safe8)   # 下发 (intervention 已含在 safe8)

            if traj is not None:
                traj["t"].append(time.time())
                traj["state"].append(env._last_state.copy())
                traj["raw"].append(raw8.copy())            # 模型原始 (未叠 bias)
                traj["safe"].append(safe8.copy())          # 实际下发 (含 intervention)
                traj["j2_bias"].append(bias_app["j2"])
                traj["j4_bias"].append(bias_app["j4"])
                traj["j7_bias"].append(bias_app["j7"])
                traj["force_grip"].append(np.nan if force_grip is None else float(force_grip))
            if env._viz is not None:
                try:
                    # viz 显示: 喂 224 缩略 (display only) + action
                    h = cv2.resize(obs["observation/image"], (224, 224))
                    w = cv2.resize(obs["observation/wrist_image"], (224, 224))
                    env._viz.feed_obs(w, h, env._last_state)
                    env._viz.feed_action(raw8, safe8, infer_ms=0.0)
                    ok = env._viz.render()
                    # ── 读 intervention 键 (render 内部已 waitKey, 结果存 last_key) ──
                    if args.intervention:
                        k = getattr(env._viz, "last_key", 255)
                        if k not in (255, -1, 0):
                            label = None
                            if k in KEYMAP:
                                _nm, _stp = KEYMAP[k]; bias_tgt[_nm] += _stp
                                label = f"{_nm}_bias {_stp:+.0f} (tgt {bias_tgt[_nm]:+.0f})"
                            elif k == ord('c'): force_grip = 0.0;  label = "FORCE CLOSE 0mm"
                            elif k == ord('o'): force_grip = 76.0; label = "FORCE OPEN 76mm"
                            elif k == ord('r'):
                                for _nm in bias_tgt: bias_tgt[_nm] = 0.0
                                force_grip = None; label = "RESET all intervention"
                            if label is not None:
                                _s = env._last_state if env._last_state is not None else np.full(8, np.nan, np.float32)
                                ev = {"t": time.time(), "step": step, "key": chr(k), "action": label,
                                      "state_j2": float(_s[1]), "state_j4": float(_s[3]), "state_j7": float(_s[6]),
                                      "bias_app": {n: bias_app[n] for n in AX},
                                      "raw_grip": float(raw8[7]), "grip_sent": float(safe8[7]),
                                      "force_grip": (None if force_grip is None else float(force_grip))}
                                intervention_events.append(ev)
                                print(f"[INTERVENTION] step{step} '{chr(k)}' {label} | "
                                      f"state j2={_s[1]:.0f} j4={_s[3]:.0f} j7={_s[6]:.0f} | "
                                      f"bias_app j2={bias_app['j2']:+.0f} j4={bias_app['j4']:+.0f} j7={bias_app['j7']:+.0f} | grip sent={safe8[7]:.0f}")
                    if not ok:
                        break
                except Exception as e:
                    print(f"[client_b] viz raised {e!r}")

            step += 1
            if args.max_steps and step >= args.max_steps:
                print(f"[client_b] reached max-steps {args.max_steps}")
                break
            next_tick += dt
            sl = next_tick - time.monotonic()
            if sl > 0:
                time.sleep(sl)
            else:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        print("\n[client_b] Ctrl+C")
    finally:
        # 先收录像 (放最前面: 后面任何一步抛异常都不该导致 mp4 没写完文件头而打不开)
        if rec is not None:
            rec.close()
        # 落 traj
        if traj is not None and traj["t"]:
            stamp = run_stamp          # 与 mp4 同名, 一眼配对
            out_dir = Path(__file__).resolve().parent.parent.parent / "vla" / "runs" / "traj"
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"traj_{stamp}_{args.traj_tag}.npz"
            np.savez(str(out), t=np.array(traj["t"]), state=np.stack(traj["state"]),
                     raw=np.stack(traj["raw"]), safe=np.stack(traj["safe"]),
                     j2_bias=np.array(traj["j2_bias"], dtype=np.float32),
                     j4_bias=np.array(traj["j4_bias"], dtype=np.float32),
                     j7_bias=np.array(traj["j7_bias"], dtype=np.float32),
                     force_grip=np.array(traj["force_grip"], dtype=np.float32))
            print(f"[client_b] trajectory -> {out} ({len(traj['t'])} frames)  "
                  f"分析: python -m vla._analyze_smoke_traj {out}")
        # intervention 事件单独落 json (即使没开 log-trajectory)
        if intervention_events:
            import json
            stamp = run_stamp
            out_dir = Path(__file__).resolve().parent.parent.parent / "vla" / "runs" / "traj"
            out_dir.mkdir(parents=True, exist_ok=True)
            ev_out = out_dir / f"intervention_{stamp}_{args.traj_tag}.json"
            ev_out.write_text(json.dumps(intervention_events, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[client_b] intervention events ({len(intervention_events)}) -> {ev_out}")
        if hasattr(broker, "shutdown"):   # AsyncPrefetchBroker 后台线程池
            try:
                broker.shutdown()
            except Exception as e:
                print(f"[client_b] broker.shutdown WARN {e!r}")
        try:
            env.close()
        except Exception as e:
            print(f"[client_b] env.close WARN {e!r}")
    print("[client_b] done")


if __name__ == "__main__":
    main()

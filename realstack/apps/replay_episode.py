"""真机回放一条采集 episode (B raw): 从臂实测轨迹当命令, 不经模型, 其余全走真实控制环 (安全链 / 运控后端 / 录像)。

2026-11-11 czj: 模型能抓不能抬, 先把"运控本身好不好"单独看清 —— 同一条轨迹分别用 movej / streaming_js 回放对比。
对标: LeRobot `replay` (录制动作直接驱动 Robot) / ros2 bag play; 复用 scripted_motion 的做法 (run.main + Factories 注入
      FakePolicyClient, 按请求 tick 切片), 不新增控制循环代码。
差异: 命令 = puppet (从臂) 实测 [t+1] = ref 训练约定的 action (next_qpos), 不是主臂指令; raw 时间戳非严格 30 Hz,
      先按时间线性插值到策略步率 (夹爪同样插值); 假客户端瞬时返回, sync 执行器不会因推理停顿 -> 纯看运控。
      起点 = run 的启动回 home (safe_home_file), 轨迹第 0 帧离 home 较远时由安全链 RateLimit 逐拍限幅接过去。
用法: python -m realstack.apps.replay_episode --episode 10 [--raw nero_data/raw/blue_block/base] [--speed 1.0]
      python -m realstack.apps.replay_episode --from-run runs/<推理 run>   (重放那次推理实际下发的命令, 11-11 加)
      [--tag xxx] [--set control.backend=streaming_js control.streaming.rate_hz=200] [--live-viz]
      方块要摆在该 episode 录制时的位置 (工具会把第 0 帧高位相机图存到 runs/_replay_ref/ 供对位)。
停止: 终端 Ctrl+C (或物理急停)。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _stamp(p: Path) -> float:
    h, rest = p.stem.split(".", 1) if "." in p.stem else (p.stem, "0")
    h = h.zfill(6)
    return int(h[:2]) * 3600 + int(h[2:4]) * 60 + int(h[4:6]) + float("0." + rest)



def pingpong(i: int, n: int) -> int:
    """0,1,..,n-1,n-2,..,1,0,1,.. (来回, 相邻索引差 <= 1, 衔接处不跳)。"""
    if n <= 1:
        return 0
    p = 2 * (n - 1)
    k = i % p
    return k if k < n else p - k

def load_puppet(ep_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """-> (t 秒 (N,), q (N, 8) deg + 夹爪 mm), 按文件名时间戳排序。"""
    files = sorted((ep_dir / "arm" / "jointState" / "puppet").glob("*.json"), key=_stamp)
    if len(files) < 10:
        raise SystemExit(f"{ep_dir}: puppet 帧太少 ({len(files)})")
    t = np.array([_stamp(f) for f in files])
    q = np.array([json.loads(f.read_text(encoding="utf-8"))["position"][:8] for f in files], np.float64)
    return t - t[0], q


def resample(t: np.ndarray, q: np.ndarray, hz: float, speed: float = 1.0) -> np.ndarray:
    """按时间线性插值到 hz (speed<1 = 放慢)。"""
    n = int(np.floor(t[-1] / speed * hz)) + 1
    tt = np.arange(n) / hz * speed
    return np.stack([np.interp(tt, t, q[:, j]) for j in range(q.shape[1])], 1)


def load_run_commands(run_dir: Path, speed: float = 1.0, hz: float = 30.0) -> np.ndarray:
    """推理 run 的 telemetry -> (N, 8) deg + 夹爪 mm (safe_q / safe_grip = 安全链之后实际下发的命令)。
    speed < 1: 按拍号线性插值放慢。"""
    z = np.load(run_dir / "telemetry.npz", allow_pickle=True)
    q = np.degrees(np.asarray(z["safe_q"], np.float64))
    g = np.asarray(z["safe_grip"], np.float64) * 1000.0
    traj = np.concatenate([q, g[:, None]], 1)
    if not np.isfinite(traj).all():
        raise SystemExit(f"{run_dir}: telemetry 里有非有限的命令, 不回放")
    if speed != 1.0:
        traj = resample(np.arange(len(traj)) / hz, traj, hz, speed)
    return traj.astype(np.float32)


def main(argv: list[str] | None = None) -> str:
    from realstack.apps.run import Factories, main as run_main
    from realstack.config.loader import load_profile
    from realstack.core.clock import MonotonicClock
    from realstack.hw.session import HardwareSession
    from realstack.policy.fake_client import FakePolicyClient

    ap = argparse.ArgumentParser(prog="replay_episode", description="真机回放一条采集 episode (不经模型)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--episode", type=int, help="回放采集 episode (B raw 从臂轨迹)")
    src.add_argument("--from-run", help="回放一次推理 run 实际下发的命令 (telemetry safe_q/safe_grip, 已过安全链)")
    ap.add_argument("--raw", default=str(REPO / "nero_data" / "raw" / "blue_block" / "base"))
    ap.add_argument("--profile", default="b3_sync")
    ap.add_argument("--speed", type=float, default=1.0, help="回放速度倍数 (<=1; 0.5 = 慢一半)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--loop", action="store_true",
                    help="来回循环回放 (正放 -> 倒放 -> ..., 衔接处连续不跳), 不按时长结束, Ctrl+C 停。DAgger 接管冒烟用: "
                         "按拍取轨迹点, 接管期间拍数照走, 不循环的话交还时常已播到末尾 (11-19)")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V")
    a, rest = ap.parse_known_args(argv)
    if not 0.1 <= a.speed <= 1.0:
        raise SystemExit("--speed 只允许 0.1-1.0 (不加速回放)")
    overrides = [kv for grp in a.overrides for kv in grp]
    prof = load_profile(a.profile, overrides)
    step_hz = float(prof.policy.action_hz or prof.control.hz)
    H = prof.control.horizon
    if a.from_run:
        # 推理 run 的实际下发命令 (已过安全链): 每拍一个, 按拍号原样放 (原 run 的推理停顿不复现 -> 匀速 30 Hz)
        traj, shift, label = load_run_commands(Path(a.from_run), a.speed, step_hz), 0, f"run {Path(a.from_run).name}"
    else:
        ep = Path(a.raw) / f"episode_{a.episode}"
        t, q = load_puppet(ep)
        traj, shift, label = resample(t, q, step_hz, a.speed).astype(np.float32), 1, f"episode_{a.episode}"
        cams = sorted((ep / "camera" / "color" / "cam_high").glob("*.jpg"), key=_stamp)  # 对位参考图: 第 0 帧高位相机
        ref_dir = REPO / "runs" / "_replay_ref"
        if cams:
            ref_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(cams[0], ref_dir / f"episode_{a.episode}_start_high.jpg")
            print(f"[replay] 方块摆放对照图: {ref_dir / f'episode_{a.episode}_start_high.jpg'}")
    pad = np.vstack([traj, np.repeat(traj[-1:], H + 1, 0)])
    peak = np.max(np.abs(np.diff(traj[:, :7], axis=0))) * step_hz
    print(f"[replay] {label}: {len(traj)} 步 @ {step_hz:g} Hz (speed {a.speed}); "
          f"峰值关节速度 {peak:.0f} deg/s; backend={prof.control.backend}")

    def chunk(req):
        if a.loop:
            return traj[[pingpong(int(req.tick) + shift + j, len(traj)) for j in range(H)]]
        i = min(int(req.tick), len(traj) - 1)
        return pad[i + shift:i + shift + H]  # episode: ref 约定 tick i 的动作 = 从臂第 i+1 帧; run: 第 i 拍的命令

    fac = Factories(session=lambda p, dry: HardwareSession.from_profile(p, dry, MonotonicClock()),
                    client=lambda p: FakePolicyClient(chunk, wire_units="deg_mm"))
    max_steps = int(round(len(traj) * prof.control.hz / step_hz)) + int(prof.control.hz)
    if a.loop:
        max_steps = 0   # run: 0 = 不限拍数 (Ctrl+C 停)
        print("[replay] --loop: 来回循环回放, Ctrl+C 停")
    tag = a.tag or (f"replay_run_{prof.control.backend}" if a.from_run else f"replay_ep{a.episode}_{prof.control.backend}")
    run_argv = ["--profile", a.profile, "--tag", tag, "--max-steps", str(max_steps)]
    for kv in overrides:
        run_argv += ["--set", kv]
    return run_main(run_argv + rest, factories=fac)


if __name__ == "__main__":
    status = main()
    sys.exit(0 if status == "ok" else 1)

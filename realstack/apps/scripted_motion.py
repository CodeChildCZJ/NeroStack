"""无 server 底层验证: 用脚本轨迹代替策略, 其余全走真实控制环 (真臂/真相机/安全链/运控后端/RunRecord)。

对标: ros2_control 的 joint_trajectory_controller 自检 (给一条已知小幅轨迹看跟踪) / LeRobot replay (不经模型直接回放动作)。
差异: 不新增循环代码 —— 复用 run.main, 只通过 Factories 注入 FakePolicyClient (按请求 tick 切片一条预算好的轨迹);
      轨迹 = SAFE_HOME + 各关节小幅正弦 (起止用 (1-cos)/2 包络, 速度从 0 起、回 0 停), 夹爪慢开慢合; 之后保持 home。
用法: python -m realstack.apps.scripted_motion --profile bench_ref --seconds 20 [--amp-deg 8] [--period-s 6]
      [--grip-mm 30] [--tag xxx] [--set K=V ...]   (其余参数透传给 run, 如 --max-steps / --live-viz)
停止: 终端 Ctrl+C (或物理急停)。
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

# 关节相对 home 的方向/幅度系数 (乘 amp_deg); j2/j3 (大臂) 只给小幅, 避免靠近桌面
JOINT_GAIN = np.array([1.0, 0.4, 0.4, -1.0, 0.6, 0.8, -0.8])


def build_trajectory(home_deg_mm: np.ndarray, hz: float, seconds: float, amp_deg: float, period_s: float,
                     grip_mm: float, tail_s: float = 30.0) -> np.ndarray:
    """(N, 8) deg/mm; 前 seconds 秒运动, 之后 tail_s 秒保持 home (足够覆盖 max_steps 余量)。"""
    n_move = int(round(seconds * hz))
    n = n_move + int(round(tail_s * hz))
    t = np.arange(n) / hz
    env = np.where(t < seconds, 0.5 * (1 - np.cos(2 * np.pi * np.clip(t, 0, seconds) / seconds)), 0.0)
    phase = np.sin(2 * np.pi * t / period_s)
    traj = np.repeat(home_deg_mm[None, :].astype(np.float64), n, axis=0)
    traj[:, :7] += (env * phase)[:, None] * amp_deg * JOINT_GAIN[None, :]
    g_wave = 0.5 * (1 - np.cos(2 * np.pi * t / period_s))  # 0 -> 1 -> 0
    traj[:, 7] = home_deg_mm[7] + env * g_wave * grip_mm
    return traj.astype(np.float32)


def main(argv: list[str] | None = None) -> str:
    from realstack.apps.run import Factories, main as run_main
    from realstack.config.loader import load_profile
    from realstack.core.clock import MonotonicClock
    from realstack.hw.session import HardwareSession
    from realstack.policy.fake_client import FakePolicyClient

    ap = argparse.ArgumentParser(prog="scripted_motion", description="无 server 底层验证 (脚本轨迹代替策略)")
    ap.add_argument("--profile", default="bench_ref")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--amp-deg", type=float, default=8.0)
    ap.add_argument("--period-s", type=float, default=6.0)
    ap.add_argument("--grip-mm", type=float, default=30.0)
    ap.add_argument("--tag", default="scripted")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V")
    a, rest = ap.parse_known_args(argv)
    if a.amp_deg > 15 or a.grip_mm > 70:
        raise SystemExit("幅度过大 (amp-deg<=15, grip-mm<=70); 这是底层验证工具, 不是运动规划")
    overrides = [kv for grp in a.overrides for kv in grp]
    prof = load_profile(a.profile, overrides)
    import yaml
    from pathlib import Path
    home_file = Path(prof.safe_home_file)
    if not home_file.is_absolute():
        home_file = (Path(__file__).resolve().parents[1] / "profiles" / home_file).resolve()
    home = np.asarray(yaml.safe_load(home_file.read_text(encoding="utf-8"))["pose"], np.float64)
    H = prof.control.horizon
    step_hz = float(prof.policy.action_hz or prof.control.hz)  # 轨迹按策略步采样 (action_hz 解耦时 != control.hz)
    traj = build_trajectory(home, step_hz, a.seconds, a.amp_deg, a.period_s, a.grip_mm)
    pad = np.vstack([traj, np.repeat(traj[-1:], H, 0)])
    peak = np.max(np.abs(np.diff(traj[:, :7], axis=0))) * step_hz
    print(f"[scripted] home={np.round(home, 2).tolist()} amp={a.amp_deg}deg period={a.period_s}s "
          f"grip+{a.grip_mm}mm seconds={a.seconds} 峰值关节速度={peak:.1f} deg/s")

    def chunk(req):
        i = min(int(req.tick), len(traj) - 1)
        return pad[i:i + H]

    fac = Factories(session=lambda p, dry: HardwareSession.from_profile(p, dry, MonotonicClock()),
                    client=lambda p: FakePolicyClient(chunk, wire_units="deg_mm"))
    max_steps = int(round(a.seconds * prof.control.hz)) + int(prof.control.hz)  # 运动 + 1 s 静止
    run_argv = ["--profile", a.profile, "--tag", a.tag, "--max-steps", str(max_steps)]
    for kv in overrides:
        run_argv += ["--set", kv]
    return run_main(run_argv + rest, factories=fac)


if __name__ == "__main__":
    status = main()
    sys.exit(0 if status == "ok" else 1)

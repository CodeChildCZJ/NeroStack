"""回放装配: 用旧 traj npz (+ 可选 mp4) 冒充臂/夹爪/相机, 组装与真机同一条 ControlLoop。

对标: LeRobot `replay` 脚本 (录制数据驱动同一 Robot 接口) / ros2 bag play。
差异: 回放的是状态 (state_deg_mm), 臂帧号由 move_j 推进 (一拍一帧), 时钟用 FakeClock 不看墙钟;
      无 mp4 时相机用 FakeCamera 黑帧 (策略也是假的, 图像不影响下发); 不跑 server 探针 (假客户端按请求序号出块,
      探针会吃掉第 0 块); 启动序列同真机 (move_cpv 回 home 不推进帧 -> 读第 0 帧当安全基线)。CLI = replay_main (python -m realstack replay)。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from realstack.apps.run import assemble_loop
from realstack.config.loader import profile_snapshot
from realstack.core.clock import FakeClock
from realstack.eval.record import RunRecord
from realstack.hw.fake.camera import FakeCamera
from realstack.hw.replay.legacy_npz import LegacyTraj, ReplayArm, ReplayGripper
from realstack.hw.replay.video import ReplayCamera
from realstack.policy.loop import ControlLoop


def build_replay_loop(tr: LegacyTraj, client, profile, root, video: Path | None = None,
                      clock=None, record: bool = True, intervention=None) -> ControlLoop:
    clock = clock or FakeClock()
    arm = ReplayArm(tr)
    gripper = ReplayGripper(arm)
    arm.connect()
    names = [c.name for c in profile.hardware.cameras]
    if video is not None:
        sides = {"high": "left", "wrist": "right"}
        cams = {n: ReplayCamera(n, video, sides[n]) for n in names}
    else:
        blank = np.zeros((480, 640, 3), np.uint8)
        cams = {n: FakeCamera(name=n, frames=[blank], clock=clock) for n in names}
    for c in cams.values():
        c.open()
    rec = (RunRecord(Path(root), f"replay_{tr.tag or 'traj'}", profile_snapshot(profile), video=False,
                     fps=profile.control.hz, clock=clock) if record else None)
    return assemble_loop(profile, arm=arm, gripper=gripper, cameras=cams, client=client, clock=clock,
                         record=rec, intervention=intervention, stale_after_s=float("inf"), probe=False)


LEGACY_LIMITS = Path(__file__).resolve().parents[1] / "calib" / "joint_limits.yaml"


def legacy_parity_overrides() -> list[str]:
    """与旧版逐帧对齐时用旧 SafetyFilter 的限位表 (= SDK 出厂预设 joint_limits.yaml); 生产 profile 自 2026-11-10 起用
    厂家规格 joint_limits_spec.yaml, 两张表不同, 不覆盖则回放 parity 必然不等。"""
    return [f"safety.joint_limits_file={LEGACY_LIMITS.as_posix()}"]


def replay_main(argv: list[str]) -> int:
    """离线回放 --traj, 打印下发命令与冻结旧 SafetyFilter 期望的最大偏差 (deg/mm); < 1e-3 则退出码 0。"""
    import argparse
    import importlib
    import tempfile

    from realstack.config.loader import load_profile
    from realstack.hw.replay.legacy_npz import load_legacy_traj
    from realstack.policy.fake_client import FakePolicyClient

    ap = argparse.ArgumentParser(prog="realstack replay", description="离线回放旧 traj npz, 校验与旧版逐帧一致")
    ap.add_argument("--traj", required=True, help="旧 traj npz 路径")
    ap.add_argument("--profile", default="bench_ref", help="profile 名 (默认 bench_ref, horizon 8)")
    a = ap.parse_args(argv)
    profile = load_profile(a.profile, legacy_parity_overrides())  # 对齐旧版: 旧限位表
    tr = load_legacy_traj(a.traj)
    H = profile.control.horizon
    chunks = [tr.raw_deg_mm[i:i + H] for i in range(0, len(tr.t), H)]
    chunks = [np.vstack([c, np.repeat(c[-1:], H - len(c), 0)]) for c in chunks]
    # 冻结的旧 SafetyFilter 只在 tests/legacy_ref (不能静态 import, 产品代码不依赖旧代码)
    try:
        legacy = importlib.import_module("realstack.tests.legacy_ref.safety")
    except ImportError:
        print("replay 需要源码 checkout (含 realstack/tests/legacy_ref)")
        return 2
    state = tr.state_deg_mm.astype(np.float64)
    lf = legacy.SafetyFilter(control_hz=30.0, use_latch=False)
    lf.reset_baseline(state[0])
    want = np.stack([lf.filter(tr.raw_deg_mm[k].astype(np.float64), state_gripper_mm=state[k, 7])
                     for k in range(len(tr))])
    with tempfile.TemporaryDirectory() as root:
        loop = build_replay_loop(tr, FakePolicyClient(chunks, wire_units="deg_mm"), profile, root)
        status = loop.run(max_steps=len(tr.t) - 1)
        arm, grip = loop.parts.hub.arm, loop.parts.hub.gripper
        sent = np.array([c[1] for c in arm.commands if c[0] == "move_j"])
        writes = np.array([c[1] for c in grip.commands if c[0] == "write"][1:])  # [0] = 启动回 home 的夹爪写
    n = len(sent)
    err_q = float(np.abs(np.rad2deg(sent) - want[:n, :7]).max())
    err_g = float(np.abs(writes[:n] * 1000.0 - want[:n, 7]).max()) if len(writes) >= n else float("inf")
    err = max(err_q, err_g)
    print(f"[replay] {Path(a.traj).name} status={status} 下发 {n} 拍")
    print(f"max_abs_err_deg={err:.6f} (关节 {err_q:.6f} deg, 夹爪 {err_g:.6f} mm)")
    ok = status == "ok" and n == len(tr.t) - 1 and err < 1e-3
    print("通过" if ok else "失败")
    return 0 if ok else 1

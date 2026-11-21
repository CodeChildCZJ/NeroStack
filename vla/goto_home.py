"""读当前 NERO follower 状态 + 一键回 home.

两个模式:
  python -m vla.goto_home --read       # 只读 8 维 state,打印,不动机械臂
  python -m vla.goto_home --goto FILE   # 从 file 读 8 维,调 set_joint_pos 回到该 pose

典型流程 (首次设 safe home):
  1) 物理拖动 NERO 到一个安全位置 (远离桌面物体, 桌面物品全部在臂外)
  2) python -m vla.goto_home --read --save home.txt
     → 屏幕打印当前 8 维 + 保存到 home.txt + 自动写进 vla/nero_env.py 的 SAFE_HOME_POSE
  3) 以后想 goto: python -m vla.goto_home --goto home.txt
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path

# 独立常量, 不 import nero_env (避免触发 openpi_client 依赖, 让本脚本最小化)
import math
_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0

try:
    from pyAgxArm import (
        AgxArmFactory,
        ArmModel,
        NeroFW,
        create_agx_arm_config,
    )
except ImportError as e:
    print(f"[goto_home] 缺 pyAgxArm SDK: {e!r}", file=sys.stderr)
    sys.exit(1)


def _connect(channel: str = "0"):
    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.V112,
        interface="agx_cando",
        channel=channel,
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    # **不 enable**,read state 不需要扭矩;goto 才需要 (在 goto 分支里 enable)
    return robot


def read_state(robot) -> list[float]:
    """读 7 joint deg + gripper mm, 共 8 维 list[float]."""
    # 多次重试 — CAN reader 启后第一次 get 可能 None, 等 SDK 收齐 CAN 帧
    ja = None
    last_err = None
    for _ in range(50):  # 50 * 0.1s = 5s
        try:
            ja = robot.get_joint_angles()
            if ja is not None and ja.msg is not None:
                break
        except Exception as e:
            last_err = e
        time.sleep(0.1)
    if ja is None or ja.msg is None:
        raise RuntimeError(
            f"get_joint_angles 返回空 5s, 检查 CAN 连接 (last_err={last_err!r})"
        )
    joints_rad = list(ja.msg)
    joints_deg = [r * _RAD2DEG for r in joints_rad[:7]]

    grip_mm = 40.0  # 兜底
    try:
        effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        # 同样给夹爪几次重试
        for _ in range(20):  # 2s
            gs = effector.get_gripper_status()
            if gs is not None and gs.msg is not None:
                grip_mm = float(gs.msg.value) * 1000.0
                break
            time.sleep(0.1)
        else:
            print("[goto_home] WARN: 夹爪 2s 读不到, 用默认 40mm", file=sys.stderr)
    except Exception as e:
        print(f"[goto_home] WARN: 读夹爪失败 {e!r}, 用默认 40mm", file=sys.stderr)

    return joints_deg + [grip_mm]

    return joints_deg + [grip_mm]


def write_safe_home_to_env(state: list[float]):
    """直接改 vla/nero_env.py 的 SAFE_HOME_POSE 常量."""
    env_path = Path(__file__).parent / "nero_env.py"
    text = env_path.read_text(encoding="utf-8")
    new_value = (
        "SAFE_HOME_POSE = ["
        + ", ".join(f"{v:.4f}" for v in state)
        + "]"
    )
    # 匹配 SAFE_HOME_POSE = [...]
    new_text, n = re.subn(
        r"SAFE_HOME_POSE\s*=\s*\[[^\]]*\]",
        new_value,
        text,
        count=1,
    )
    if n == 0:
        print(
            f"[goto_home] WARN: nero_env.py 没找到 SAFE_HOME_POSE 常量, "
            "请手动改: " + new_value,
            file=sys.stderr,
        )
        return False
    env_path.write_text(new_text, encoding="utf-8")
    print(f"[goto_home] 已写入 vla/nero_env.py: {new_value}")
    return True


def _wait_motion_done(robot, timeout=8.0, poll=0.1):
    """轮询 arm_status.motion_status==0 (Reached) — opus agent 报告:
    move_j / move_cpv_pos 都是 fire-and-forget 异步, 固定 sleep 会概率失败."""
    time.sleep(0.3)  # 让固件先 latch 'moving' (=1)
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            st = robot.get_arm_status()
            if st is not None and getattr(st.msg, "motion_status", None) == 0:
                return True
        except Exception:
            pass
        time.sleep(poll)
    return False


def goto(robot, target: list[float], speed_percent: int = 20):
    """缓速回到 target pose. 用 move_cpv_pos 单关节按顺序 (绕过 move_j 规划器,
    memory: nero_move_cpv_vs_move_j.md — move_j 偶发拒, cpv_pos 更稳)."""
    if len(target) != 8:
        raise ValueError(f"target 必须 8 维, 收到 {len(target)}")

    # 软清红灯 + 启 enable (跟 vla/clear_alarm.py 同流程)
    try:
        robot.clear_joint_error(255)
        time.sleep(0.1)
        robot.reset()
        time.sleep(0.1)
    except Exception as e:
        print(f"[goto_home] WARN: clear_alarm {e!r}", file=sys.stderr)

    robot.set_speed_percent(speed_percent)
    robot.set_motion_mode("j")
    t0 = time.monotonic()
    while not robot.enable():
        if time.monotonic() - t0 > 5.0:
            raise TimeoutError("enable 5s 超时, 看 arm_status 错误码")
        time.sleep(0.05)
    print("[goto_home] enabled OK")
    # 显式禁用 0x470 主从 linkage —
    # !!! v112 firmware 的 set_normal_mode() 是 NO-OP !!!
    # 必须直接调 _set_leader_follower_config 才真发 0x470 (源: nero/v112/driver.py:101)
    try:
        robot.set_normal_mode()  # v112 = no-op, 兼容性
        robot._set_leader_follower_config(linkage_config=0x00)
        time.sleep(0.05)
        print("[goto_home] 0x470 linkage_config=0x00 via _set_leader_follower_config")
    except Exception as e:
        print(f"[goto_home] WARN: _set_leader_follower_config {e!r}", file=sys.stderr)

    joints_deg = target[:7]
    grip_mm = target[7]
    joints_rad = [d * _DEG2RAD for d in joints_deg]

    # 单关节 move_cpv_pos (1-indexed, Literal[1..7]), 每个等到位 (wait_motion_done)
    print(f"[goto_home] move_cpv_pos 单关节回 home {joints_deg} (speed {speed_percent}%)")
    for jid in range(1, 8):
        target_rad = joints_rad[jid - 1]
        try:
            robot.move_cpv_pos(jid, target_rad)
            ok = _wait_motion_done(robot, timeout=5.0)
            print(f"  j{jid} → {joints_deg[jid-1]:+.2f}°  {'OK' if ok else 'TIMEOUT'}")
        except Exception as e:
            print(f"  j{jid} → FAILED {e!r}", file=sys.stderr)

    # 夹爪 - 异步, 多 sleep
    try:
        effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        effector.move_gripper_m(grip_mm / 1000.0, force=5.0)
        time.sleep(1.5)
        print(f"[goto_home] gripper -> {grip_mm:.1f}mm (force=5N)")
    except Exception as e:
        print(f"[goto_home] WARN: 夹爪失败 {e!r}", file=sys.stderr)

    print("[goto_home] DONE (arm at home, enable held)")


def main():
    p = argparse.ArgumentParser(description="NERO safe home read/goto helper")
    p.add_argument("--read", action="store_true", help="读当前 state, 不动机械臂")
    p.add_argument("--save", type=str, default=None, help="读完写入 txt 文件 (单行空格分隔)")
    p.add_argument(
        "--write-env",
        action="store_true",
        help="读完直接改 vla/nero_env.py 的 SAFE_HOME_POSE",
    )
    p.add_argument("--goto", type=str, default=None, help="从 txt 文件读 8 维 → goto")
    p.add_argument("--channel", default="0", help="USB-CAN channel (default 0)")
    p.add_argument("--speed", type=int, default=20, help="goto 速度 % (default 20, 慢)")
    p.add_argument(
        "--no-disable",
        action="store_true",
        help="goto 完不 disable, 留 enable + 灯绿 (防 disable 触发红灯报警)",
    )
    args = p.parse_args()

    if not (args.read or args.goto):
        p.error("请指定 --read 或 --goto FILE")

    robot = _connect(args.channel)
    try:
        if args.read:
            state = read_state(robot)
            print("[goto_home] current state (8 dim, deg + mm):")
            print("  " + "  ".join(f"{v:+7.2f}" for v in state))
            if args.save:
                Path(args.save).write_text(
                    " ".join(f"{v:.6f}" for v in state) + "\n",
                    encoding="utf-8",
                )
                print(f"[goto_home] saved -> {args.save}")
            if args.write_env:
                write_safe_home_to_env(state)
        elif args.goto:
            text = Path(args.goto).read_text(encoding="utf-8").strip().split()
            target = [float(x) for x in text]
            goto(robot, target, speed_percent=args.speed)
    finally:
        # **绝不 disconnect** — NERO disconnect 总会触发红灯报警, 需要硬重启.
        # 让进程退出, OS 释放 CAN 句柄即可 (跟 nero_data_ui 一致, 它也不主动 disconnect).
        pass


if __name__ == "__main__":
    main()

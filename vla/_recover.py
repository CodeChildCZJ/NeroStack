"""一键恢复 — 撞桌/急停/红灯后跑这个就能回 SAFE_HOME.

流程: connect → clear_joint_error → reset → disable+enable (解抱闸) →
      真禁 linkage (_set_leader_follower_config 0x00) → enable → goto SAFE_HOME.

跟 clear_alarm.py 区别: 多了 disable+enable 解抱闸 + 自动 goto, 一条命令完事.
用法:
  python -m vla._recover                # 默认 goto safe_home.txt
  python -m vla._recover --no-goto      # 只清错不动
  python -m vla._recover --home FILE    # 指定 home 文件
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

try:
    from pyAgxArm import (
        AgxArmFactory,
        ArmModel,
        NeroFW,
        create_agx_arm_config,
    )
except ImportError as e:
    print(f"[recover] 缺 pyAgxArm SDK: {e!r}", file=sys.stderr)
    sys.exit(1)

_DEG2RAD = math.pi / 180.0
HERE = Path(__file__).parent
DEFAULT_HOME = HERE / "safe_home.txt"


def _print_status(robot, tag: str):
    try:
        s = robot.get_arm_status()
        if s and s.msg:
            print(f"[recover] {tag}: arm_status={s.msg.arm_status} err_status={s.msg.err_status}")
        else:
            print(f"[recover] {tag}: arm_status read None")
    except Exception as e:
        print(f"[recover] {tag}: get_arm_status err {e!r}")


def _clear_and_enable(robot, *, release_brake: bool = True) -> bool:
    """软清 + 解抱闸 + enable + 真禁 linkage. 返回 enable 是否成功."""
    # clear + reset
    try:
        robot.clear_joint_error(255)
        time.sleep(0.1)
        robot.reset()
        time.sleep(0.1)
        print("[recover] clear_joint_error(255) + reset() OK")
    except Exception as e:
        print(f"[recover] clear/reset err {e!r}", file=sys.stderr)

    # 解抱闸 — clear_alarm 不解, 需要 disable→enable 一轮
    if release_brake:
        try:
            robot.disable()
            time.sleep(0.5)
            print("[recover] disable() (release brake) OK")
        except Exception as e:
            print(f"[recover] disable err {e!r}", file=sys.stderr)

    # 真禁 linkage (v112 set_normal_mode = NO-OP)
    try:
        robot.set_normal_mode()
        robot._set_leader_follower_config(linkage_config=0x00)
        time.sleep(0.05)
        print("[recover] _set_leader_follower_config(0x00) (real 0x470 linkage off)")
    except Exception as e:
        print(f"[recover] linkage off err {e!r}", file=sys.stderr)

    # enable
    t0 = time.monotonic()
    ok = False
    while time.monotonic() - t0 < 5.0:
        try:
            if robot.enable():
                ok = True
                break
        except Exception as e:
            print(f"[recover] enable exception {e!r}", file=sys.stderr)
        time.sleep(0.05)
    print(f"[recover] enable {'OK' if ok else 'FAILED'}")
    return ok


def _wait_motion_done(robot, timeout=5.0, poll=0.1) -> bool:
    time.sleep(0.3)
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


def _goto_home(robot, target: list[float], speed_percent: int = 20):
    """复制 goto_home.goto 但跳过 clear/enable (上面已做)."""
    robot.set_speed_percent(speed_percent)
    robot.set_motion_mode("j")
    joints_deg = target[:7]
    grip_mm = target[7]
    joints_rad = [d * _DEG2RAD for d in joints_deg]

    print(f"[recover] move_cpv_pos 单关节回 home {joints_deg} (speed {speed_percent}%)")
    for jid in range(1, 8):
        target_rad = joints_rad[jid - 1]
        try:
            robot.move_cpv_pos(jid, target_rad)
            ok = _wait_motion_done(robot, timeout=5.0)
            print(f"  j{jid} -> {joints_deg[jid-1]:+.2f} deg  {'OK' if ok else 'TIMEOUT'}")
        except Exception as e:
            print(f"  j{jid} -> FAILED {e!r}", file=sys.stderr)

    try:
        effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        effector.move_gripper_m(grip_mm / 1000.0, force=5.0)
        time.sleep(1.5)
        print(f"[recover] gripper -> {grip_mm:.1f}mm (force=5N)")
    except Exception as e:
        print(f"[recover] gripper err {e!r}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description="NERO 一键恢复 (clear + brake release + goto SAFE_HOME)")
    p.add_argument("--no-goto", action="store_true", help="只清错+enable, 不动机械臂")
    p.add_argument(
        "--no-brake-release",
        action="store_true",
        help="跳过 disable+enable 解抱闸 (绿灯状态用)",
    )
    p.add_argument("--home", type=str, default=str(DEFAULT_HOME), help="SAFE_HOME 文件 (默认 vla/safe_home.txt)")
    p.add_argument("--channel", default="0", help="USB-CAN channel (default 0)")
    p.add_argument("--speed", type=int, default=20, help="goto 速度 % (default 20)")
    args = p.parse_args()

    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.V112,
        interface="agx_cando",
        channel=args.channel,
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    time.sleep(0.5)
    _print_status(robot, "before")

    enabled = _clear_and_enable(robot, release_brake=not args.no_brake_release)
    _print_status(robot, "after_enable")

    if not enabled:
        print("[recover] enable 失败, 不 goto. 检查 NERO 物理状态/急停按钮.", file=sys.stderr)
        sys.exit(2)

    if not args.no_goto:
        home_path = Path(args.home)
        if not home_path.exists():
            print(f"[recover] home 文件不存在: {home_path}", file=sys.stderr)
            sys.exit(3)
        target = [float(x) for x in home_path.read_text(encoding="utf-8").strip().split()]
        if len(target) != 8:
            print(f"[recover] home 文件应是 8 维, 收到 {len(target)}", file=sys.stderr)
            sys.exit(3)
        _goto_home(robot, target, speed_percent=args.speed)
        _print_status(robot, "after_goto")

    print("[recover] DONE (no disconnect, keep enable + green light)")


if __name__ == "__main__":
    main()

"""固件关节限位 读 / 写 (从臂)。

对标: AgileX 上位机 "关节限位设置" 页 (同一组固件参数, pyAgxArm get/set_joint_angle_vel_limits)。
差异: 命令行 + 写前自动备份 + 写后回读核对; 2026-11-11 用它把固件限位从出厂表改成 calib/joint_limits_spec.yaml。

  读 (只发查询帧, 不使能不动臂):  python -m realstack.apps.fw_limits read
  写 (先自动读+备份, 再写, 再回读核对): python -m realstack.apps.fw_limits write j2_min=-102.5 j4_max=126 j7_max=97
  恢复备份: python -m realstack.apps.fw_limits restore realstack/calib/fw_limits_factory_backup.json
单位: 命令行 deg; 固件 rad。不改的关节 / 方向原样写回读到的值。永不 disconnect (只 release)。
"""
import json
import math
import sys
import time
from pathlib import Path

import realstack.hw.nero  # noqa: F401
from realstack.config.loader import load_profile
from realstack.core.clock import MonotonicClock
from realstack.hw.base import arm_registry
from realstack.hw.session import arm_extra_kwargs

HERE = Path(__file__).resolve().parents[2] / "runs" / "_tools"  # 备份 / 读出 json 落在仓库 runs/_tools (草稿区)


def connect():
    p = load_profile("collect_software_fast")
    arm = arm_registry.create(p.hardware.arm, clock=MonotonicClock(), cfg=p.hardware, **arm_extra_kwargs(p))
    arm.connect_readonly()
    return arm


def read_all(robot):
    out = {}
    for j in range(1, 8):
        m = None
        for _ in range(3):
            m = robot.get_joint_angle_vel_limits(j, timeout=1.5, min_interval=0.0)
            if m is not None:
                break
        if m is None:
            raise RuntimeError(f"j{j} 限位读不到 (固件无应答)")
        out[f"j{j}"] = {"min_rad": float(m.msg.min_angle_limit), "max_rad": float(m.msg.max_angle_limit),
                        "max_spd": float(m.msg.max_joint_spd)}
    return out


def show(lim, title):
    print(title)
    for j, v in lim.items():
        print(f"  {j}: {math.degrees(v['min_rad']):8.2f} ~ {math.degrees(v['max_rad']):8.2f} deg   "
              f"max_spd {v['max_spd']:.2f} rad/s ({math.degrees(v['max_spd']):.0f} deg/s)")


def write(robot, lim):
    for j in range(1, 8):
        v = lim[f"j{j}"]
        ok = robot.set_joint_angle_vel_limits(joint_index=j, min_angle_limit=v["min_rad"],
                                              max_angle_limit=v["max_rad"], max_joint_spd=v["max_spd"], timeout=2.0)
        print(f"  写 j{j}: {'OK' if ok else '失败/未确认'}")
        time.sleep(0.2)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print("usage: python -m realstack fw-limits [read | write jN_min=DEG ... | restore <backup.json>]")
        print("只读查询 (默认 read) 或备份后修改/恢复从臂固件关节限位与速度表。")
        return 0
    cmd = args[0] if args else "read"
    arm = connect()
    robot = arm.robot
    try:
        HERE.mkdir(parents=True, exist_ok=True)
        cur = read_all(robot)
        show(cur, "[fw] 当前固件限位:")
        if cmd == "read":
            (HERE / "fw_limits_read.json").write_text(json.dumps(cur, indent=2), encoding="utf-8")
            return 0
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bak = HERE / f"fw_limits_backup_{stamp}.json"
        bak.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        print(f"[fw] 备份 -> {bak}")
        if cmd == "restore":
            new = json.loads(Path(args[1]).read_text(encoding="utf-8"))
        elif cmd == "write":
            new = json.loads(json.dumps(cur))
            for kv in args[1:]:
                k, val = kv.split("=")
                j, side = k.split("_")
                new[j][f"{side}_rad"] = math.radians(float(val))
        else:
            raise SystemExit(f"未知命令 {cmd}")
        show(new, "[fw] 将写入:")
        write(robot, new)
        time.sleep(0.5)
        show(read_all(robot), "[fw] 回读:")
        return 0
    finally:
        arm.release()


if __name__ == "__main__":
    main()

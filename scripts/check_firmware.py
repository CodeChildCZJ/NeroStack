#!/usr/bin/env python3
"""查 NERO 关节固件版本，决定升级与否、决定 NeroFW 常量选哪个。

usage:
    python3 scripts/check_firmware.py [can_port]
"""
import sys
import time

try:
    from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW
except ImportError:
    print("[!] pyAgxArm 没装。先跑：pip install -e refs/repos/pyAgxArm")
    sys.exit(1)


def main(channel: str = "can0"):
    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.DEFAULT,  # 探测阶段用最保守的
        interface="socketcan",
        channel=channel,
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()

    fw = robot.get_firmware()
    print(f"\n>>> get_firmware(): {fw}\n")

    # 决策树
    try:
        major, *_ = str(fw).split(".")
        version_str = str(fw)
    except Exception:
        version_str = ""

    if version_str.startswith("2.0.5") or version_str.startswith("2.0.6"):
        print("🔴 关节固件 = 2.0.5 / 2.0.6")
        print("   必须立即升级到 2.0.7，详见 docs/01_firmware_upgrade.md")
    elif version_str.startswith("2.0.7"):
        print("✅ 关节固件 = 2.0.7，无需升级")
    else:
        # 软件版本
        if version_str.startswith("1.12") or version_str.startswith("1.13"):
            print("→ 在代码里使用 NeroFW.V112")
        elif version_str.startswith("1.11"):
            print("→ 在代码里使用 NeroFW.V111")
        elif version_str.startswith("1.10") or version_str.startswith("1.0"):
            print("→ 在代码里使用 NeroFW.DEFAULT")
        else:
            print(f"⚠️ 未识别的版本号 {version_str}；")
            print("   对照 refs/repos/pyAgxArm/docs/nero/firmware_reference.md 自行判断")

    robot.disconnect()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "can0")

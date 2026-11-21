#!/usr/bin/env python3
"""最小验证：连接 NERO、读关节角 5 秒。

跑通这个 = CAN 通了 + 固件兼容 + SDK 装好了。

usage:
    python3 scripts/test_nero_minimal.py [can_port] [fw_constant]
    例：python3 scripts/test_nero_minimal.py can0 DEFAULT
"""
import sys
import time

from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

CHANNEL = sys.argv[1] if len(sys.argv) > 1 else "can0"
FW_NAME = sys.argv[2] if len(sys.argv) > 2 else "DEFAULT"
FW = {"DEFAULT": NeroFW.DEFAULT, "V111": NeroFW.V111, "V112": NeroFW.V112}[FW_NAME]


def main():
    print(f"channel={CHANNEL!r}, firmware={FW_NAME!r}")
    robot = AgxArmFactory.create_arm(
        create_agx_arm_config(
            robot=ArmModel.NERO,
            firmeware_version=FW,
            interface="socketcan",
            channel=CHANNEL,
        )
    )
    robot.connect()
    print("get_firmware():", robot.get_firmware())

    # 等使能
    print("使能中 ...")
    deadline = time.time() + 5
    while not robot.enable():
        if time.time() > deadline:
            print("[!] 5 秒还使不能上，检查机械臂是否绿灯、是否开了 CAN 推送")
            return
        time.sleep(0.01)
    print("✓ 已使能")

    # 读 5 秒
    print("\n关节角读数：")
    t0 = time.time()
    while time.time() - t0 < 5:
        ja = robot.get_joint_angles()
        if ja is not None:
            print(f"  [{ja.hz:5.1f} Hz @ {ja.timestamp:.3f}]  {ja.msg}")
        time.sleep(0.5)

    robot.disable()
    robot.disconnect()
    print("\n完成。")


if __name__ == "__main__":
    main()

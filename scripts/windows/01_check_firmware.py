"""通过 pyAgxArm 连 NERO，查看固件版本 + 决定 NeroFW 常量。

用法：
    python 01_check_firmware.py
依赖：
    需要先装 python-can-agx-cando 和 pyAgxArm（见 README）
"""
import time
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

cfg = create_agx_arm_config(
    robot=ArmModel.NERO,
    firmeware_version=NeroFW.DEFAULT,
    interface="agx_cando",
    channel="0",
)
robot = AgxArmFactory.create_arm(cfg)
robot.connect()

print("尝试使能 + 切 normal 模式...")
ok = False
for _ in range(500):  # 最多 5 秒
    if robot.enable():
        ok = True
        break
    robot.set_normal_mode()
    time.sleep(0.01)
print(f"  使能结果: {ok}")
time.sleep(0.5)

print("\n查固件:")
fw = robot.get_firmware()
print(f"  Firmware: {fw}")

if fw is not None and "software_version" in str(fw):
    v = fw.get("software_version", "?") if isinstance(fw, dict) else str(fw)
    print(f"\n  → 软件版本 {v}")
    if v.startswith("2.0.5") or v.startswith("2.0.6"):
        print("  → 🔴 必须升级到 2.0.7（docs/01_firmware_upgrade.md）")
    elif v.startswith("1.12") or v.startswith("1.13"):
        print("  → 代码里用 NeroFW.V112")
    elif v.startswith("1.11"):
        print("  → 代码里用 NeroFW.V111")
    elif v.startswith("1.10") or v.startswith("1.0"):
        print("  → 代码里用 NeroFW.DEFAULT")
    else:
        print(f"  → ⚠️ 未识别版本，对照 firmware_reference.md 判断")

robot.disable()
robot.disconnect()

"""快速诊断:sniff 3 秒,看 CAN 上有哪些 ID."""
import io, sys, time
from collections import Counter
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
    interface="agx_cando", channel="0")
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
time.sleep(0.3)
bus = robot._ctx.get_comm().recv_bus

print("sniff 3s ...")
c = Counter()
t0 = time.monotonic()
while time.monotonic() - t0 < 3.0:
    m = bus.recv(timeout=0.05)
    if m is None or m.is_error_frame: continue
    c[m.arbitration_id] += 1

print(f"\n共 {sum(c.values())} 帧 / 3s = {sum(c.values())/3:.0f} Hz\n")
print("ID frequency (Hz):")
for aid, n in sorted(c.items()):
    flag = ""
    if aid in (0x155, 0x156, 0x157, 0x170): flag = "  ★ LEADER joint"
    elif aid == 0x159: flag = "  ★ LEADER gripper"
    elif 0x251 <= aid <= 0x257: flag = "  ★ FOLLOWER joint"
    elif 0x2A1 <= aid <= 0x2A9: flag = "  driver state"
    print(f"  0x{aid:03X}  n={n:4d}  {n/3:6.1f} Hz{flag}")

robot.disconnect()

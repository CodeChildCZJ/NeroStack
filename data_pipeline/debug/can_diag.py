"""排查:CAN 0 帧但物理 OK,看看是不是 bus 对象状态异常."""
import io, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
    interface="agx_cando", channel="0")
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
time.sleep(0.5)

bus = robot._ctx.get_comm().recv_bus
print(f"bus type: {type(bus).__name__}")
print(f"bus: {bus}")
print(f"bus.state: {bus.state if hasattr(bus, 'state') else 'n/a'}")

# 试直接读 5 秒,看 recv 返回啥
print("\n[5s recv test, 详细]")
t0 = time.monotonic()
n = 0
errors = 0
while time.monotonic() - t0 < 5.0:
    m = bus.recv(timeout=0.2)
    if m is None:
        continue
    n += 1
    if m.is_error_frame:
        errors += 1
        continue
    if n <= 5:
        hex_str = " ".join(f"{b:02X}" for b in bytes(m.data))
        print(f"  #{n} aid=0x{m.arbitration_id:03X}  data={hex_str}")
print(f"\n  recv total {n} 帧, errors {errors}")

# 试用 SDK 调一下 get_joint_angles 看能不能拿到
print("\n[try SDK get_joint_angles]")
ret = robot.get_joint_angles()
print(f"  ret: {ret}")
if ret is not None and hasattr(ret, "msg"):
    print(f"  msg: {ret.msg}")

robot.disconnect()

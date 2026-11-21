"""验证 0x251-0x257 解码是否正确.

跑 10 秒,每秒打印一次 follower joints + leader joints.
请用户在期间拖动 follower 或 leader,观察:
  - leader 数值应随你拖示教器变化(已知 work)
  - follower 数值应随 leader 主从同步而变化

如果 follower 数值一直为 0 或离谱,说明解码假设错了,需要 sniff raw data 重新猜.
"""
import io, sys, time, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW
from data_pipeline.core.can_streamer import CanStreamer

cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
    interface="agx_cando", channel="0")
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
time.sleep(0.3)
bus = robot._ctx.get_comm().recv_bus

streamer = CanStreamer(bus)
streamer.start()
time.sleep(0.5)

print("=" * 70)
print("请在接下来 10 秒拖动 leader(示教器)。")
print("leader 7 关节角度应该随你的动作变化,follower 也应该主从跟随。")
print("若 follower 一直全 0 → 0x251-0x257 解码假设错了。")
print("=" * 70)

t0 = time.monotonic()
for i in range(10):
    time.sleep(1.0)
    leader = streamer.leader_snapshot()
    follower = streamer.follower_snapshot()
    elapsed = time.monotonic() - t0
    print(f"t={elapsed:5.1f}s")
    print(f"  leader   J1-J7 deg = {[f'{v:+7.2f}' for v in leader.joints_deg]}")
    print(f"  follower J1-J7 deg = {[f'{v:+7.2f}' for v in follower.joints_deg]}")
    print(f"  leader gripper = {leader.gripper_mm:.2f} mm")
    print(f"  follower frame_count = {follower.frame_count}  (期望持续增长)")
    print()

streamer.stop()
robot.disconnect()

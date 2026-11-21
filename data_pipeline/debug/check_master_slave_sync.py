"""Live 监视 leader vs follower joints,确认主从物理跟随.

跑 15 秒,每 0.3 秒打印一次 leader 和 follower 的 7 关节角度差.
请在期间拖动示教器,观察:
  - leader 数值随你拖动变化 (已知正确)
  - follower 数值应该跟随 leader,延迟 < 200ms
  - 两者差值应该接近 0 (< 5 deg, 主从平稳跟随)

如果 follower 不跟随 → 主从坏了
如果 follower 数值跟 leader 完全不一样且不变 → leader broadcast 解码可能是控制目标而非当前位
"""
import io, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW
from data_pipeline.core.can_streamer import CanStreamer

cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
    interface="agx_cando", channel="0")
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
time.sleep(0.3)
bus = robot._ctx.get_comm().recv_bus

s = CanStreamer(bus)
s.start()
time.sleep(0.5)

print("=" * 90)
print("请在 15 秒内 慢慢 拖动示教器(leader)。每秒看一次 leader vs follower 差.")
print("=" * 90)
print(f"{'t(s)':>5} | {'J1':>16} | {'J2':>16} | {'J3':>16} | {'J4':>16}")
print(f"{'':>5} | {'lead/foll/diff':>16} | {'lead/foll/diff':>16} | {'lead/foll/diff':>16} | {'lead/foll/diff':>16}")
print("-" * 90)

t0 = time.monotonic()
max_diffs = [0.0] * 7
while time.monotonic() - t0 < 15.0:
    L = s.leader_snapshot()
    F = s.follower_snapshot()
    row = f"{time.monotonic()-t0:5.1f} |"
    for i in range(4):
        d = L.joints_deg[i] - F.joints_deg[i]
        max_diffs[i] = max(max_diffs[i], abs(d))
        row += f" {L.joints_deg[i]:+5.1f}/{F.joints_deg[i]:+5.1f}/{d:+4.0f} |"
    print(row)
    time.sleep(0.3)

print()
print("各关节 (L - F) 绝对差最大值:")
for i in range(7):
    print(f"  J{i+1}: {max_diffs[i]:.1f} deg")

s.stop()
robot.disconnect()

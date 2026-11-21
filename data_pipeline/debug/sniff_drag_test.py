"""跑 15 秒,期间用户慢慢拖动 J2 (示教器第二个关节,前后摆 30 度).

每秒打印一次:
  - 0x155 0x156 0x157 0x170 的最新 raw bytes(看 byte 哪些位置在变化)
  - 0x251-0x257 解码的 follower 7 关节当前值(已知正确)

观察重点:
  1. follower J2 数值是否随你拖动变化 → 验证主从是否物理跟随
  2. 0x155 raw bytes 是否变化 → 验证 leader 是否广播当前位置
  3. 哪些 byte 位置随 J2 变化 → 推断 leader 真正编码
"""
import io, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

LEADER_IDS = (0x155, 0x156, 0x157, 0x170)
FOLLOWER_IDS = tuple(range(0x251, 0x258))

cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
    interface="agx_cando", channel="0")
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
time.sleep(0.3)
bus = robot._ctx.get_comm().recv_bus

print("=" * 90)
print("跑 15 秒。请慢慢前后摆动示教器 J2 (大臂),来回 30 度,持续整个 15 秒。")
print("=" * 90)

leader_data = {aid: None for aid in LEADER_IDS}
follower_data = {aid: None for aid in FOLLOWER_IDS}

def decode_follower(data):
    """byte 4-7 BE int32 mrad → deg"""
    if data is None or len(data) < 8: return None
    mrad = int.from_bytes(data[4:8], "big", signed=True)
    return mrad * 0.001 * 57.2958

t0 = time.monotonic()
last_print = t0

while time.monotonic() - t0 < 15.0:
    m = bus.recv(timeout=0.02)
    if m is None or m.is_error_frame: continue
    aid = m.arbitration_id
    if aid in LEADER_IDS:
        leader_data[aid] = bytes(m.data)
    elif aid in FOLLOWER_IDS:
        follower_data[aid] = bytes(m.data)

    now = time.monotonic()
    if now - last_print >= 1.0:
        last_print = now
        elapsed = now - t0
        print(f"\n--- t={elapsed:4.1f}s ---")
        # Follower 7 joints (decoded)
        follower_deg = []
        for i in range(7):
            v = decode_follower(follower_data[0x251 + i])
            follower_deg.append(v if v is not None else float('nan'))
        print(f"  follower deg: [{', '.join(f'{v:+7.2f}' for v in follower_deg)}]")
        # Leader raw bytes
        for aid in LEADER_IDS:
            d = leader_data[aid]
            if d:
                hex_str = " ".join(f"{b:02X}" for b in d)
                print(f"  leader 0x{aid:03X}: {hex_str}")
            else:
                print(f"  leader 0x{aid:03X}: (no data)")

robot.disconnect()
print("\n[完成] 观察 follower J2 是否随你拖动变化,leader 0x155 raw 是否在变")

"""做一个安全的小幅度 move_j 测试：所有关节移动 +0.05 rad，监测追踪情况。

会在动之前 3 秒倒计时，并打印目标关节角与软限位余量；任何关节会超限就拒绝执行。

用法：
    python 03_try_move_j.py [delta_rad]
    python 03_try_move_j.py 0.05    # 默认 +0.05 rad ≈ 2.86°
    python 03_try_move_j.py -0.05   # 反方向

⚠️ 跑之前：周围清空 + 手放急停
"""
import sys
import time

from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

DELTA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
SPEED_PERCENT = 30  # 30% 速度，安全
LIMITS_DEG = [(170, 170), (100, 100), (170, 170), (100, 100),
              (170, 170), (100, 100), (170, 170)]


def deg(rad):
    return rad * 57.2958


def main():
    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.DEFAULT,
        interface="agx_cando",
        channel="0",
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()

    print("使能 + 切 normal 模式...")
    while not robot.enable():
        robot.set_normal_mode()
        time.sleep(0.01)
    print("✓ 使能成功")

    # 设置 30% 速度
    try:
        robot.set_speed_percent(SPEED_PERCENT)
        print(f"✓ 速度设为 {SPEED_PERCENT}%")
    except Exception as e:
        print(f"⚠️ set_speed_percent 失败: {e}")

    time.sleep(0.5)

    # 读 + 检查
    ja = robot.get_joint_angles()
    if ja is None:
        print("🔴 读不到关节角，退出")
        robot.disable(); robot.disconnect(); return
    current = list(ja.msg)
    target = [c + DELTA for c in current]

    print(f"\n当前关节角(deg): {[round(deg(x), 1) for x in current]}")
    print(f"目标关节角(deg): {[round(deg(x), 1) for x in target]}")
    print(f"每个关节移动:    {deg(DELTA):+.2f}°")

    # 软限位预检
    over_limit = []
    for i, (t, (lo, hi)) in enumerate(zip(target, LIMITS_DEG), 1):
        td = deg(t)
        if td < -lo or td > hi:
            over_limit.append((i, td, lo, hi))
    if over_limit:
        print("\n🔴 目标超软限位，拒绝执行：")
        for i, td, lo, hi in over_limit:
            print(f"  J{i}: 目标 {td:+.1f}°，限位 ±({lo},{hi})")
        robot.disable(); robot.disconnect(); return

    print("\n3 秒后开始移动（按 Ctrl+C 取消）...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    print("\nmove_j 执行中...")
    robot.move_j(target)

    print("\n监测运动过程（每秒一次，最多 8 秒）：")
    for sec in range(8):
        time.sleep(1)
        ja2 = robot.get_joint_angles()
        if ja2 is None:
            print(f"  T+{sec+1}s 读不到")
            continue
        err = [round(deg(t - c), 2) for t, c in zip(target, ja2.msg)]
        max_err = max(abs(e) for e in err)
        print(f"  T+{sec+1}s 最大误差: {max_err:6.2f}°  各关节: {err}")
        if max_err < 0.1:
            print("  ✓ 全部到位")
            break

    # 看看是否有错误
    st = robot.get_arm_status()
    if st is not None:
        print(f"\n运动后 arm_status: {st.msg.arm_status}, err_status: {st.msg.err_status}")

    robot.disable()
    robot.disconnect()
    print("\n✓ 测试完成")


if __name__ == "__main__":
    main()

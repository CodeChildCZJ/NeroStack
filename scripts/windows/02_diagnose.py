"""读 NERO arm_status，查它现在的控制模式、错误码、关节角和距软限位的余量。

不下发任何运动指令。出问题时第一时间跑这个。

用法：
    python 02_diagnose.py
"""
import time
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

CTRL_MODES = {
    0: "Standby（待机）",
    1: "CAN（CAN 指令控制）",
    2: "Teach（示教模式）",
    3: "Ethernet（以太网）",
    4: "WiFi（WiFi）",
    5: "Remote（遥控）",
    6: "LinkageTeach（联动示教输入）",
    7: "OfflineTraj（离线轨迹）",
    8: "TCP",
}

ARM_STATES = {
    0: "Normal（正常）",
    1: "EmergencyStop（急停）",
    2: "NoSolution（无解）",
    3: "Singularity（奇异点）",
    4: "TargetAngleOverLimit（目标角度超限）",
    5: "JointCommErr（关节通信异常）",
    6: "BrakeNotReleased（关节刹车未释放）",
    7: "Collision（发生碰撞）",
    8: "TeachOverSpeed（示教拖动超速）",
    9: "JointStateErr（关节状态异常）",
    10: "OtherErr（其他异常）",
    11: "TeachRecording（示教记录中）",
    12: "TeachExecuting（示教执行中）",
    13: "TeachPaused（示教暂停）",
    14: "MainNTCOverheat（主控 NTC 过温）",
    15: "ReleaseResNTCOverheat（释放电阻 NTC 过温）",
}

# NERO 7 轴关节软件限位（按用户手册近似值，单位：度）
# 实际限位以官方手册为准
LIMITS = [
    (170, 170),  # J1
    (100, 100),  # J2
    (170, 170),  # J3
    (100, 100),  # J4
    (170, 170),  # J5
    (100, 100),  # J6
    (170, 170),  # J7
]


def main():
    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.DEFAULT,
        interface="agx_cando",
        channel="0",
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()

    print("尝试使能 + 切 normal 模式 ...")
    ok = False
    for _ in range(500):
        if robot.enable():
            ok = True
            break
        robot.set_normal_mode()
        time.sleep(0.01)
    print(f"  使能: {ok}")
    time.sleep(0.5)

    # ===== arm_status =====
    print("\n=== arm_status ===")
    st = robot.get_arm_status()
    if st is None:
        print("  arm_status: None（读不到，可能 CAN 推送没开）")
    else:
        m = st.msg
        print(f"  ctrl_mode     = {m.ctrl_mode}  ({CTRL_MODES.get(m.ctrl_mode, '?')})")
        print(f"  arm_status    = {m.arm_status}  ({ARM_STATES.get(m.arm_status, '?')})")
        print(f"  mode_feedback = {m.mode_feedback}")
        print(f"  motion_status = {m.motion_status}  (0=已到位, 1=未到位)")
        print(f"  err_status    = {m.err_status}  {'  ← ⚠️ 非 0 = 有错' if m.err_status else ''}")

        if m.arm_status != 0:
            print(f"\n  🔴 注意：arm_status = {m.arm_status}，非 Normal 状态下 move_j 不会执行")
            print(f"     → 先在 NERO web UI 里清错，或者按一下复位")

    # ===== 关节限位检查 =====
    print("\n=== 关节软件限位余量 ===")
    ja = robot.get_joint_angles()
    if ja is None:
        print("  读不到关节角")
    else:
        current_deg = [round(x * 57.2958, 1) for x in ja.msg]
        print(f"  当前角度(deg): {current_deg}")
        print()
        any_warn = False
        for i, (cur, (lo, hi)) in enumerate(zip(current_deg, LIMITS), 1):
            margin_lo = cur - (-lo)
            margin_hi = hi - cur
            min_margin = min(margin_lo, margin_hi)
            flag = ""
            if min_margin < 0:
                flag = "  🔴 已超限"
                any_warn = True
            elif min_margin < 5:
                flag = "  ⚠️ 接近限位（<5°）"
                any_warn = True
            print(f"  J{i}: {cur:+7.1f}°  限位 ±{lo}°  距下限 {margin_lo:+7.1f}°  距上限 {margin_hi:+7.1f}°{flag}")
        if any_warn:
            print("\n  ⚠️ 建议：先把超限/贴限关节手动拖回安全位置后再 move_j")
        else:
            print("\n  ✓ 所有关节都有余量，可以安全 move_j 小幅度")

    # ===== 关节驱动器状态（每个关节单独看错误码）=====
    print("\n=== 各关节驱动器 ===")
    for j in range(1, 8):
        try:
            ds = robot.get_driver_states(j)
            if ds is None:
                print(f"  J{j}: 读不到")
            else:
                msg = ds.msg
                attrs = {k: getattr(msg, k) for k in dir(msg) if not k.startswith("_")}
                err = attrs.get("err_status", attrs.get("error", "?"))
                print(f"  J{j}: err={err}")
        except Exception as e:
            print(f"  J{j}: 读取失败 ({e.__class__.__name__})")

    robot.disable()
    robot.disconnect()
    print("\n完成。")


if __name__ == "__main__":
    main()

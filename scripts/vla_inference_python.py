#!/usr/bin/env python3
"""VLA 推理 + pyAgxArm 直连控制的最小骨架（路径 A）。

按 docs/04_vla_integration.md 中的 "路径 A" 实现。
**这是一个模板**：vla_predict() 用占位实现，请换成你的真实模型。

usage:
    python3 scripts/vla_inference_python.py
"""
import time
import sys
import numpy as np

# === 相机 ===  (废弃模板: 没人用; 我们的 DCW 走 realstack cam-service, 深度要 pyorbbecsdk 1.x)
try:
    from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat
except ImportError:
    print("[!] pyorbbecsdk 没装：pip install pyorbbecsdk 或编译 refs/repos/pyorbbecsdk")
    sys.exit(1)

# === 臂 ===
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW


# ----------- 你要替换的部分 ----------- #
def vla_predict(rgb: np.ndarray, joint_state: np.ndarray, prompt: str) -> dict:
    """占位：返回 7-DoF 目标位姿 (x,y,z,rx,ry,rz) + gripper [0,1]。"""
    # TODO: 加载你的 VLA 模型并推理
    # 例：
    #   with torch.no_grad():
    #       out = model(rgb_t, state_t, prompt)
    #   return parse_action(out)
    return {
        "tcp_pose": [0.3, 0.0, 0.4, 0.0, 0.0, 0.0],
        "gripper": 0.05,
    }
# -------------------------------------- #


def safety_check(target, prev):
    """返回 True = 允许执行。"""
    # 工作空间限制（按你的实际安装位置改）
    x, y, z = target[:3]
    if not (0.1 < x < 0.7):  return False
    if not (-0.4 < y < 0.4): return False
    if not (0.05 < z < 0.8): return False
    # delta 阈值
    if prev is not None:
        dxyz = np.linalg.norm(np.array(target[:3]) - np.array(prev[:3]))
        if dxyz > 0.08:  # 单步最大 8cm
            print(f"[safety] delta {dxyz:.3f}m too large, skip")
            return False
    return True


def main():
    prompt = "pick up the red cube and put it in the box"

    # --- 相机 ---
    pipe = Pipeline()
    config = Config()
    config.enable_stream(OBSensorType.COLOR_SENSOR, 640, 480, OBFormat.RGB, 30)
    pipe.start(config)

    # --- 臂 ---
    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.V112,   # 按你的固件改
        interface="socketcan",
        channel="can0",
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    while not robot.enable():
        time.sleep(0.01)
    print("[ok] arm enabled")

    prev_action = None
    try:
        while True:
            t0 = time.time()

            # 1) 观测
            frames = pipe.wait_for_frames(100)
            if frames is None:
                continue
            color = frames.get_color_frame()
            if color is None:
                continue
            rgb = np.asarray(color.get_data()).reshape(480, 640, 3)

            ja = robot.get_joint_angles()
            if ja is None:
                continue
            state = np.array(ja.msg)

            # 2) 推理
            action = vla_predict(rgb, state, prompt)
            target = action["tcp_pose"]

            # 3) 安全检查
            if not safety_check(target, prev_action):
                continue

            # 4) 下发
            robot.move_p(target, speed=30)
            # 夹爪：robot.set_gripper(action["gripper"])  # 看 API 实际函数名

            prev_action = target
            dt = time.time() - t0
            print(f"loop {1/dt:5.1f} Hz | target {target}")

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止")
    finally:
        robot.emergency_stop()
        robot.disable()
        robot.disconnect()
        pipe.stop()


if __name__ == "__main__":
    main()

"""NeroEnvironment — openpi Runtime 的真机环境实现。

参考 openpi `examples/aloha_real/env.py`:
  - openpi 仓: packages/openpi-client/src/openpi_client/runtime/environment.py
  - 抽象基类要求 4 个方法: reset / is_episode_complete / get_observation / apply_action

依赖 (硬依赖):
  - numpy
  - openpi_client.image_tools (resize_with_pad,见 protocol §3 关键约定)
依赖 (软依赖):
  - opencv-python: 双相机 / 图像 resize fallback
  - pyAgxArm: NERO SDK (在 _connect_arm 内部 import,纯 client/dry_run 时不必装)

设计:
  - 双相机用 cv2.VideoCapture 直开 (与 nero_data_ui 同套索引: cam_wrist_idx=1, cam_high_idx=0)
    注意: 真机联调时若 UI 已经在跑会与本进程抢相机,联调前关掉 UI 或换索引
  - NERO state: SDK get_joint_angles() 返回 rad (msg=list[float] 长度 7),内部 *RAD2DEG → deg
                effector.get_gripper_status() 返回 m,内部 *1000 → mm
                与训练数据 (data_pipeline/core/collect.py build_qpos) / SafetyFilter 单位一致
  - NERO action: 输入 deg → *DEG2RAD → move_j(joints_rad)
                 输入 mm → /1000 → move_gripper_m(value_m)
  - SDK API 参考 (本文件不再 TODO,实跑前用户按 NERO 状态调试 SAFE_HOME_POSE / 速度即可):
      * nero_data_ui/controllers/hardware_manager.py L12-24  (create_agx_arm_config)
      * data_pipeline/core/collect.py L124-132              (firmware/interface/channel)
      * scripts/windows/03_try_move_j.py L34-82             (enable + set_speed_percent + move_j)
      * pyAgxArm/demos/nero/test1.py                        (init_effector + move_gripper_m)
  - **不在 import nero_env.py 时连接 SDK** — Factory 在 __init__ 才调
    (与 client.py 显式构造时机一致)

观测格式 (与 docs/05 §3 + nero_policy.NeroInputs 严格对齐):
    {
      "observation/image":         np.uint8 (224, 224, 3),  # high cam
      "observation/wrist_image":   np.uint8 (224, 224, 3),  # wrist cam
      "observation/state":         np.float32 (32,),        # NERO 8 前置 + 24 个 0
      "prompt":                    str,
    }
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from typing import Optional

import numpy as np

from .protocol import (
    ACTION_DIM_NERO,
    IMG_H,
    IMG_W,
    OBS_KEY_IMAGE,
    OBS_KEY_PROMPT,
    OBS_KEY_STATE,
    OBS_KEY_WRIST,
    STATE_DIM_MODEL,
    STATE_DIM_NERO,
    TASK_PROMPT_DEFAULT,
)
from .safety import SafetyFilter

# --- openpi_client 软导入 (resize_with_pad 必用,装不上就给清晰报错) ---
try:
    from openpi_client.runtime.environment import Environment as _OpenpiEnvironmentBase
    from openpi_client import image_tools as _image_tools
except ImportError as e:
    raise ImportError(
        "[NeroEnvironment] 需要 openpi_client 才能跑.\n"
        "  方案 1: pip install openpi-client\n"
        "  方案 2: pip install -e /path/to/openpi/packages/openpi-client\n"
        f"原始错误: {e!r}"
    )

# --- cv2 软导入 (USB cam 需要; 如果没装会在 connect_cameras 里报错) ---
try:
    import cv2
except ImportError:
    cv2 = None


# === 单位换算 (NERO SDK 内部使用 SI: rad / m;client 与训练数据使用 deg / mm) ===
_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0
_M2MM = 1000.0
_MM2M = 1.0 / 1000.0

# 起 NERO 时第一次 move_j 用 30%;实跑可调
_DEFAULT_SPEED_PERCENT = 30

# 夹爪闭合力 (N) — pyAgxArm.move_gripper_m 默认 1.0 N,与 nero_data_ui 一致
_GRIPPER_FORCE_N = 5.0  # opus agent 报告: 1N 太小, 5-10N 才能夹紧物体


# === 安全 home pose (模块顶级常量, vla/goto_home.py --write-env 会自动更新这一行) ===
# 8 维 = [j0..j6 deg, gripper mm]. 实跑前用户必须校准 (跑 goto_home.py --read --write-env).
# 来源 (2026-06-07 第二次校准): 直接抄训练 dataset ep0 第 1 帧 state, 让模型 cold start
# 看到 state + cam 都在训练分布内 (czj 之前手拖的 home j7 偏 30°, 导致 wrist cam 朝下乱拍).
SAFE_HOME_POSE = [0.8790, -100.4850, 2.0060, 125.9090, 0.4300, -4.1660, 95.9130, 0.4530]


class NeroEnvironment(_OpenpiEnvironmentBase):
    """NERO 真机环境 — openpi Runtime 的接口实现。

    每个 step 流程:
        runtime.run_step():
            obs = env.get_observation()
            action = policy.infer(obs)["actions"][i]   # ActionChunkBroker 内部展开
            env.apply_action({"actions": action})       # openpi 的约定: dict-wrap
    """

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------
    def __init__(
        self,
        prompt: str = TASK_PROMPT_DEFAULT,
        cam_wrist_idx: int = 1,
        cam_high_idx: int = 0,
        can_channel: str = "0",
        safety_filter: Optional[SafetyFilter] = None,
        dry_run: bool = False,
        live_viz: bool = False,
        log_trajectory: bool = False,
        traj_tag: Optional[str] = None,
        max_steps: Optional[int] = None,
        dump_obs: bool = False,
        brighten: float = 0.0,
    ):
        """
        Args:
            prompt: 任务自然语言, server 端用于条件化 Pi0.5
            cam_wrist_idx / cam_high_idx: cv2.VideoCapture 索引, 与 UI 一致
            can_channel: pyAgxArm 的 USB-CAN 通道, Windows 上一般是 "0"
            safety_filter: 安全层,None 时构造一个默认的
            dry_run: True 时不实际下发到 NERO,只 print (无臂联调用)
            live_viz: True 时启动 cv2.imshow 实时窗口看 cam + state + action
        """
        self.prompt = prompt
        self.cam_wrist_idx = cam_wrist_idx
        self.cam_high_idx = cam_high_idx
        self.can_channel = can_channel
        self.dry_run = dry_run
        # 调亮: 真机比训练暗(光照OOD), 加性提亮匹配训练亮度 (Linux量化 high暗~24/wrist暗~16)
        self._brighten = float(brighten)
        if self._brighten:
            print(f"[NeroEnvironment] ★ BRIGHTEN +{self._brighten:.0f} (补真机偏暗的光照OOD, 喂模型前调亮)")
        # viz (按 flag 启动, 减少不需要时的开销)
        self._viz = None
        if live_viz:
            try:
                from .live_viz import LiveViz
                self._viz = LiveViz()
                print("[NeroEnvironment] LiveViz ON (按 q 退出)")
            except Exception as e:
                print(f"[NeroEnvironment] LiveViz 启动失败 {e!r}, 跳过")
        # trajectory logger (按 flag 启动, 退出时落盘 NPZ)
        self._log_traj = log_trajectory
        self._traj_log = {"t": [], "state": [], "raw": [], "safe": []} if log_trajectory else None
        self._traj_tag = traj_tag
        self._max_steps = max_steps
        self._step_count = 0
        # mp4 writer (跟 log_trajectory 同步开关 — 录推理时双 cam 视频, 模型视角)
        self._video_writer = None  # 延迟 init, 等 get_observation 第一次知道 shape
        self._video_path = None
        # 方案B: 像素级 dump 模型真看到的 224 RGB 双cam + state (喂 Linux 开环诊断 vision OOD)
        self._dump_obs = dump_obs
        self._obs_dump = {"cam_high": [], "cam_wrist": [], "state": [], "t": []} if dump_obs else None

        self._cam_wrist = None
        self._cam_high = None
        # ②30Hz 自检: 相邻 get_observation 间隔 = 控制环周期, 滚动打印实测 Hz + max dt
        # (max dt 暴露每 action_horizon 步一次的 server 往返 stall)
        self._loop_t_last = None
        self._loop_dts = []
        self._robot = None  # pyAgxArm robot 句柄, 见 _connect_arm
        self._effector = None  # pyAgxArm gripper 句柄, 见 _connect_arm

        self._episode_count = 0
        self._done = False
        self._last_state: Optional[np.ndarray] = None  # (8,) NERO

        self.safety = safety_filter or SafetyFilter()

        # 连硬件 (失败抛异常, Runtime 不会启动)
        self._connect_cameras()
        self._connect_arm()

    # ------------------------------------------------------------------
    # 硬件 — 相机
    # ------------------------------------------------------------------
    def _connect_cameras(self):
        """双相机后台抓帧 (复用 data_pipeline CamStreamer, 与 nero_data_ui 同套索引)。

        ②30Hz (2026-06-15): 旧版每帧串行阻塞 cap.read() 双 cam ~60ms → 控制环卡在
        ~20Hz, chunk 慢放 1.5x → 闭爪命令该触发时臂还没扎到底 = 真机浅下扎主因(a)。
        改用 CamStreamer: 每路一个后台线程持续 grab+retrieve(BUFFERSIZE=1 拿最新帧),
        主循环 snapshot() 瞬时返回缓存帧 (~0ms) → 每步耗时降到 33ms 以内 → Runtime
        的 max_hz=30 cap 自然生效, 精确 30Hz 匹配训练 fps。

        提示: 若 nero_data_ui 已经在跑会抢同一相机, 联调时关掉 UI 或换索引。
        """
        if cv2 is None:
            raise RuntimeError(
                "[NeroEnvironment] opencv-python 没装: pip install opencv-python"
            )
        # data_pipeline 在 repo root (vla/ 的上一级)。python -m vla.client 从 root 跑时
        # 本就可 import; 兜底加 sys.path 防从别处启动。
        import sys
        _root = str(Path(__file__).parent.parent)
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from data_pipeline.core.cam_streamer import CamStreamer

        # CamStreamer.start() 内部: open(CAP_DSHOW) + set 640x480/fps30/BUFFERSIZE=1
        # + 预热 30 帧 (DaBai 冷启动曝光收敛慢), 失败抛 RuntimeError。
        # ★ 640x480 必须匹配训练采集, 否则视场/长宽比不同 → resize_with_pad 构图不一致 = 假 OOD。
        self._cam_wrist = CamStreamer(self.cam_wrist_idx, name="wrist", width=640, height=480, fps=30)
        self._cam_high = CamStreamer(self.cam_high_idx, name="high", width=640, height=480, fps=30)
        self._cam_wrist.start()
        self._cam_high.start()

        # 等首帧就绪: start() 的预热帧没写入 _snap, 要后台 _loop 跑一圈才有。最多等 ~3s。
        deadline = time.monotonic() + 3.0
        for _nm, _cam in (("wrist", self._cam_wrist), ("high", self._cam_high)):
            while _cam.snapshot().rgb is None and time.monotonic() < deadline:
                time.sleep(0.02)
            _snap = _cam.snapshot()
            if _snap.rgb is None:
                raise RuntimeError(
                    f"[NeroEnvironment] cam {_nm} (idx={_cam.cam_index}) 3s 内没出帧 "
                    f"— 索引错? 被 nero_data_ui 抢占?"
                )
            _h, _w = _snap.rgb.shape[:2]
            print(f"[NeroEnvironment] cam {_nm} 后台流就绪, 帧 {_w}x{_h} (目标 640x480, 匹配训练)")
            if (_w, _h) != (640, 480):
                print(f"[NeroEnvironment] ⚠️ cam {_nm} 不是 640x480! 当前 {_w}x{_h} — 训推分辨率不一致会造成视场OOD")
        print(f"[NeroEnvironment] cameras OK async (wrist={self.cam_wrist_idx}, "
              f"high={self.cam_high_idx}) — snapshot 瞬时读, 目标 30Hz")

    def _read_cam(self, streamer) -> np.ndarray:
        """从后台 CamStreamer 取最新帧 (瞬时, 不阻塞): BGR → RGB, resize_with_pad 224 uint8。"""
        snap = streamer.snapshot()
        bgr = snap.rgb  # CamStreamer 存 OpenCV 原生 BGR (640x480), 主循环负责转 RGB
        if bgr is None:
            # 后台流还没出帧 / 断连 (CamStreamer 自带重连) — 返回全 0 不打断 Runtime
            return np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # openpi 自带 resize_with_pad — 必用, 不要换 cv2.resize
        # (docs/05 §3 + ACT 时代踩坑 #4: 等比 + 黑边 vs 直接 resize 成功率天差地别)
        resized = _image_tools.resize_with_pad(rgb, IMG_H, IMG_W)
        if self._brighten:
            resized = np.clip(resized.astype(np.int16) + int(self._brighten), 0, 255).astype(np.uint8)
        return resized.astype(np.uint8)

    # ------------------------------------------------------------------
    # 硬件 — NERO 臂 (follower) + 末端 AGX 二指夹爪
    # ------------------------------------------------------------------
    def _connect_arm(self):
        """连 NERO 单臂 (follower) + 末端 AGX 二指夹爪。

        SDK 调用模式与下面参考一致 (units: rad / m,内部转换交给 _read/_send):
          * nero_data_ui/controllers/hardware_manager.py L12-24 (_create_robot)
          * data_pipeline/core/collect.py L124-132 (setup_hardware 中的 NERO bring-up)
          * scripts/windows/03_try_move_j.py L34-49 (enable + set_normal_mode + set_speed_percent)
          * pyAgxArm/demos/nero/test1.py L62-63 (init_effector(AGX_GRIPPER))

        固件常量 NeroFW.V112 来自 memory:
          * nero_first_arm_recovered.md  — 第一只 NERO V1.121 + AGX 二指夹爪
          * nero_second_arm_known_good.md — 第二只 NERO V1.121

        共线 master/slave: 训练数据用 leader 端 0x158/0x159 sniff 同步 follower,
        VLA 推理只对 follower 下发,所以这里只连 follower 一臂即可。
        """
        if self.dry_run:
            print("[NeroEnvironment] dry_run=True, 跳过 arm 连接")
            self._robot = None
            self._effector = None
            return

        # 真机依赖,延迟到此处才 import,避免 client 端 import 链触发
        from pyAgxArm import (
            create_agx_arm_config,
            AgxArmFactory,
            ArmModel,
            NeroFW,
        )

        cfg = create_agx_arm_config(
            robot=ArmModel.NERO,
            firmeware_version=NeroFW.V112,  # 真机两只都升到 V1.121,V112 对应 >= 1.12
            interface="agx_cando",            # Windows + candleLight USB-CAN 走 agx_cando
            channel=self.can_channel,         # 默认 "0"
        )
        self._robot = AgxArmFactory.create_arm(cfg)
        self._robot.connect()

        # enable + normal_mode 复用 nero_data_ui / 03_try_move_j 的做法:
        # 超限位时 enable 会卡住,扰动一下 motion mode 让它通过 (memory: nero_motion_mode_and_enable.md)
        deadline = time.monotonic() + 5.0
        while not self._robot.enable():
            self._robot.set_normal_mode()
            if time.monotonic() > deadline:
                raise RuntimeError(
                    "[NeroEnvironment] NERO enable 5s 超时. "
                    "检查: 1) NERO 绿灯 2) 不在急停 3) 关节没贴限位 4) Web UI 没占控制权"
                )
            time.sleep(0.01)

        # !!! 关键 !!! 显式禁用 0x470 主从 linkage —
        # NERO 双臂出厂默认 follower_mode=0xFC (跟随 leader 0x15X),
        # VLA 推理时 leader 在 home 不动, follower 试图执行 setpoint 但 linkage 把它
        # 拉回 leader 位置 → 关节上下抖动 (czj 2026-06-07 实测).
        # !!! v112 firmware 的 set_normal_mode() 是 NO-OP !!!
        # (源: pyAgxArm/.../nero/versions/v112/driver.py:101)
        # 必须直接调下层 private API _set_leader_follower_config 才真发 0x470.
        try:
            self._robot.set_normal_mode()  # v112 = no-op, 兼容性留着
            self._robot._set_leader_follower_config(linkage_config=0x00)  # 真发 0x470
            time.sleep(0.05)
            print("[NeroEnvironment] 0x470 linkage_config=0x00 via _set_leader_follower_config")
        except Exception as e:
            print(f"[NeroEnvironment] _set_leader_follower_config 警告: {e!r}")

        # 真机执行的第一帧总有惯量, 30% 速度起步 (用户实跑可改)
        try:
            self._robot.set_speed_percent(_DEFAULT_SPEED_PERCENT)
        except Exception as e:
            # SDK 偶尔在 enable 完成早期 ACK 失败,不致命
            print(f"[NeroEnvironment] set_speed_percent({_DEFAULT_SPEED_PERCENT}%) 警告: {e!r}")

        # 默认进入 'j' (joint move) 模式 — Pi0.5 输出 joint deg, 用 move_j 下发最自然
        # (与 SafetyFilter 单位一致;move_p 走 Cartesian 反而需要 IK,慢且不稳)
        try:
            self._robot.set_motion_mode(self._robot.OPTIONS.MOTION_MODE.J)
        except Exception as e:
            print(f"[NeroEnvironment] set_motion_mode('j') 警告: {e!r}")

        # 末端 AGX 二指夹爪 (memory: nero_first_arm_recovered.md — 二指夹爪 V2.0.7)
        # 待用户实测验证: 如果用的是 Revo2 灵巧手, 改成 robot.OPTIONS.EFFECTOR.REVO2
        try:
            self._effector = self._robot.init_effector(
                self._robot.OPTIONS.EFFECTOR.AGX_GRIPPER
            )
        except Exception as e:
            self._effector = None
            print(
                f"[NeroEnvironment] init_effector(AGX_GRIPPER) 失败 {e!r}, "
                f"将以空夹爪 state/action 跑 (gripper mm 输出 0, 输入忽略)"
            )

        print(
            f"[NeroEnvironment] NERO arm enabled "
            f"(channel={self.can_channel}, firmware=NeroFW.V112, effector="
            f"{'AGX_GRIPPER' if self._effector else 'NONE'})"
        )

    def _read_arm_state(self) -> np.ndarray:
        """返回 (8,) float32 = [j0..j6 deg, gripper mm].

        SDK 返回单位:
          - get_joint_angles().msg = list[float] 长度 7, 单位 rad (driver.py L196-248)
          - get_gripper_status().msg.value = float, 单位 m (driver.py L188-231)
        转成 deg / mm 与训练数据 + SafetyFilter + nero_data_ui 一致。
        """
        if self.dry_run or self._robot is None:
            # 模拟一个静止零位 state, 联调 server 时够用
            return np.zeros(STATE_DIM_NERO, dtype=np.float32)

        # ---- 关节 (rad → deg) ----
        ja = self._robot.get_joint_angles()
        if ja is None or ja.msg is None:
            # CAN 抖动时 SDK 返回 None, 沿用上一帧 hold (与 nero_data_ui 同策略)
            if self._last_state is not None:
                return self._last_state.copy()
            return np.zeros(STATE_DIM_NERO, dtype=np.float32)
        joints_deg = [float(j) * _RAD2DEG for j in ja.msg]
        if len(joints_deg) < 7:
            joints_deg += [0.0] * (7 - len(joints_deg))

        # ---- 夹爪 (m → mm) ----
        # 待用户实测验证: 主从态 (set_leader_mode/set_follower_mode) 下 get_gripper_status
        # 已知会返回 None (见 data_pipeline/README.md L190), VLA 推理时是 follower 独立态
        # 不走主从, 这里应该能读到; 读不到就用上一帧 hold (避免 0 mm 假闭合)
        grip_mm = 0.0
        if self._effector is not None:
            try:
                gs = self._effector.get_gripper_status()
                if gs is not None and gs.msg is not None:
                    grip_mm = float(gs.msg.value) * _M2MM
                elif self._last_state is not None:
                    grip_mm = float(self._last_state[7])
            except Exception as e:
                print(f"[NeroEnvironment] get_gripper_status 警告 {e!r}, hold last")
                if self._last_state is not None:
                    grip_mm = float(self._last_state[7])

        return np.array(joints_deg + [grip_mm], dtype=np.float32)

    def _send_arm_action(self, action_8d: np.ndarray):
        """下发一帧 (8,) float32 = [j0..j6 deg, gripper mm].

        SDK 输入单位:
          - move_j(joints): list[float] 长度 7, 单位 rad (driver.py L855-880)
          - effector.move_gripper_m(value, force): value 单位 m, force 单位 N
            (effector/agx_gripper/default/driver.py L368-392)
        客户端 deg/mm 在此处转 rad/m 再下发。
        """
        if self.dry_run or self._robot is None:
            print(
                f"[NeroEnvironment dry_run] send action: "
                f"joint_deg={action_8d[:7].round(2).tolist()} grip_mm={action_8d[7]:.2f}"
            )
            return

        # ---- 关节 (deg → rad) ----
        joints_rad = [float(d) * _DEG2RAD for d in action_8d[:7]]
        try:
            # move_j 内部已经走 _maybe_set_motion_mode('j') + clamp 到 SDK joint_limits.
            # SafetyFilter 已做更严的 Δ-clip + EMA, 这里直接下发即可.
            self._robot.move_j(joints_rad)
        except Exception as e:
            # 单帧 move_j 失败不致命 (例如瞬时 CAN busy), 跳过等下一帧
            print(f"[NeroEnvironment] move_j 警告 {e!r}, skip this frame")

        # ---- 夹爪 (mm → m) ----
        if self._effector is not None:
            grip_m = max(0.0, float(action_8d[7]) * _MM2M)
            try:
                self._effector.move_gripper_m(value=grip_m, force=_GRIPPER_FORCE_N)
            except Exception as e:
                print(f"[NeroEnvironment] move_gripper_m 警告 {e!r}, skip")

    def _soft_stop(self):
        """ActionWatchdog 超时 callback — damped emergency stop."""
        if self.dry_run or self._robot is None:
            print("[NeroEnvironment dry_run] SOFT STOP")
            return
        try:
            # SDK 的"软急停": 衰减式制动, 没有机械冲击 (driver.py L736-743)
            self._robot.electronic_emergency_stop()
        except Exception as e:
            print(f"[NeroEnvironment] electronic_emergency_stop raised {e!r}")
        print("[NeroEnvironment] SOFT STOP")

    # ------------------------------------------------------------------
    # openpi Environment 接口实现
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """复位关节到 safe home pose.

        SAFE_HOME_POSE 是**保守默认**, 实跑前用户必须按现场布局校准:
          - 当前用 [0]*7 (全零位) — NERO 出厂校准的 zero pose, 远离桌面
          - 夹爪开到 40mm (二指夹爪 V2.0.7 全开 ~70mm, 半开是个安全位置)
        校准方法:
          1. 跑 nero_data_ui 把臂手动拖到一个"远离所有桌面物品 + 不贴限位"的位置
          2. 看 UI 的 Follow J 行, 抄 7 个 deg 值 + grip mm 值
          3. 改下面 SAFE_HOME_POSE 的对应位

        实现采用 move_cpv_pos 单关节回零 (memory: nero_move_cpv_vs_move_j.md):
          - 比 move_j 安全 (绕过规划器, 不会因目标超限位整条 reject)
          - 单关节顺序: 先动 j4/j6 这种限位窄的, 再动 j0..j3 (此处实现就按 0..6 顺序,
            如果你的现场需要特殊顺序, 自己改 jid 的迭代列表)
          - SDK move_cpv_pos 参数 pos 是 rad (见 nero/versions/v112/driver.py L402-428),
            内部转换在这里做

        !!! WARNING !!!
        ============================================================
        第一次跑 reset() 前: **手放急停, 周围空旷, NERO 慢速 30%**.
        SAFE_HOME_POSE 没校准就跑可能把臂送到不该去的位置.
        ============================================================
        """
        # 用顶级常量 (跑 vla/goto_home.py --read --write-env 即可更新)
        _safe_home = np.asarray(SAFE_HOME_POSE, dtype=np.float32)

        # 先把 done 标志清掉, episode 计数 +1
        self._done = False
        self._episode_count += 1
        self._step_count = 0

        if not self.dry_run and self._robot is not None:
            print(
                f"[NeroEnvironment.reset] going to SAFE_HOME_POSE = {SAFE_HOME_POSE}"
            )
            # 用 move_cpv_pos 单关节 (rad), 一次一关节, 比 move_j 安全
            # joint_index 是 1-indexed (SDK 约定: Literal[1, 2, 3, 4, 5, 6, 7])
            for jid_1based in range(1, 8):
                try:
                    pos_rad = float(_safe_home[jid_1based - 1]) * _DEG2RAD
                    self._robot.move_cpv_pos(jid_1based, pos_rad)
                except Exception as e:
                    print(f"[NeroEnvironment.reset] move_cpv_pos j{jid_1based} 警告 {e!r}")
                # 不阻塞等到位 — CPV 是异步, 多关节命令快速发出后, 让真机自己走
            # 夹爪
            if self._effector is not None:
                try:
                    self._effector.move_gripper_m(
                        value=float(_safe_home[7]) * _MM2M,
                        force=_GRIPPER_FORCE_N,
                    )
                except Exception as e:
                    print(f"[NeroEnvironment.reset] move_gripper_m 警告 {e!r}")

        # 至少把 SafetyFilter 的基线 reset 到当前真实 state, 否则第一帧 Δ-clip 会卡住
        try:
            cur = self._read_arm_state()
            self.safety.reset_baseline(cur)
            self._last_state = cur
        except NotImplementedError:
            # 兜底, 理论上 _read_arm_state 已经不再抛
            self.safety.reset_baseline(np.zeros(STATE_DIM_NERO, dtype=np.float32))
        print(f"[NeroEnvironment] reset done (episode={self._episode_count})")

    def is_episode_complete(self) -> bool:
        """简单实现: 永不自动结束, 用户 Ctrl+C 退出。

        如果以后要加任务成功判别 (例如检测到物体进桶), 在这里改。
        """
        if self._max_steps is not None and self._step_count >= self._max_steps:
            return True
        return self._done

    def get_observation(self) -> dict:
        """采集一帧观测, 返回 openpi 标准 dict."""
        # ②30Hz 自检: 量相邻观测间隔 = 控制环真实周期, 每 30 步打印一次滚动 Hz
        _now = time.time()
        if self._loop_t_last is not None:
            self._loop_dts.append(_now - self._loop_t_last)
            if len(self._loop_dts) >= 30:
                _arr = np.array(self._loop_dts)
                _mean = float(_arr.mean())
                _hz = 1.0 / _mean if _mean > 0 else 0.0
                print(f"[NeroEnvironment] ②30Hz 实测: {_hz:.1f}Hz "
                      f"(last30 dt mean {_mean*1000:.1f}ms max {_arr.max()*1000:.1f}ms) 目标30")
                self._loop_dts = []
        self._loop_t_last = _now

        wrist_img = self._read_cam(self._cam_wrist)
        high_img = self._read_cam(self._cam_high)

        try:
            state_nero = self._read_arm_state()
        except NotImplementedError:
            state_nero = np.zeros(STATE_DIM_NERO, dtype=np.float32)
        self._last_state = state_nero

        # pad NERO 8-dim → model 32-dim (前 8 真值, 后 24 个 0)
        state_padded = np.zeros(STATE_DIM_MODEL, dtype=np.float32)
        state_padded[:STATE_DIM_NERO] = state_nero

        # mp4 录: 把 model 真实看到的 224x224 RGB 双 cam 左右拼接, 帧帧写
        if self._log_traj:
            self._write_video_frame(high_img, wrist_img, state_nero)

        # 方案B: 像素级 dump (无 mp4 有损往返) — 存模型真看到的 RGB + state, 帧对齐
        if self._obs_dump is not None:
            self._obs_dump["cam_high"].append(high_img.copy())
            self._obs_dump["cam_wrist"].append(wrist_img.copy())
            self._obs_dump["state"].append(state_nero.copy())
            self._obs_dump["t"].append(time.time())

        # viz hook (cv2.imshow 实时窗口)
        if self._viz is not None:
            try:
                self._viz.feed_obs(wrist_img, high_img, state_nero)
            except Exception as e:
                print(f"[NeroEnvironment] viz.feed_obs raised {e!r}")

        return {
            OBS_KEY_IMAGE: high_img,
            OBS_KEY_WRIST: wrist_img,
            OBS_KEY_STATE: state_padded,
            OBS_KEY_PROMPT: self.prompt,
        }

    def _write_video_frame(self, high_rgb, wrist_rgb, state_nero):
        """把双 cam 拼接 (无字幕, model view 原图) 写 mp4."""
        if self._video_writer is None:
            import datetime
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            tag_part = f"_{self._traj_tag}" if self._traj_tag else ""
            out_dir = Path(__file__).parent / "runs" / "videos"
            out_dir.mkdir(parents=True, exist_ok=True)
            self._video_path = out_dir / f"video_{stamp}{tag_part}.mp4"
            # 拼接: high 224x224 (左) + wrist 224x224 (右) = 448x224, 干净, 无字幕
            W = 224 * 2  # 448
            H = 224
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(
                str(self._video_path), fourcc, 25.0, (W, H)
            )
            if not self._video_writer.isOpened():
                print(f"[NeroEnvironment] WARN: mp4 writer 打不开 {self._video_path}")
                self._video_writer = None
                return
            print(f"[NeroEnvironment] mp4 录制 -> {self._video_path}")

        # 拼: 模型看到的 224x224 → BGR (cv2 写要 BGR), 不加任何 overlay
        high_bgr = cv2.cvtColor(high_rgb, cv2.COLOR_RGB2BGR)
        wrist_bgr = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)
        canvas = np.hstack([high_bgr, wrist_bgr])  # (224, 448, 3) 干净双 cam
        try:
            self._video_writer.write(canvas)
        except Exception as e:
            print(f"[NeroEnvironment] mp4 write raised {e!r}")

    def apply_action(self, action: dict) -> None:
        """openpi 约定: action 是 dict, 真实动作在 action["actions"].

        server (_NeroOutputs) 已 strip 到 8 维, ActionChunkBroker (action_horizon=16,
        见 protocol.ACTION_HORIZON) 从 server 返回的 (16,8) chunk 切到单帧 (8,)。
        下面 raw[:8] 对 (8,) 是兼容性 no-op (历史曾返回 32 维), 然后过 SafetyFilter。
        """
        self._step_count += 1
        raw = np.asarray(action["actions"], dtype=np.float32)
        # 单帧 (32,) — 切前 8 维; 如果上游已经切过 (8,) 也兼容
        if raw.ndim == 1 and raw.shape[0] >= ACTION_DIM_NERO:
            raw_8 = raw[:ACTION_DIM_NERO]
        elif raw.ndim == 1 and raw.shape[0] == ACTION_DIM_NERO:
            raw_8 = raw
        else:
            raise ValueError(
                f"[NeroEnvironment] apply_action 期望 1D >= 8, 收到 shape={raw.shape}"
            )

        # 取当前实测 grip 用于 safety latch 提前释放判断
        state_grip = float(self._last_state[7]) if self._last_state is not None else None
        safe = self.safety.filter(raw_8, state_gripper_mm=state_grip)
        try:
            self._send_arm_action(safe)
        except NotImplementedError:
            # dry_run 场景已在 _send_arm_action 里打印, 这里只兜底
            pass

        # trajectory logger
        if self._traj_log is not None:
            self._traj_log["t"].append(time.time())
            self._traj_log["state"].append(self._last_state.copy() if self._last_state is not None else np.zeros(8))
            self._traj_log["raw"].append(raw_8.copy())
            self._traj_log["safe"].append(safe.copy())

        # viz hook (cv2.imshow 渲染 + waitKey)
        if self._viz is not None:
            try:
                self._viz.feed_action(raw_8, safe, infer_ms=0.0)
                if not self._viz.render():
                    self._done = True
            except Exception as e:
                print(f"[NeroEnvironment] viz raised {e!r}")

    # ------------------------------------------------------------------
    # 便利属性 / 清理
    # ------------------------------------------------------------------
    @property
    def episode_count(self) -> int:
        return self._episode_count

    def mark_done(self):
        """外部 (键盘信号等) 主动结束当前 episode."""
        self._done = True

    def close(self):
        """teardown — 给 main 文件用, openpi Runtime 不会自动调."""
        # 释放 mp4 writer
        if self._video_writer is not None:
            try:
                self._video_writer.release()
                print(f"[NeroEnvironment] mp4 saved -> {self._video_path}")
            except Exception as e:
                print(f"[NeroEnvironment] mp4 release raised {e!r}")
            self._video_writer = None
        # 保存 trajectory log
        if self._traj_log is not None and len(self._traj_log["t"]) > 0:
            import datetime
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            tag_part = f"_{self._traj_tag}" if self._traj_tag else ""
            out_dir = Path(__file__).parent / "runs" / "traj"
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"traj_{stamp}{tag_part}.npz"
            try:
                np.savez(
                    str(out),
                    t=np.array(self._traj_log["t"]),
                    state=np.stack(self._traj_log["state"]),
                    raw=np.stack(self._traj_log["raw"]),
                    safe=np.stack(self._traj_log["safe"]),
                )
                print(f"[NeroEnvironment] trajectory saved -> {out} ({len(self._traj_log['t'])} frames)")
            except Exception as e:
                print(f"[NeroEnvironment] trajectory save failed {e!r}")
        # 方案B: 落盘像素级 obs dump (喂 Linux 开环诊断 vision OOD)
        if self._obs_dump is not None and len(self._obs_dump["t"]) > 0:
            import datetime
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            tag_part = f"_{self._traj_tag}" if self._traj_tag else ""
            out_dir = Path(__file__).parent / "runs"
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"obs_dump_{stamp}{tag_part}.npz"
            try:
                np.savez_compressed(
                    str(out),
                    cam_high=np.stack(self._obs_dump["cam_high"]),
                    cam_wrist=np.stack(self._obs_dump["cam_wrist"]),
                    state=np.stack(self._obs_dump["state"]).astype(np.float32),
                    t=np.array(self._obs_dump["t"]),
                )
                n = len(self._obs_dump["t"])
                print(f"[NeroEnvironment] ★ obs dump (像素级) saved -> {out} ({n} frames) — scp 给 Linux 诊断 vision OOD")
            except Exception as e:
                print(f"[NeroEnvironment] obs dump save failed {e!r}")
        try:
            if self._cam_wrist is not None:
                self._cam_wrist.stop()   # CamStreamer: 停后台线程 + release cap
            if self._cam_high is not None:
                self._cam_high.stop()
        except Exception as e:
            print(f"[NeroEnvironment] cam stop raised {e!r}")
        # NERO teardown — **绝不 disable / disconnect / electronic_emergency_stop**.
        # 经验: disconnect 一定触发红灯; disable 在 enable 后调一遍会让下次起红;
        # electronic_emergency_stop 等同物理急停, 也是红灯. 让 OS 自己释放 CAN 句柄.
        # (v1 时复制的 "标准 teardown" 是错的, 跟 docs/10 §4 记的血泪事实冲突)
        if self._robot is not None:
            self._robot = None
            self._effector = None
        print("[NeroEnvironment] closed (no disable/disconnect, keep enable + green light)")

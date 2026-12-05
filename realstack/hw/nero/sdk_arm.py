"""唯一的 NERO SDK 驱动 (臂 + AGX 二指夹爪), 注册名 "nero_sdk"。

对标: ros2_control SystemInterface (读/写分离, 驱动只做设备 I/O) + LeRobot Robot.connect/send_action;
     SDK 调用与旧 vla/nero_env.py:358-432 逐项一致。
差异: release() 只丢引用, 不 disconnect (会红灯); 读失败 (None / msg=None / <7 维) 抛 HardwareReadError
     而非旧代码补零/沿用 (沿用与计数交 L3); 启动期失败抛 HardwareError。SDK 在默认工厂内才 import pyAgxArm。
     effector 在 connect() (BRINGUP_INFER) 之后才有, 故 NeroSdkGripper 惰性取 arm.effector。
     关节限位透传 (cfg.sdk_joint_limits_from_safety, 默认关): 开时把安全层同一组限位 (rad) 作为 create 参数
     joint_limits= 传给 SDK 并 set_joint_limits_enabled(True); 关时工厂调用与 Plan 1 逐字一致。
     接收证据 (r5, 2026-11-13; 只在 hardware.rx_freshness=true 时启用, 默认关 = 不碰 SDK 回调链, read() 与 r4 相同):
     每次 connect / connect_readonly / prepare_motion 新建 RxMonitor 并经 SDK 公开回调注册
     (rx_monitor.py; 必须排在 SDK 解码器之后 -> connect 在 BRINGUP 之后挂, 只读连接不跟踪夹爪组);
     read() 在 ArmState.status["rx"] 附 RxEvidence("joint") (**先**取证据再读值: 值只会比证据新, 不会更旧);
     夹爪 read() 把 width / force(N, 只作诊断) / mode / RxEvidence("gripper") 放进 last_status, mode 不是 width 时
     抛 HardwareReadError (不把角度当米); read_flange_sdk() 给固件 FK 原样 6 维 + RxEvidence("flange"), 只做交叉核对。
     证据只是附带的, 判不判新鲜由 hub (hardware.rx_freshness, 默认关) 和消费者决定。
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import ConfigError, HardwareError, HardwareReadError
from realstack.core.types import ArmState, RxEvidence
from realstack.hw.base import arm_registry, gripper_registry
from realstack.hw.nero import sequences
from realstack.hw.nero.rx_monitor import NERO_FEEDBACK_IDS, RxMonitor


SDK_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))  # = pyAgxArm ROBOT_JOINT_NAME["nero"]


def sdk_joint_limits_dict(limits_rad) -> dict[str, list[float]]:
    """(7,2) rad -> pyAgxArm create_agx_arm_config(joint_limits=...) 的格式 {"joint1": [lo, hi], ...} (rad)。"""
    L = np.asarray(limits_rad, dtype=np.float64)
    if L.shape != (7, 2) or not np.all(np.isfinite(L)) or np.any(L[:, 0] >= L[:, 1]):
        raise ConfigError(f"SDK joint_limits 需要 (7,2) 有限且 lo<hi 的 rad 数组, 得到 shape {L.shape}")
    return {n: [float(L[i, 0]), float(L[i, 1])] for i, n in enumerate(SDK_JOINT_NAMES)}


def _default_sdk_factory(cfg, joint_limits: dict | None = None) -> Any:
    from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config
    from realstack.hw.nero.can_detect import resolve_follower_channel
    extra = {} if joint_limits is None else {"joint_limits": joint_limits}  # 不传 = SDK 出厂预设 (同 Plan 1)
    # agx_cando 通道按枚举序, 配置值只当偏好: 扫描确认是从臂总线, 否则自动换 (2026-11-10 上机: exe 连到了主臂那根)
    lc = getattr(cfg, "leader", None)
    leader_bus = bool(lc is not None and getattr(lc, "enabled", False) and getattr(lc, "source", None) == "standalone")
    channel = resolve_follower_channel(cfg.can_interface, str(cfg.can_channel), leader_bus=leader_bus)
    acfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=getattr(NeroFW, cfg.firmware),  # SDK 参数名就叫 firmeware_version
        interface=cfg.can_interface,
        channel=channel,
        **extra,
    )
    return AgxArmFactory.create_arm(acfg)


def _step_connect(robot) -> None:
    try:
        robot.connect()
    except Exception as e:
        raise HardwareError(f"connect 失败: {e!r}") from e


FEEDBACK_STALE_S = 0.2  # 从臂关节反馈 ~200 Hz; 0.2 s 没新帧 = 掉线 (控制环 30 Hz 读, 不会误判)


@arm_registry.register("nero_sdk")
class NeroSdkArm:
    def __init__(self, cfg, sdk_factory: Callable[..., Any] | None = None,
                 clock: Clock | None = None, joint_limits_rad=None, **_):
        self.cfg = cfg
        self._factory = sdk_factory or _default_sdk_factory
        self.clock = clock or MonotonicClock()
        self.robot: Any = None
        self.effector: Any = None
        self.rx: RxMonitor | None = None  # r5: 每次连接新建, 见 _attach_rx
        # r5: hardware.rx_freshness 关 (默认) = 不取 get_context、不挂回调、read() 的 status 仍是 {} —— 与 r4 逐字相同
        # (采集 firmware_linkage 的严格只读替身也据此不受影响)。
        self.rx_enabled = bool(getattr(cfg, "rx_freshness", False))
        self._sdk_limits: dict | None = None
        # 2026-11-16 真机: 从臂 CAN 中途断开时 SDK 缓存的关节角不再更新, 旧代码照样当新鲜读数返回 (整轮 "ok" 空跑)。
        # 看 SDK 消息的 CAN 帧时间戳: 见过它前进之后, 超过 feedback_stale_s 不再前进 -> HardwareReadError (走 arm 故障计数)。
        self._fb_ts = None
        self._fb_new_at: float | None = None
        self._fb_armed = False
        self.feedback_stale_s = float(getattr(cfg, "feedback_stale_s", None) or FEEDBACK_STALE_S)
        if getattr(cfg, "sdk_joint_limits_from_safety", False):
            if joint_limits_rad is None:
                raise ConfigError("hardware.sdk_joint_limits_from_safety=true 但没有传入安全层 joint_limits "
                                  "(应由 hw.session.arm_extra_kwargs(profile) 从 safety.joint_limits_file 给)")
            self._sdk_limits = sdk_joint_limits_dict(joint_limits_rad)

    def _create(self):
        """关: factory(cfg) (与 Plan 1 一致); 开: factory(cfg, joint_limits=...) + 立即打开 SDK 钳位 (先于任何指令)。"""
        self._fb_ts, self._fb_new_at, self._fb_armed = None, None, False  # 新连接: 反馈新鲜度重新武装
        if self._sdk_limits is None:
            return self._factory(self.cfg)
        robot = self._factory(self.cfg, joint_limits=dict(self._sdk_limits))
        robot.set_joint_limits_enabled(True)
        return robot

    def _require(self):
        if self.robot is None:
            raise HardwareError("NERO 未 connect")
        return self.robot

    def _drop_rx(self) -> None:
        """停用当前监视器 (SDK 无注销接口, 回调留在链上但直接返回)。"""
        if self.rx is not None:
            self.rx.deactivate()

    def _attach_rx(self, robot, *, gripper: bool) -> None:
        """新监视器 (旧的停用)。注册失败不抛: 证据恒为 unproven, 由 reason 说明。

        SDK 按注册顺序调回调, 监视器必须排在对应解码器之后 (rx_monitor.py 文档): 臂解码器在 SDK 构造时已注册;
        夹爪解码器到 init_effector() 才注册 -> gripper=True 只能在**本 robot** 已 init_effector 之后传
        (connect 的 BRINGUP 之后 / prepare_motion), 否则夹爪证据 not_monitored。"""
        self._drop_rx()
        if not self.rx_enabled:
            return
        groups = {g: ids for g, ids in NERO_FEEDBACK_IDS.items() if gripper or g != "gripper"}
        self.rx = RxMonitor(self.clock, groups)
        self.rx.attach(robot)

    def _rx(self, group: str) -> RxEvidence:
        if not self.rx_enabled:
            return RxEvidence.missing(group, "rx_freshness_off")
        return self.rx.evidence(group) if self.rx is not None else RxEvidence.missing(group)

    def connect(self) -> None:
        try:
            robot = self._create()
        except Exception as e:
            raise HardwareError(f"创建 NERO SDK 失败: {e!r}") from e
        self.robot = robot
        self._drop_rx()  # 旧连接的证据立即作废; 新监视器等夹爪解码器注册之后再挂
        self.effector = sequences.BRINGUP_INFER.run(robot, self.cfg, self.clock)
        self._attach_rx(robot, gripper=True)  # BRINGUP 里 init_effector 之后: 回调排在臂 + 夹爪解码器之后

    def connect_readonly(self) -> None:
        """只读连接 (probe / recover 用): 只 robot.connect() + 等 1s 收首批反馈, 不 enable / 不解抱闸 / 不动臂。"""
        try:
            robot = self._create()
        except Exception as e:
            raise HardwareError(f"创建 NERO SDK 失败: {e!r}") from e
        self.robot = robot
        self._attach_rx(robot, gripper=False)  # 本 robot 未 init_effector: 只跟踪关节 / 法兰 (臂解码器构造时已注册)
        _step_connect(robot)
        self.clock.sleep_until(self.clock.now() + 1.0)

    def prepare_motion(self) -> None:
        """recover 成功 (已 enable) 后补齐运动前置: 速度 / J 模式 / 夹爪句柄 (= 旧 _recover._goto_home 开头)。"""
        robot = self._require()
        try:
            robot.set_speed_percent(self.cfg.speed_percent)
            robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.J)
            self.effector = sequences.init_effector_once(robot)   # 同一 robot 二次调用会抛, 复用已建句柄
        except Exception as e:
            raise HardwareError(f"recover 后准备运动失败: {e!r}") from e
        self._attach_rx(robot, gripper=True)  # 夹爪解码器现在才注册: 换新监视器把夹爪组也跟上 (关节证据重新起算)

    def recover(self, release_brake: bool = True) -> bool:
        return sequences.BRINGUP_RECOVER.run(self._require(), self.cfg, self.clock, release_brake)

    def release(self) -> None:
        self.robot = None  # 不 disconnect
        self.effector = None
        if self.rx is not None:
            self.rx.deactivate()

    def read(self) -> ArmState:
        robot = self._require()
        ev = self._rx("joint") if self.rx_enabled else None  # 先取证据再读值 (值只会比证据新)
        try:
            ja = robot.get_joint_angles()
        except Exception as e:
            raise HardwareReadError(f"get_joint_angles: {e!r}") from e
        if ja is None or ja.msg is None:
            raise HardwareReadError("get_joint_angles 返回 None")
        self._check_feedback_fresh(getattr(ja, "timestamp", None))
        q = [float(x) for x in ja.msg]
        if len(q) < 7:
            raise HardwareReadError(f"关节数 {len(q)} < 7")
        return ArmState(q=np.asarray(q[:7], dtype=np.float64), gripper=None, status={} if ev is None else {"rx": ev})

    def read_flange_sdk(self) -> tuple[np.ndarray, RxEvidence]:
        """SDK 固件 FK 反馈 get_flange_pose() (0x2A2/3/4) 原样 [x, y, z, roll, pitch, yaw] + 接收证据。

        **只做交叉核对** (接口规格 v1.1 §0.8): pyAgxArm 1.0.0 读侧无条件套用 "1.10 固件姿态修正" (RX / RY 取反,
        RZ 平移 pi; nero/default/driver.py:297-303), 我们的固件版本未核对, 姿态分量在上机核对前不可信。"""
        robot = self._require()
        ev = self._rx("flange")
        try:
            fp = robot.get_flange_pose()
        except Exception as e:
            raise HardwareReadError(f"get_flange_pose: {e!r}") from e
        if fp is None or fp.msg is None:
            raise HardwareReadError("get_flange_pose 返回 None")
        v = np.asarray([float(x) for x in fp.msg], dtype=np.float64)
        if v.shape != (6,) or not np.all(np.isfinite(v)):
            raise HardwareReadError(f"get_flange_pose 非法: {v!r}")
        return v, ev

    def _check_feedback_fresh(self, ts) -> None:
        """CAN 帧时间戳不前进 = 没收到新反馈。只在见过时间戳前进一次之后才判 (SDK 不给时间戳 / 启动期不误报;
        启动时一帧都没有由 connect 的 0x251-0x257 检查拦)。"""
        if ts is None:
            return
        now = self.clock.now()
        if ts != self._fb_ts:
            self._fb_armed = self._fb_ts is not None
            self._fb_ts, self._fb_new_at = ts, now
            return
        if self._fb_armed and now - self._fb_new_at > self.feedback_stale_s:
            raise HardwareReadError(f"从臂关节反馈 {now - self._fb_new_at:.2f}s 没有新 CAN 帧 "
                                    f"(> {self.feedback_stale_s}s; CAN 线 / 接头 / 从臂掉电?)")

    def move_j(self, q) -> None:
        self._require().move_j([float(x) for x in q])

    def move_js(self, q) -> None:
        self._require().move_js([float(x) for x in q])

    def move_mit(self, joint: int, p: float, v: float, kp: float, kd: float, t_ff: float) -> None:
        self._require().move_mit(joint, p, v, kp, kd, t_ff)

    def move_cpv(self, joint: int, pos: float) -> None:
        self._require().move_cpv_pos(joint, pos)

    def read_motor_torques(self) -> np.ndarray:
        robot = self._require()
        out = np.zeros(7)
        for i in range(1, 8):
            try:
                ms = robot.get_motor_states(i)
                if ms is None:  # SDK: 该关节还没收到反馈帧
                    raise HardwareReadError(f"get_motor_states({i}) returned None")
                out[i - 1] = float(ms.msg.torque)  # SDK 单位已是 N·m (pyAgxArm docstring), 无换算
            except HardwareReadError:
                raise
            except Exception as e:
                raise HardwareReadError(f"get_motor_states({i}): {e!r}") from e
        return out

    def clear_errors(self) -> None:
        self._require().clear_joint_error(255)

    def set_speed_percent(self, p: int) -> None:
        self._require().set_speed_percent(p)

    def joint_speed_limits(self) -> np.ndarray:
        """固件逐关节 max_spd (rad/s), 只发查询帧 (= apps/fw_limits.read_all 的同一读法)。读不到抛 HardwareReadError。
        streaming 的 Ruckig 平滑启动时用它定 v 上限 (D41: max_spd x speed_percent, 读不到 = VLA 不可用)。"""
        robot = self._require()
        out = np.zeros(7)
        for j in range(1, 8):
            m = None
            for _ in range(3):
                try:
                    m = robot.get_joint_angle_vel_limits(j, timeout=1.5, min_interval=0.0)
                except Exception as e:
                    raise HardwareReadError(f"get_joint_angle_vel_limits({j}): {e!r}") from e
                if m is not None:
                    break
            if m is None:
                raise HardwareReadError(f"j{j} 固件限位读不到 (无应答)")
            v = float(m.msg.max_joint_spd)
            if not (np.isfinite(v) and v > 0):
                raise HardwareReadError(f"j{j} 固件 max_spd 非法: {v!r}")
            out[j - 1] = v
        return out


@gripper_registry.register("nero_sdk")
class NeroSdkGripper:
    def __init__(self, arm: NeroSdkArm, force_n: float | None = None, cfg=None, **_):
        self.arm = arm
        self.force_n = force_n if force_n is not None else getattr(cfg, "gripper_force_n", 5.0)
        # r5: 最近一次成功读数的 {width_m, force_n, mode, rx}; force 只作诊断 (不据此判抓取, 阈值未经现场验证)
        self.last_status: dict | None = None

    def _eff(self):
        if self.arm.effector is None:
            raise HardwareError("夹爪 effector 未初始化")
        return self.arm.effector

    def read(self) -> float:
        eff = self._eff()
        ev = self.arm._rx("gripper") if hasattr(self.arm, "_rx") else RxEvidence.missing("gripper")
        try:
            gs = eff.get_gripper_status()
        except Exception as e:
            raise HardwareReadError(f"get_gripper_status: {e!r}") from e
        if gs is None or gs.msg is None:
            raise HardwareReadError("get_gripper_status 返回 None")
        # 0x2A8 解析: width 模式 value 单位 m, angle 模式单位是度 (agx_gripper/default/parser.py)。只接受 width。
        # 真 SDK 总会给 mode; 测试替身没有 mode 时按未知记录 (mode=None), 不臆测。
        mode = getattr(gs.msg, "mode", None)
        if mode is not None and mode != "width":
            raise HardwareReadError(f"夹爪 mode={mode!r}: 只接受 width (m), angle 模式单位是度, 不当米用")
        width = float(gs.msg.value)
        force = getattr(gs.msg, "force", None)
        self.last_status = {"width_m": width, "force_n": None if force is None else float(force),
                            "mode": mode, "rx": ev}
        self._watch_fault(gs.msg)
        return width

    _GRIP_FAULTS = ("driver_error_status", "motor_overheating", "driver_overheating", "driver_overcurrent")

    def _watch_fault(self, msg) -> None:
        """驱动过热自锁后夹爪静默不动 (读数冻住, 命令照发), 每次进入故障打印一次提示, 不改控制。"""
        f = getattr(msg, "foc_status", None)
        bad = [] if f is None else [k for k in self._GRIP_FAULTS if getattr(f, k, False)]
        was = getattr(self, "_fault_seen", False)
        if bad and not was:
            print(f"[realstack] !!! 从臂夹爪驱动报错 {bad}: 夹爪现在不会动 (读数冻住)。按 h 停 -> 结束后让它凉 10 分钟 -> "
                  "python -m realstack gripper reset", flush=True)
        self._fault_seen = bool(bad)

    def write(self, width_m: float, force_n: float | None = None) -> None:
        f = self.force_n if force_n is None else force_n
        self._eff().move_gripper_m(value=max(0.0, float(width_m)), force=f)

    def health(self) -> dict | None:
        """驱动状态 (电机过热后驱动自锁 disable, 下发命令不动也不报错)。读不到 -> None。"""
        try:
            gs = self._eff().get_gripper_status()
        except Exception:
            return None
        if gs is None or gs.msg is None:
            return None
        f = gs.msg.foc_status
        keys = ("driver_enable_status", "driver_error_status", "motor_overheating", "driver_overheating",
                "driver_overcurrent", "voltage_too_low", "sensor_status")
        out = {k: bool(getattr(f, k, False)) for k in keys}
        out["width_mm"] = round(1000.0 * float(gs.msg.value), 1)
        return out

    def reset(self) -> bool:
        """清夹爪驱动报错 (SDK reset_gripper)。不发开合命令; 之后第一次 write 会重新使能。"""
        return bool(self._eff().reset_gripper())

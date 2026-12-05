"""Profile 配置模式 (类型化, 拼错键即报错)。

对标: LeRobot draccus configs (dataclass 配置) / Hydra structured configs。
差异: 用 pydantic v2 + extra="forbid" (拼错键直接报错, 且已装); 不做 CLI 解析, 覆盖由 loader 的点路径完成。
"""
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from realstack.core.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraCfg(_Base):
    name: str
    index: int | None = None
    width: int = 640
    height: int = 480
    fps: int = 30
    backend: Literal["auto", "dshow", "v4l2"] = "auto"


class LeaderCfg(_Base):
    """主臂读取 (CAN 被动嗅探)。source: sdk_bus = 复用 SDK 已开的总线 (主从共总线);
    standalone = 主臂自己的总线 (自开 USB-CAN)。can_interface / can_channel: 只给 standalone, None = 沿用
    hardware.can_interface / can_channel (纯只读采集无 SDK 时可同一设备)。

    上机实测 (2026-11-10, NERO 固件 >= V1.12): 主臂 leader 模式发的 0x155-0x159 本身就是关节/夹爪**控制帧**,
    共总线时从臂直接执行; 从臂侧 0x470 "关联动" 无效 (V112+ 只剩 leader/follower 两种模式)。所以
    **软件遥操 / DAgger 必须主臂单独一个 USB-CAN** (source=standalone + 不同 can_channel), 两条总线不相连 —
    同 GrahamZen/lerobot_robot_nero_dual 与 piper 双适配器方案 (PC 读主臂 -> PC 给从臂下指令)。"""
    enabled: bool = False
    stale_s: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    source: Literal["sdk_bus", "standalone"] = "sdk_bus"
    can_interface: str | None = None
    can_channel: str | None = None

    @field_validator("can_channel", mode="before")
    @classmethod
    def _channel_str(cls, v):  # --set leader.can_channel=1 经 yaml 解析成 int
        return str(v) if isinstance(v, int) and not isinstance(v, bool) else v


class DepthCfg(_Base):
    """Orbbec 深度 (+ 内参) 采集 (2026-11-11 加, 默认关; 设计见 docs/orbbec_depth_design.md)。

    enabled=false (默认) = 旧行为逐字节相同: 不 import pyorbbecsdk, 不建深度共享内存, 不写深度文件。
    enabled=true: cameras 里列出的相机改由 OrbbecSDK v1 (pyorbbecsdk 1.x, 只在 orbbec_v1 conda 环境) 出
    彩色 + 深度 —— DaBai DCW 的彩色同一时刻只能一个消费者, 所以这几路 **OpenCV 不再打开**,
    按序列号 (serials) 找设备, 不按 OpenCV index; 没列出的相机照旧 OpenCV DSHOW。
    align: none (默认) = 不让 SDK 对齐, 发布深度传感器原始帧 (meta depth_aligned_to=depth, 带 depth_K /
    T_color_depth); hw = 硬件 D2C, DCW 只支持 16:9 彩色 (640x360), 4:3 彩色 open 即报错; sw = 软件 D2C (未上机验证)。
    depth_width/height/fps: 深度 profile (None = 640x480 / 30 fps; 格式依次试 Y11/Y12/Y16, DCW 没有 Y16; 深度是
    独立流, 永不阻塞 RGB)。max_age_s: 录制时深度比"现在"旧超过此值就不写 (深度流卡住的保护)。
    frame_sync: pipeline.enable_frame_sync() —— 可能把彩色拖到深度帧率, 默认关, 上机实测再定。"""
    enabled: bool = False
    cameras: list[str] = ["high"]
    serials: dict[str, str] = {}
    align: Literal["none", "hw", "sw"] = "none"
    depth_width: int | None = Field(default=None, ge=1)
    depth_height: int | None = Field(default=None, ge=1)
    depth_fps: int | None = Field(default=None, ge=1, le=120)
    frame_sync: bool = False
    max_age_s: float = Field(default=0.3, gt=0, allow_inf_nan=False)

    @field_validator("serials", mode="before")
    @classmethod
    def _serial_str(cls, v):  # --set hardware.depth.serials.high=123 经 yaml 解析成 int
        return {k: str(s) for k, s in v.items()} if isinstance(v, dict) else v


class HardwareCfg(_Base):
    arm: str = "nero_sdk"
    can_interface: str = "agx_cando"
    # agx_cando (Windows): 数字只是偏好, 连接前总会扫描确认是从臂总线, 不是就自动换并告警 (通道号按枚举序, 重插会换);
    # "auto" = 直接扫描。socketcan 必须显式给 (can0)。见 hw/nero/can_detect.py (2026-11-10 上机加)
    can_channel: str = "0"
    firmware: str = "V112"

    @field_validator("can_channel", mode="before")
    @classmethod
    def _channel_str(cls, v):  # --set hardware.can_channel=1 经 yaml 解析成 int
        return str(v) if isinstance(v, int) and not isinstance(v, bool) else v
    speed_percent: int = 30
    # home / recover 命令回 SAFE_HOME 用的速度; None = speed_percent 的一半 (11-11 czj: 慢一半; home 默认 profile
    # collect_software_fast 是 100% -> 50%); 跑完恢复 speed_percent。run 启动回起步位不用它。
    home_speed_percent: int | None = Field(default=None, ge=1, le=100)
    # run 启动回起步位: send_only = 旧 env.reset (按 speed_percent 发 cpv 不等, ref parity); wait = 按 home_speed 发并等到位
    # 再进控制环。11-19 上机: b3_dagger speed_percent=100 + send_only -> 从臂全速冲回 home, 半路控制环开拍 (HOLD 就地刹停 /
    # 流式接管) 把它急停 -> 很响的一下。
    startup_home: Literal["send_only", "wait"] = "send_only"

    @property
    def home_speed(self) -> int:
        return self.home_speed_percent if self.home_speed_percent is not None else max(1, self.speed_percent // 2)
    gripper_force_n: float = 5.0
    cameras: list[CameraCfg]
    # 相机来源 (2026-11-11 加常驻相机服务 `python -m realstack cam-service`, 见 hw/cameras/factory.py):
    #   auto (默认) = 有活服务 (每个相机的共享内存段在 + 心跳 < 1 s) 就从服务取帧, 没有就直连 (= 旧行为);
    #   direct = 强制直连 opencv (服务开着时会打不开: Windows DirectShow 独占); service = 强制走服务 (没服务 -> open 报错)。
    camera_source: Literal["auto", "direct", "service"] = "auto"
    cam_mapping_file: Path | None = None
    camera_latency_file: Path | None = None
    leader: LeaderCfg = LeaderCfg()
    # true: 把 safety.joint_limits_file 的同一组限位 (rad) 在 SDK create 时传给 pyAgxArm (joint_limits=) 并
    #   set_joint_limits_enabled(True), 让 SDK 自带钳位与安全层一致。默认关 (SDK 出厂: 钳位关, 只夹 ±2π)。
    #   开之前 joint_limits_file 必须包含 SAFE_HOME, 见 realstack/docs/TUNING_ON_ROBOT.md "关节限位"。
    sdk_joint_limits_from_safety: bool = False
    # true: SensorHub 按 NERO SDK 反馈帧的接收证据定臂样本 (r5, 2026-11-13; perception/hub.py, hw/nero/rx_monitor.py):
    #   只有关节四组帧真的又收到了才算新样本 (seq+1), 重复读同一份缓存 / 证据不足不再冒充新样本; t_capture =
    #   四组里最旧那组被 SDK 解析的主机时刻。默认关 = 旧行为 (采集 / 推理逐字不变); RPent agent 路径应打开。
    #   上机验证 (回调帧率 / 排队延迟 / CPU) 后再考虑改默认。
    rx_freshness: bool = False
    # Orbbec 深度 (默认关 = 旧行为)。见 DepthCfg / docs/orbbec_depth_design.md
    depth: DepthCfg = DepthCfg()

    @model_validator(mode="after")
    def _check_depth(self):
        d = self.depth
        if not d.enabled:
            return self
        names = [cc.name for cc in self.cameras]
        bad = [n for n in d.cameras if n not in names]
        if bad or not d.cameras:
            raise ConfigError(f"hardware.depth.cameras {d.cameras} 须是 hardware.cameras 里的相机名 {names} (且非空)")
        miss = [n for n in d.cameras if not d.serials.get(n)]
        if miss:
            raise ConfigError(f"hardware.depth.enabled=true 但 {miss} 没给序列号 (hardware.depth.serials.<名>=...): "
                              "深度相机按序列号找设备, 不按 OpenCV index")
        if len(set(d.serials[n] for n in d.cameras)) != len(d.cameras):
            raise ConfigError(f"hardware.depth.serials 有重复: {d.serials}")
        return self

    def depth_enabled_for(self, name: str) -> bool:
        """该相机是否走 Orbbec SDK (彩色 + 深度)。depth.enabled=false 时恒 False (= 旧行为)。"""
        return bool(self.depth.enabled and name in self.depth.cameras)


TUNING_DOC = "realstack/docs/TUNING_ON_ROBOT.md"
MIT_KP_RANGE = (0.0, 500.0)   # SDK move_mit 限制 (pyAgxArm nero driver); 我们另拒 kp == 0 (见 check_mit_gains)
MIT_KD_RANGE = (0.0, 5.0)     # SDK 允许 [-5, 5]; 我们故意更严: 负阻尼 = 往系统里注入能量
RATE_HZ_MAX = 500.0           # 流式后端发送频率上限 (CAN 1 Mbps; MIT 每步 7 帧)
STALE_S_DEFAULT = 0.35        # 同步 chunk 边界实测卡 200-250 ms, 0.2 会每个 chunk 都误报
MIT_T_FF_MAX = (24.0, 24.0, 16.0, 16.0, 8.0, 8.0, 8.0)  # N·m, j1-2 / j3-4 / j5-7


def _need(val, what: str):
    if val is None:
        raise ConfigError(f"{what} 未设置: 需要上机标定, 见 {TUNING_DOC}")
    return val


def check_rate_hz(rate_hz, backend: str) -> float:
    r = float(_need(rate_hz, f"control 后端 {backend} 的 rate_hz"))
    if not (0 < r <= RATE_HZ_MAX):  # NaN / inf 也在这里被拒
        raise ConfigError(f"{backend}.rate_hz 必须在 (0, {RATE_HZ_MAX:g}] 内, 得到 {r}")
    return r


def check_stale_s(stale_s, dt_control: float) -> float:
    s = float(stale_s)
    if not s > dt_control:
        raise ConfigError(f"stale_s={s} 必须大于控制周期 {dt_control:.4f}s, 否则每拍都判陈旧")
    return s


def check_mit_gains(kp, kd, t_ff) -> tuple[list[float], list[float], list[float]]:
    """kp/kd 必填 (无默认值, 见 TUNING_DOC); 长度 7; 超 SDK 范围 -> ConfigError。"""
    out = []
    for name, v, lim in (("kp", kp, MIT_KP_RANGE), ("kd", kd, MIT_KD_RANGE)):
        v = [float(x) for x in _need(v, f"mit.{name}")]
        if len(v) != 7:
            raise ConfigError(f"mit.{name} 需要 7 个值, 得到 {len(v)}")
        bad = [x for x in v if not (lim[0] <= x <= lim[1])]
        if name == "kp":
            bad += [x for x in v if x == 0.0]  # kp=0: 关节无位置刚度, 臂会软瘫
        if bad:
            allowed = "(0, 500]" if name == "kp" else "[0, 5]"
            raise ConfigError(f"mit.{name} 超出允许范围 {allowed} (比 SDK 更严: kp=0 软瘫 / kd<0 注入能量): {bad}")
        out.append(v)
    tf = [0.0] * 7 if t_ff is None else [float(x) for x in t_ff]
    if len(tf) != 7:
        raise ConfigError(f"mit.t_ff 需要 7 个值, 得到 {len(tf)}")
    bad = [(j + 1, x) for j, x in enumerate(tf) if not abs(x) <= MIT_T_FF_MAX[j]]  # NaN 也拒
    if bad:
        raise ConfigError(f"mit.t_ff 超出 SDK 逐关节范围 ±{list(MIT_T_FF_MAX)}: (joint, value)={bad}")
    out.append(tf)
    return out[0], out[1], out[2]


class SmoothingCfg(_Base):
    """streaming_js 的 Ruckig 在线平滑 (control/online_ruckig.py, D42 / D43 / D45)。
    默认关: 采集 (collect_software_fast) 必须保持关 —— 开了会改变从臂实测轨迹 = 改训练数据分布; 只在 VLA 推理
    profile 打开, 且运行时只对策略驱动的拍生效 (遥操 / 接管不平滑)。v 上限 = 固件 max_spd x hardware.speed_percent
    (启动时只读读入); accel / jerk 只是可配置初值, 上机再调 (D45)。"""
    enabled: bool = False
    accel_rad_s2: float = 20.0
    jerk_rad_s3: float = 800.0

    @model_validator(mode="after")
    def _check(self):
        for k in ("accel_rad_s2", "jerk_rad_s3"):
            v = getattr(self, k)
            if not (math.isfinite(v) and v > 0):
                raise ConfigError(f"control.streaming.smoothing.{k} 必须为有限正数, 得到 {v}")
        return self


class StreamingCfg(_Base):
    rate_hz: float | None = None  # 无默认值: 选 streaming_js 必须给 (上机标定)
    stale_s: float = STALE_S_DEFAULT
    # 重力下垂补偿系数文件 (control/sag.py, 如 ../calib/streaming_sag.yaml); None = 不补 (默认, 采集必须保持 None:
    # 开了会改变从臂实测轨迹 = 改训练数据分布)。2026-11-11 加: streaming 下 j2/j4 稳态下垂吃掉模型的小幅抬升。
    sag_comp_file: Path | None = None
    smoothing: SmoothingCfg = SmoothingCfg()


class MitCfg(_Base):
    rate_hz: float | None = None  # 以下 rate_hz/kp/kd 无默认值: 选 mit 必须给 (上机标定)
    kp: list[float] | None = None
    kd: list[float] | None = None
    t_ff: list[float] | None = None
    stale_s: float = STALE_S_DEFAULT


class ControlCfg(_Base):
    hz: float = 30.0
    horizon: int
    backend: str = "movej"
    max_steps: int | None = None
    streaming: StreamingCfg = StreamingCfg()
    mit: MitCfg = MitCfg()

    @model_validator(mode="after")
    def _check_backend_params(self):
        # ConfigError 不是 ValueError, pydantic 不包装, 直接抛出 (加载即失败)
        if self.backend == "streaming_js":
            check_rate_hz(self.streaming.rate_hz, "streaming_js")
            check_stale_s(self.streaming.stale_s, 1.0 / self.hz)
        elif self.backend == "mit":
            check_rate_hz(self.mit.rate_hz, "mit")
            check_stale_s(self.mit.stale_s, 1.0 / self.hz)
            check_mit_gains(self.mit.kp, self.mit.kd, self.mit.t_ff)
        return self


class TorqueCfg(_Base):
    """力矩监测 (默认关)。阈值需上机标定, 不给默认值 (realstack/docs/TUNING_ON_ROBOT.md)。"""
    enabled: bool = False
    every_n: int = 3  # 每 n 拍读一次 get_motor_states (7 次 SDK 调用)
    mode: Literal["log", "hold"] = "log"
    thresholds_nm: list[float] | None = None  # (7,) N·m, 按 |tau| 比较

    @model_validator(mode="after")
    def _check(self):
        if not self.enabled:
            return self
        if self.thresholds_nm is None:
            raise ConfigError("safety.torque.enabled=true 但未给 thresholds_nm (需上机标定, "
                              "见 realstack/docs/TUNING_ON_ROBOT.md)")
        if len(self.thresholds_nm) != 7 or any(not (t > 0) for t in self.thresholds_nm):
            raise ConfigError(f"safety.torque.thresholds_nm 必须是 7 个正数 (N·m), 得到 {self.thresholds_nm}")
        if self.every_n < 1:
            raise ConfigError(f"safety.torque.enabled=true 时 every_n 必须 >= 1, 得到 {self.every_n}")
        return self


class SafetyCfg(_Base):
    # 4.18879... = 8 deg/帧 x 30 Hz; 名义 dt 下每拍上限 = 8 deg
    max_joint_speed_rad_s: float = 4.1887902047863905
    rate_dt: Literal["nominal", "measured"] = "nominal"
    fault_hold_after: int = 3
    # 相机断帧连续 fault_hold_after 拍 -> HOLD (默认)。false = 只记 fault 事件不 HOLD —— 只给不看图的回放 / 冒烟测试用
    # (replay_episode / scripted_motion: 命令是预录轨迹, 图只进录像)。跑 VLA 绝不能关 (模型拿陈旧图会照旧出动作)。
    camera_fault_hold: bool = True
    # 臂/夹爪写连续失败这么多次 -> FAULT + 停控制循环 (USB-CAN 掉线不会自愈); None = 旧行为 (只 HOLD, 循环空转)
    write_fault_stop_after: int | None = Field(default=None, ge=1)
    watchdog_timeout_s: float = 1.0
    joint_limits_file: Path
    gripper_limits_m: tuple[float, float] = (0.0, 0.1)
    torque: TorqueCfg = TorqueCfg()


class ShaperParams(_Base):
    """各内置 shaper 的构造参数 (键 = 构造函数参数名, SI 单位); 例外: hover_force_close.descend_target
    给 deg/mm 8 维列表, 构造时换 SI。只在 policy.shapers 列出该 shaper 时生效。"""
    latch: dict = {}
    hover_force_close: dict = {}
    intervention_bias: dict = {}


class ExecutorCfg(_Base):
    """执行器参数 (Plan 2a T3-T5)。只在 policy.executor 选中对应执行器时生效; sync 不读任何一项。"""
    prefetch_lead: int = 6                # prefetch: 块尾剩这么多步时提前请求 (= 旧 AsyncPrefetchBroker 默认)
    blend_steps: int = 4                  # blend (Task 4): 交接后线性加权的拍数; 0 = 对齐 + 硬切
    blend_gripper: bool = False           # blend: 夹爪维也混合 (默认否: 二指夹爪开/合两态, 直接取新块)
    blend_lead: int = 3                   # blend: 剩余步 <= lead 时发下一请求 (P2-R4: 不复用 prefetch_lead=6,
                                          #   否则 H=8 下块一到就重请求, 交接窗口永久重叠成滞后低通; 3 ≈ 实测延迟 2-3 拍)
    rtc_delay_steps: int | None = None    # rtc (Task 5): 预计推理延迟拍数; None = 最近 5 块 (到达拍-请求拍) 中位数; 截到 [1, H//2]
    rtc_lead: int = 6                     # rtc: 剩余步 <= lead 时发下一请求 (同 prefetch/blend 触发式)
    rtc_prefix_atol: float = 1e-3         # rtc: 新块已执行区与承诺前缀的容差 (线上单位 deg/mm), 超出 emit rtc_prefix_mismatch
                                          #   (对软 guidance inpainting 大概率太紧, 上机须调, 见 T8 TUNING)
    infer_timeout_s: float = 2.0          # 非 sync 执行器: 后台在途请求超时 (ThreadDispatcher)
    first_infer_timeout_s: float = 30.0   # 非 sync: 启动/reset 后首个请求超时 (server 每换端口首推 ~21 s JIT)


class PolicyCfg(_Base):
    host: str = "127.0.0.1"
    port: int
    contract: str
    prompt: str = "pick the pink sponge and place it in the blue bucket"
    executor: str = "sync"
    expect_action_dim: int = 8
    shapers: list[str] = []
    shaper_params: ShaperParams = ShaperParams()
    executor_params: ExecutorCfg = ExecutorCfg()  # executor: "sync" | "prefetch" | "blend" | "rtc"
    allowed_conditioning: list[str] = []  # 契约声明支持的 InferRequest.conditioning 键 (rtc 需 3 个); 默认空
    # 策略动作播放频率 (= 训练数据集 fps)。None = control.hz (一拍一步, 旧行为)。< control.hz 时控制环更快
    # (DAgger 接管段跟手), 策略步按 action_hz 的墙钟节拍前进, 步间关节目标线性插值 (policy/rate.py)。
    action_hz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # 客户端先把图像 resize_with_pad 到 N x N 再发 (None = 发原图, 旧行为)。只给 agilex_b8 契约。
    # 2026-11-11: server 走 frp 远程 (A800) 时每请求 2 张 480x640 原图 ~1.8 MB 是延迟大头; server 端
    # ResizeImages(224) 用的就是 openpi_client.image_tools.resize_with_pad 且对 224 输入是恒等 -> 客户端预缩
    # 到 224 时模型输入逐字节相同 (A800 实测), 上传量 /6。换 server / 训练分辨率前必须重验。
    image_resize: int | None = Field(default=None, ge=16, le=4096)


class LoggingCfg(_Base):
    root: Path = REPO_ROOT / "runs"
    video: bool = True
    live_viz: bool = False


def _basic_keymap() -> dict:
    """默认键位 (czj 2026-11-09 定: 平时只需要停/恢复, DAgger 再加接管/交还)。"""
    return {
        "h": ("hold", {}), "g": ("resume", {}), "x": ("clear", {}),
        "t": ("takeover", {}), "b": ("handback", {}),  # Plan 3 T5: 人工接管 / 交还策略 (Arbiter.on_intervention)
        "a": ("align", {}),  # 11-19 主臂镜像: 未接管时让主臂重新自动对到从臂姿态 (没开镜像 = 无效键)
        "z": ("discard_last", {}),  # 11-22 DAgger: 撤销最近一段接管 (只记事件, 导出时丢; 接管中按 = 丢当前段)
    }


def _diagnostic_keymap() -> dict:
    """诊断键位 = 默认 + 旧 client_b 抓取干预键 (强制开合夹爪 / j7 j4 j2 偏置), 只在 preset=diagnostic 时出现
    (bench_ref_diag); 需要 intervention_bias shaper 才生效。用途: 诊断 (如手动拧回 j7 看能否抓到), 不用于采数据。"""
    b = lambda a, s: ("bias", {"axis": a, "sign": s})  # noqa: E731
    return {
        **_basic_keymap(),
        "c": ("force_close", {}), "o": ("force_open", {}),
        "j": b("j7", -1), "k": b("j7", 1), "u": b("j4", -1), "i": b("j4", 1), "n": b("j2", -1), "m": b("j2", 1),
        "r": ("reset_bias", {}),
    }


class InterventionCfg(_Base):
    """键盘干预。preset: basic (默认: h 停 / g 恢复 / x 清故障 / t 接管 / b 交还 / a 主臂对齐) | diagnostic (再加 c/o/j/k/u/i/n/m/r
    诊断键)。显式给 keymap 时以 keymap 为准 (preset 只决定未给 keymap 时的默认)。"""
    enabled: bool = False
    preset: Literal["basic", "diagnostic"] = "basic"
    keymap: dict[str, tuple[str, dict]] | None = None

    @model_validator(mode="after")
    def _fill_keymap(self):
        if self.keymap is None:
            self.keymap = _diagnostic_keymap() if self.preset == "diagnostic" else _basic_keymap()
        return self


class LeaderMirrorCfg(_Base):
    """主臂镜像 (DAgger 方案 A ①, 2026-11-19, 默认关; hw/nero/leader_mirror.py + policy/leader_mirror.py)。
    策略执行时主臂受控跟随从臂 (move_j @ track_hz, speed_percent 限速), 按 t 时从臂停住、主臂收敛后切回零力拖动再交给人;
    按 b 后主臂恢复跟随。需要 hardware.leader.source=standalone (主臂单独 USB-CAN)。切换耗时等参数先用
    realstack leader-probe 上机实测再调。"""
    enabled: bool = False
    speed_percent: int = Field(default=30, ge=1, le=50)   # 11-19 上机: 10% 跟不上从臂 (从臂也是 30%), 30% 稳, 收敛 0.2-0.3 s
    track_hz: float = Field(default=30.0, gt=0, le=100, allow_inf_nan=False)
    converge_tol_deg: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    converge_timeout_s: float = Field(default=8.0, gt=0, allow_inf_nan=False)
    switch_timeout_s: float = Field(default=6.0, gt=0, allow_inf_nan=False)
    enable_timeout_s: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    # 主臂受控时固件额外的关节上限 (deg, 键 j1..j7)。11-19 leader-probe 实测: 主臂受控 move_j 停在 j4=123.00 / j7=90.00
    # (从臂 SAFE_HOME 125.7 / 95.9 在外)。跟随 / 收敛目标先裁到这里, 收敛误差也对裁剪后目标算 (否则每次接管白等超时)。
    grip_force_n: float = Field(default=1.0, gt=0, le=5, allow_inf_nan=False)       # 主臂扳机受控力 (11-19 实测 1 N 够)
    converge_tol_grip_mm: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    # 11-22 czj (DAgger): 主臂扳机跟随 + 接管夹爪对齐的参考。command = 从臂最后下发的夹爪目标 (夹着东西时模型给 ~7 mm,
    #   接管后扳机停在 7 mm, 人不用捏就保持夹紧, 交接那一刻命令也不跳); reading = 从臂实测 (旧行为: 夹着充电头扳机停在
    #   ~19 mm, 接管后命令只比读数窄 2 mm -> 标签夹不紧, 实测 dag_s1_04 4 段对准全是这样)。没下发过目标时退回实测。
    grip_ref: Literal["command", "reading"] = "command"
    # 11-21: 补全七个关节 (11-19 leader-probe 实测主臂固件限位), 并加下限。之前只裁 j4/j7 上限, 主臂 j2 跟到 -100.7 (限位 ±100);
    #   主臂停在自己限位外时固件拒绝 set_leader_mode, 断电重启也切不回零力拖动 (doctor --fix-leader 会先收回限位内)。
    leader_max_deg: dict[str, float] = Field(default_factory=lambda: {
        "j1": 155.0, "j2": 100.0, "j3": 158.0, "j4": 123.0, "j5": 158.0, "j6": 55.0, "j7": 90.0})
    leader_min_deg: dict[str, float] = Field(default_factory=lambda: {
        "j1": -155.0, "j2": -100.0, "j3": -158.0, "j4": -58.0, "j5": -158.0, "j6": -42.0, "j7": -90.0})
    leader_limit_margin_deg: float = Field(default=0.5, ge=0, le=5, allow_inf_nan=False)  # 裁到限位内这么多, 别贴边


class TeleopCfg(_Base):
    """软件遥操接管 (Plan 3 T5, 默认关)。blend_s: 接管/交还的混合过渡时长 (0 = 硬切, 仍过安全链限速);
    align_tol_deg: 接管前主从臂最大关节差上限 (超限拒绝切换, emit teleop_misaligned)。需上机标定混合时长。
    align_tol_gripper_mm: 接管 / resume 重入前主从夹爪差上限 (ruling P3-R2, 防夹爪跳变)。
    leader_gripper_scale: 主臂夹爪读数 × 此系数 = 从臂夹爪目标 (主臂约 0–100 mm, 从臂开口约 76 mm);
      默认 1.0 = 不换算, **必须上机实测** (固件联动下主臂扳机全开时 从臂开口 / 主臂读数), 见 TUNING_ON_ROBOT。
    pending_ttl_s: HOLD 中排队的切换超过此时长未执行 -> 丢弃 (source_switch_expired)。"""
    enabled: bool = False
    blend_s: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    align_tol_deg: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    align_tol_gripper_mm: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    leader_gripper_scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    pending_ttl_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    # 共总线 (leader.source=sdk_bus) 下主臂控制帧直达从臂, 软件转发会与之抢控制 -> 默认拒绝 (见 LeaderCfg)。
    # 只给假硬件测试 / 排障用。
    allow_shared_bus: bool = False
    # 软件遥操采集启动前主从未对齐 -> 从臂先**慢速**移到主臂姿态 (= lerobot_robot_nero_dual 连接时从臂以低 speed_percent
    # 移到主臂当前姿态), 再做对齐检查。操作员须在此期间保持主臂不动。差距 > approach_max_deg 不自动移 (拒绝, 人工摆)。
    approach_on_start: bool = True
    approach_speed_percent: int = Field(default=15, ge=1, le=50)
    approach_max_deg: float = Field(default=45.0, gt=0, le=360, allow_inf_nan=False)
    approach_timeout_s: float = Field(default=20.0, gt=0, allow_inf_nan=False)
    leader_mirror: LeaderMirrorCfg = LeaderMirrorCfg()


class CollectCfg(_Base):
    """采集 (Plan 3 T6, `realstack collect`)。mode: firmware_linkage = 固件主从联动, 软件只读 (不 enable, 不改联动,
    不下发); software_teleop = BRINGUP_INFER (关联动) 后主臂读数经 TeleopSource -> 安全链 -> 运控后端转发。
    writer: writer_registry 名 ("lerobot16" / "agilex_raw8")。dataset_dir 相对路径按仓库根解析 (--dataset-dir 可覆盖)。
    start_index / grip_open_mm / grip_closed_mm 只给 agilex_raw8 (None = 接着已有 episode / 不归一化)。"""
    mode: Literal["firmware_linkage", "software_teleop"] = "firmware_linkage"
    writer: str = "lerobot16"
    dataset_dir: Path
    task: str
    start_index: int | None = None
    grip_open_mm: float | None = None
    grip_closed_mm: float | None = None
    # firmware_linkage 开录前检查固件联动是否真开着: 连续 15 帧 max|主-从| 关节差都 > 此值 -> 拒绝开录 (T6 fix)
    linkage_check_tol_deg: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    # firmware_linkage 录制中持续监视 (T6 fix round 2): 连续 linkage_watch_frames 帧 max|主-从| > linkage_watch_tol_deg
    # -> 这些帧跳过 "linkage_diverged" + 首次告警 + 自动暂停 (联动关着但开录时主从恰好对齐的情况)
    linkage_watch_tol_deg: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    linkage_watch_frames: int = Field(default=15, ge=1)
    # 数据集帧率 (EpisodeRecorder 节拍 + writer fps)。None = 沿用 control.hz (旧行为)。与控制环解耦:
    # software_teleop 快速跟手时控制环 100 Hz, 数据仍按训练用的 30 fps 录 (2026-11-10 上机加)。
    fps: int | None = Field(default=None, ge=1, le=120)


def decoupled_action_hz(profile) -> float | None:
    """policy.action_hz 与 control.hz 解耦时返回 action_hz; 未给或相等 -> None (一拍一步, 旧行为原样)。"""
    a = profile.policy.action_hz
    if a is None or abs(float(a) - float(profile.control.hz)) <= 1e-9 * float(profile.control.hz):
        return None
    return float(a)


class Profile(_Base):
    name: str
    hardware: HardwareCfg
    control: ControlCfg
    safety: SafetyCfg
    policy: PolicyCfg
    logging: LoggingCfg = LoggingCfg()
    intervention: InterventionCfg = InterventionCfg()
    teleop: TeleopCfg = TeleopCfg()
    safe_home_file: Path
    collect: CollectCfg | None = None  # Plan 3 T6: 只有采集 profile 给

    @model_validator(mode="after")
    def _action_hz_not_above_control(self):
        a = self.policy.action_hz
        if a is not None and a > self.control.hz * (1 + 1e-9):  # 控制环比动作慢 = 要跳步, 不支持
            raise ConfigError(f"policy.action_hz={a} 不能大于 control.hz={self.control.hz} (控制环每拍最多前进一个策略步)")
        return self

    @model_validator(mode="after")
    def _teleop_needs_own_bus(self):
        """软件遥操 (teleop.enabled 或 collect.mode=software_teleop) 要求主臂单独总线 (上机实测, 见 LeaderCfg)。"""
        soft = self.teleop.enabled or (self.collect is not None and self.collect.mode == "software_teleop")
        ld = self.hardware.leader
        if soft and ld.enabled and not self.teleop.allow_shared_bus:
            if ld.source != "standalone":
                raise ValueError(
                    "软件遥操 / DAgger 需要主臂单独一个 USB-CAN: hardware.leader.source=standalone + "
                    "hardware.leader.can_channel=<主臂适配器>。共总线时主臂的 0x155-0x159 控制帧直达从臂, "
                    "与软件下发抢控制 (2026-11-10 上机实测, 从臂侧关联动无效)。")
            lch = ld.can_channel or self.hardware.can_channel
            same = ((ld.can_interface or self.hardware.can_interface) == self.hardware.can_interface
                    and lch == self.hardware.can_channel and lch != "auto")  # auto: 扫描保证主臂那根无从臂反馈
            if same:
                raise ValueError(
                    f"hardware.leader.can_channel 必须与从臂 hardware.can_channel={self.hardware.can_channel!r} "
                    "不同 (主臂单独一个 USB-CAN)")
        return self

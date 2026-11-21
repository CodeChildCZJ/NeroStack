"""跨层数据契约 (不可变, 构造时校验)。

对标: ros2 sensor_msgs JointState / Image 的 stamped header (t_capture, seq); openpi 的 obs/action dict 契约。
差异: frozen dataclass + __post_init__ 校验, 违约抛 ContractError; 数组构造时拷贝并只读; SI 单位 (rad, m)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Generic, TypeVar

import numpy as np

from .errors import ContractError

T = TypeVar("T")


def _arr(obj, name: str, arr, dtype, ndim: int | None = None, shape=None, finite: bool = True):
    a = np.array(arr, dtype=dtype)  # 拷贝
    if ndim is not None and a.ndim != ndim:
        raise ContractError(f"{type(obj).__name__}.{name}: expected ndim {ndim}, got {a.shape}")
    if shape is not None and a.shape != shape:
        raise ContractError(f"{type(obj).__name__}.{name}: expected shape {shape}, got {a.shape}")
    if finite and not np.all(np.isfinite(a)):
        raise ContractError(f"{type(obj).__name__}.{name}: non-finite values")
    a.flags.writeable = False
    object.__setattr__(obj, name, a)


def _opt_finite(obj, name: str, v):
    if v is not None and not np.isfinite(v):
        raise ContractError(f"{type(obj).__name__}.{name}: non-finite {v}")


@dataclass(frozen=True)
class Stamped(Generic[T]):
    value: T
    t_capture: float
    t_receive: float
    seq: int

    def __post_init__(self):
        for n in ("t_capture", "t_receive"):
            if not np.isfinite(getattr(self, n)):
                raise ContractError(f"Stamped.{n}: non-finite")


@dataclass(frozen=True)
class ArmState:
    q: np.ndarray  # (7,) float64 rad
    gripper: float | None  # m
    status: dict

    def __post_init__(self):
        _arr(self, "q", self.q, np.float64, shape=(7,))
        _opt_finite(self, "gripper", self.gripper)


RX_STATES = ("proven", "unproven")


@dataclass(frozen=True)
class RxEvidence:
    """一组反馈帧的接收证据 (r5, 2026-11-13; SDK-REUSE-20261113-03/08, 接口规格 v1.1 §0/§1)。

    t_rx = 这一组每个 CAN 帧 ID **最近一次被 SDK 解析时的主机时刻** 里最旧的那个; 时钟域 = realstack Clock
    (MonotonicClock = time.perf_counter, 与相机 t_capture 同一个)。它**晚于物理采集**, 差值 = CAN->USB->python 排队
    延迟, **没测过** (待上机), 不能冒充物理采集时刻。
    state: proven = 自注册 (连接) 以来这一组每个帧 ID 都收到过, 且回调从未出错、SDK 版本与锁定一致;
           unproven = 不能证明 (某个帧 ID 从未收到 / 回调注册失败或抛过异常 / SDK 版本不符 / 没有监视器),
           依赖新鲜度的消费者 (到位 / 跟踪 / 夹爪堵转判定) 必须拒绝, 不得用缓存值或 enable 状态兜底。
    counts = 每个帧 ID 自注册以来收到的帧数 (诊断用)。
    stream_id (§10 第 2 步): 产生这份证据的监视器编号, 每次 connect / 重挂都换新号 (进程内单调)。消费者 (q_history)
    据此判断两份证据是否来自同一条接收流 —— 不同就断开, 不跨重连拼接 (Codex 08)。None = 没有监视器。
    """
    group: str
    state: str
    t_rx: float | None
    counts: tuple[int, ...] = ()
    reason: str | None = None
    stream_id: int | None = None

    def __post_init__(self):
        if self.state not in RX_STATES:
            raise ContractError(f"RxEvidence.state 必须是 {RX_STATES}, 得到 {self.state!r}")
        if self.state == "proven":
            if self.t_rx is None or not np.isfinite(self.t_rx):
                raise ContractError("RxEvidence: proven 必须带有限的 t_rx")
            if self.reason is not None:
                raise ContractError("RxEvidence: proven 不能带 reason")
        elif self.reason is None:
            raise ContractError("RxEvidence: unproven 必须给 reason")

    @classmethod
    def missing(cls, group: str, reason: str = "no_monitor") -> "RxEvidence":
        return cls(group=group, state="unproven", t_rx=None, counts=(), reason=reason)


@dataclass(frozen=True)
class Image:
    rgb: np.ndarray  # (H,W,3) uint8
    camera: str

    def __post_init__(self):
        a = np.asarray(self.rgb)
        if a.dtype != np.uint8:
            raise ContractError(f"Image.rgb: expected uint8, got {a.dtype}")
        if a.ndim != 3 or a.shape[2] != 3:
            raise ContractError(f"Image.rgb: expected (H,W,3), got {a.shape}")
        a = a.copy()
        a.flags.writeable = False
        object.__setattr__(self, "rgb", a)


@dataclass(frozen=True)
class DepthImage:
    """深度图, depth_mm: (H,W) uint16 毫米, 0 = 无效 (超量程 / 遮挡 / 无对齐)。2026-11-11 加 (默认关, 见
    docs/orbbec_depth_design.md)。像素网格看 camera_meta()["depth_aligned_to"]: "depth" (默认 align=none,
    深度传感器原始网格, 内参 depth_K, 用 hw/cameras/depth_register.py 配准到彩色) 或 "color" (SDK D2C 后与 RGB 同网格)。"""
    depth_mm: np.ndarray
    camera: str

    def __post_init__(self):
        a = np.asarray(self.depth_mm)
        if a.dtype != np.uint16:
            raise ContractError(f"DepthImage.depth_mm: expected uint16 (mm), got {a.dtype}")
        if a.ndim != 2:
            raise ContractError(f"DepthImage.depth_mm: expected (H,W), got {a.shape}")
        a = a.copy()
        a.flags.writeable = False
        object.__setattr__(self, "depth_mm", a)

    def meters(self) -> np.ndarray:
        """float32 米, 无效像素 = 0 (下游 HarnessVLA/RPent 要的度量深度)。"""
        return self.depth_mm.astype(np.float32) * np.float32(0.001)


@dataclass(frozen=True)
class JointTarget:
    q: np.ndarray  # (7,) rad
    gripper: float | None  # m

    def __post_init__(self):
        _arr(self, "q", self.q, np.float64, shape=(7,))
        _opt_finite(self, "gripper", self.gripper)


@dataclass(frozen=True)
class ActionChunk:
    chunk_id: int
    actions: np.ndarray  # (N,D) float32 模型空间
    request_tick: int
    start_tick: int
    t_request: float
    t_response: float

    def __post_init__(self):
        _arr(self, "actions", self.actions, np.float32, ndim=2)

    @property
    def end_tick(self) -> int:
        return self.start_tick + self.actions.shape[0]


@dataclass(frozen=True)
class ExecutedStep:
    chunk_id: int
    index: int
    tick: int
    action: np.ndarray  # (D,)

    def __post_init__(self):
        _arr(self, "action", self.action, np.float32, ndim=1)


@dataclass(frozen=True)
class InferRequest:
    obs: dict
    tick: int
    conditioning: dict = field(default_factory=dict)


class Source(str, Enum):
    POLICY = "policy"
    TELEOP = "teleop"
    HOLD = "hold"
    HOME = "home"
    BLEND = "blend"


@dataclass(frozen=True)
class TargetSample:
    tick: int
    target: JointTarget
    source: Source
    step: ExecutedStep | None
    model_action: np.ndarray | None

    def __post_init__(self):
        if self.model_action is not None:
            _arr(self, "model_action", self.model_action, np.float32, finite=False)

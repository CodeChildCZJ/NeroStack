"""realstack 硬件后端: 与旧 HardwareManager 同构造参数 / 公开方法 / 信号, 内部换成 realstack 硬件层。

对标: nero_data_ui/controllers/hardware_manager.py::HardwareManager (同一 UI 契约: 方法 / 信号 / .can / .cam_wrist /
     .cam_high / ._state, 快照 LeaderSnapshot / FollowerSnapshot / FrameSnapshot 同字段) + realstack/apps/collect.py
     的 firmware_linkage 只读连接 (ReadOnlyNero = NeroSdkArm.connect_readonly + init_effector, CanSniffer sdk_bus,
     NeroLeaderArm, 从臂关节取嗅探 0x251-0x257 且查陈旧)。
差异:
  * 只读连接与旧相同 (robot.connect + init_effector 读从臂夹爪, **不 enable / 不改联动 / 不下发**), 但 teardown 改为
    realstack 统一策略 "永不 disconnect, 只释放句柄" (spec §3; 旧代码 robot.disconnect 会让臂红灯)。"重连" = 释放 +
    重建我们这一侧的全部实例 (NeroSdkArm 包装 / 嗅探器 / 主臂 / 相机)。SDK 连接从不关闭, 所以重建时**复用同一个
    SDK robot 对象** (pyAgxArm robot.connect() 幂等, 有通信错误时 SDK 自己重建 comm), 不再对同一 USB-CAN 开第二个
    SDK 实例 (历史坑: 抢设备导致重连失败)。是否在拔插 USB-CAN 后仍能恢复需上机确认 (见 README)。
  * 嗅探器: CanSniffer sdk_bus 模式 = 挂 SDK 帧分发回调 (不 recv, 不抢 SDK 反馈); 每次 connect 新建 (它缓存 _ctx);
    disconnect 时**先 sniffer.stop() 摘回调, 再释放臂**。
  * 相机: realstack OpenCVCamera (后台线程自重连, 输出 RGB); 有活的常驻相机服务 (realstack cam-service) 时改从服务的
    共享内存取帧 (ServiceCamera, 同接口; hardware.camera_source=auto, 见 realstack/hw/cameras/factory.py)。
    快照 .rgb 为与旧 CamStreamer 一致的 **BGR** (字段名沿用
    旧的误导性命名, UI 预览按 BGR 处理), 在边界 [..., ::-1] 换回。cam 看门狗不再调 try_reopen (相机自己 1 s 重开),
    只在 reconnect_success_count 增长时发 cam_reconnected。
  * 单位: realstack 内部 SI (rad / m); **只在快照边界**换回 deg / mm (realstack.core.units, 与旧 CanStreamer 解码
    的一致性口径 P3-R1: 从臂关节逐位相等 (mrad*0.001 → ×180/π, 同旧常数), 主臂关节 / 夹爪 atol 1e-9)。
  * 时间戳: realstack 时钟 (perf_counter) → 快照里换算到 time.monotonic 基 (= 旧快照的时间基)。joint_seen_ts 七轴都
    填"最旧一轴"的时间 (realstack 不暴露逐轴时间; UI 不读该字段)。
  * 主臂 7 轴任一从未收到 → get_leader_snapshot() 返回 None (旧代码返回补零快照); 从臂同理。UI 各处已处理 None。
  * 额外 (realstack 录制用, 旧类没有): .clock, .rs_cameras / .rs_leader / .rs_follower —— 跨重连稳定的代理
    (EpisodeRecorder 只建一次, 重连后自动读新实例), 断开时读 → HardwareError (= 旧 snapshot None, 录制跳过该拍)。
  * 线程: connect / disconnect 可能在 _HwConnectThread 里跑 (= 旧); QTimer 只经 queued 信号在主线程启停 (= 旧)。
    SDK 读线程里的嗅探回调只写嗅探器自己的锁保护槽, 不碰任何 Qt 对象。

两种采集模式 (collect_mode, 2026-11-10 起默认 software_teleop):
  * firmware_linkage (旧接线: 主臂与从臂共总线 = 固件联动): 上面描述的只读连接, 不 enable。
  * software_teleop (新接线: 主臂单独 USB-CAN, PC 转发): 对标 `realstack collect --profile collect_software_fast`, 复用
    realstack.apps.collect.SoftwareTeleopRig (同一 BRINGUP_INFER / 通道自动识别 / 总线身份核对 / 慢速对齐 / 对齐检查 /
    控制循环 / TeleopGate, 不另写一份)。connect = 会话 + 主臂 standalone + 对齐 (不通过 -> notice 信号给出可读原因, 状态
    error) + 控制循环在 **Python 线程** 里跑 (loop.run); **从臂被使能并跟随主臂运动**。HOLD / 恢复 / 清故障 = 往控制循环的
    干预源 (CollectKeySource + 线程安全按键队列) 推 profile.intervention.keymap 里对应的键 (h / g / x), 与 CLI 同一路径。
    disconnect = request_stop + join 控制循环线程 -> 先停嗅探器再离开会话 (关相机 + arm.release, 永不 disconnect)。
    再次连接复用同一个停放的 SDK robot (_teleop_session -> _robot_factory, 同 firmware_linkage 的重连策略)。
    控制循环线程只经 pyqtSignal (跨线程自动 queued) 通知主线程, 不碰 Qt 对象。主从快照: 主臂 = 嗅探器 / LeaderArm,
    从臂 = 控制循环最后一拍的 state (TickRecord, 不在 GUI 线程读硬件)。RunRecord (遥测) 写到 runs_root
    (默认 <DATA_ROOT>/realstack_runs, 每次连接一个目录)。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import CameraError, HardwareError, HardwareReadError
from realstack.core.types import ArmState
from realstack.core.units import m2mm, rad2deg

FIRMWARE_LINKAGE = "firmware_linkage"
SOFTWARE_TELEOP = "software_teleop"
COLLECT_MODES = (SOFTWARE_TELEOP, FIRMWARE_LINKAGE)
DEFAULT_COLLECT_MODE = SOFTWARE_TELEOP
COLLECT_PROFILES = ("collect_software_fast", "collect_software")
DEFAULT_COLLECT_PROFILE = "collect_software_fast"


# ---------------------------------------------------------------------------
# 旧快照形状 (= data_pipeline.core.can_streamer / cam_streamer, 同名同字段; 不 import data_pipeline)
# ---------------------------------------------------------------------------
@dataclass
class LeaderSnapshot:
    joints_deg: list = field(default_factory=lambda: [0.0] * 7)
    gripper_mm: float = 0.0
    joints_ts: float = 0.0
    gripper_ts: float = 0.0
    joint_seen_ts: list = field(default_factory=lambda: [0.0] * 7)


@dataclass
class FollowerSnapshot:
    joints_deg: list = field(default_factory=lambda: [0.0] * 7)
    ts: float = 0.0
    joint_seen_ts: list = field(default_factory=lambda: [0.0] * 7)
    frame_count: int = 0


@dataclass
class FrameSnapshot:
    rgb: Optional[np.ndarray] = None   # (H, W, 3) uint8 **BGR** (= 旧 CamStreamer, 字段名沿用)
    capture_ts: float = 0.0            # time.monotonic 基
    frame_idx: int = -1


def leader_snapshot_from(st, grip_t: float | None, to_mono: Callable[[float], float]) -> LeaderSnapshot:
    """Stamped[ArmState] (rad / m) → 旧 LeaderSnapshot (deg / mm)。夹爪从未收到 → 0.0 mm / ts 0 (= 旧默认)。"""
    q = [float(x) for x in rad2deg(np.asarray(st.value.q, dtype=np.float64))]
    g = st.value.gripper
    t_old = to_mono(st.t_capture)
    return LeaderSnapshot(
        joints_deg=q,
        gripper_mm=float(m2mm(g)) if g is not None else 0.0,
        joints_ts=to_mono(st.t_receive),
        gripper_ts=to_mono(grip_t) if (g is not None and grip_t is not None) else 0.0,
        joint_seen_ts=[t_old] * 7,
    )


def follower_snapshot_from(st, to_mono: Callable[[float], float]) -> FollowerSnapshot:
    q = [float(x) for x in rad2deg(np.asarray(st.value.q, dtype=np.float64))]
    return FollowerSnapshot(joints_deg=q, ts=to_mono(st.t_receive),
                            joint_seen_ts=[to_mono(st.t_capture)] * 7, frame_count=int(st.seq))


# ---------------------------------------------------------------------------
# 相机适配: realstack Camera → 旧 CamStreamer 的 snapshot()/health()/is_disconnected()/try_reopen()
# ---------------------------------------------------------------------------
class CamAdapter:
    def __init__(self, cam, name: str, clock: Clock, to_mono: Callable[[float], float]):
        self.cam = cam
        self.name = name
        self.clock = clock
        self._to_mono = to_mono
        self.start_ts = clock.now()
        self._last_reconnects = 0

    def read(self):
        return self.cam.read()

    def snapshot(self) -> FrameSnapshot:
        try:
            st = self.cam.read()
        except CameraError:
            return FrameSnapshot()
        bgr = np.ascontiguousarray(st.value.rgb[..., ::-1])
        return FrameSnapshot(rgb=bgr, capture_ts=self._to_mono(st.t_capture), frame_idx=int(st.seq))

    def health(self) -> dict:
        now = self.clock.now()
        try:
            st = self.cam.read()
            idx, age = int(st.seq), (now - st.t_capture) * 1000
        except CameraError:
            idx, age = -1, -1
        n = max(idx, 0)
        return {
            "name": self.name,
            "frame_count": n,
            "drop_count": int(getattr(self.cam, "drop_count", 0)),
            "fps_actual": n / max(now - self.start_ts, 1e-6),
            "frame_age_ms": age,
            "frame_idx": idx,
            "disconnected": self.is_disconnected(),
            "reconnect_attempts": int(getattr(self.cam, "reconnect_attempts", 0)),
            "reconnect_success_count": int(getattr(self.cam, "reconnect_success_count", 0)),
        }

    def is_disconnected(self) -> bool:
        return bool(getattr(self.cam, "disconnected", False))

    def try_reopen(self) -> bool:
        """realstack 相机自己每 1 s 重开; 这里只报告当前是否已恢复。"""
        return not self.is_disconnected()

    def take_reconnected(self) -> bool:
        """自上次调用以来是否有一次成功重连 (看门狗发 cam_reconnected 用)。"""
        n = int(getattr(self.cam, "reconnect_success_count", 0))
        if n > self._last_reconnects:
            self._last_reconnects = n
            return True
        self._last_reconnects = n
        return False


# ---------------------------------------------------------------------------
# 跨重连稳定的录制输入代理 (EpisodeRecorder 只建一次)
# ---------------------------------------------------------------------------
class _CamProxy:
    def __init__(self, hm: "RealstackHardwareManager", key: str):
        self._hm, self._key = hm, key
        self.name = key

    def read(self):
        a = self._hm._cams.get(self._key) if self._hm._cams else None
        if a is None:
            raise CameraError(f"相机 {self._key} 未连接")
        return a.read()


class _LeaderProxy:
    def __init__(self, hm: "RealstackHardwareManager"):
        self._hm = hm

    def read(self):
        leader = self._hm._leader
        if leader is None:
            raise HardwareReadError("主臂未连接")
        return leader.read()


class KeyQueue:
    """KeyReader 协议 (read_available / close) 的线程安全按键队列: GUI 线程 push (HOLD / 恢复按钮),
    控制循环线程 (CollectKeySource.poll) read_available。deque append/popleft 线程安全。"""

    def __init__(self):
        self._q: deque = deque()

    def push(self, key: str) -> None:
        self._q.append(key)

    def read_available(self) -> list:
        out = []
        while True:
            try:
                out.append(self._q.popleft())
            except IndexError:
                return out

    def close(self) -> None:
        pass


class _TickObserver:
    """RunRecord 代理 (控制循环线程调用): log_tick 记最后一拍 TickRecord + 控制环频率 EMA 再转发; 其余原样转发。
    GUI 线程只读 last / hz / n / t_last (单次属性读, 无锁)。"""

    def __init__(self, inner, clock: Clock):
        self._inner = inner
        self._clock = clock
        self.last = None
        self.n = 0
        self.t_last = None
        self._dt = None

    def log_tick(self, rec) -> None:
        dt = float(getattr(rec, "loop_dt", 0.0) or 0.0)
        if dt > 0:
            self._dt = dt if self._dt is None else 0.9 * self._dt + 0.1 * dt
        self.last = rec
        self.n += 1
        self.t_last = self._clock.now()
        self._inner.log_tick(rec)

    @property
    def hz(self) -> float:
        return 1.0 / self._dt if self._dt else 0.0

    def __getattr__(self, name):
        return getattr(self._inner, name)


@dataclass
class _TeleopRuntime:
    """一次 software_teleop 连接的全部实例 (connect 建, disconnect 拆)。"""
    rig: Any
    record: Any                 # RunRecord
    obs: _TickObserver
    keys: KeyQueue
    keysrc: Any                 # CollectKeySource
    profile: Any
    channels: dict
    follower_read: Callable[[], ArmState]
    thread: threading.Thread | None = None
    status: str | None = None   # 控制循环结束状态 (None = 还在跑)
    stopping: bool = False
    gen: int = 0


def _default_camera_factory(name: str, index: int, clock: Clock):
    """firmware_linkage 路径的相机: 有活的常驻相机服务 (realstack cam-service) 就从服务取帧 (此时 UI 给的 index 不用,
    以服务那边的映射为准), 否则直连 opencv (= 旧行为)。见 realstack/hw/cameras/factory.py。"""
    from realstack.config.schema import CameraCfg
    from realstack.hw.cameras.factory import make_camera
    return make_camera(CameraCfg(name=name, index=int(index)), clock)


class RealstackHardwareManager(QObject):
    state_changed = pyqtSignal(str)        # 'disconnected'/'connecting'/'connected'/'error'
    health_update = pyqtSignal(dict)
    error_occurred = pyqtSignal(str, str)  # category, detail
    cam_reconnected = pyqtSignal(str)      # 'wrist' / 'high'
    can_disconnected = pyqtSignal()
    can_reconnected = pyqtSignal()
    _request_start_timers = pyqtSignal()
    _request_stop_timers = pyqtSignal()
    # software_teleop (旧类没有): 给操作员看的提示 (title, text; UI 弹窗) / 连接进度与运行状态一行字
    notice = pyqtSignal(str, str)
    teleop_status = pyqtSignal(str)
    _loop_ended = pyqtSignal(int, str)     # 控制循环线程 -> 主线程 (queued)

    CAM_RECONNECT_INTERVAL_MS = 5000
    CAN_DETECT_INTERVAL_MS = 10000
    LOOP_JOIN_TIMEOUT_S = 5.0

    def __init__(self, can_channel="0", cam_wrist_idx=1, cam_high_idx=0, *,
                 sdk_factory: Callable[..., Any] | None = None,
                 camera_factory: Callable[[str, int, Clock], Any] | None = None,
                 clock: Clock | None = None, stale_s: float = 0.1, can_interface: str = "agx_cando",
                 collect_mode: str | None = None, collect_profile: str | None = None,
                 session_factory: Callable | None = None, leader_factory: Callable | None = None,
                 runs_root: str | Path | None = None, profile_overrides: list[str] | None = None):
        super().__init__()
        self.can_channel = can_channel
        self.cam_wrist_idx = cam_wrist_idx
        self.cam_high_idx = cam_high_idx
        self.can_interface = can_interface
        self.stale_s = float(stale_s)
        self.clock: Clock = clock or MonotonicClock()
        self._sdk_factory = sdk_factory
        self._camera_factory = camera_factory or _default_camera_factory
        mode = (collect_mode or DEFAULT_COLLECT_MODE).strip().lower()
        if mode not in COLLECT_MODES:
            print(f"[RealstackHardwareManager WARN] collect_mode={collect_mode!r} 不是 {COLLECT_MODES} 之一, "
                  f"用 {DEFAULT_COLLECT_MODE}")
            mode = DEFAULT_COLLECT_MODE
        self.collect_mode = mode
        self.collect_profile = collect_profile or DEFAULT_COLLECT_PROFILE
        self._session_factory = session_factory     # software_teleop 测试注入: (profile, clock) -> HardwareSession
        self._leader_factory = leader_factory       # software_teleop 测试注入: (profile, arm, clock) -> (leader, sniffer)
        self._runs_root = Path(runs_root) if runs_root is not None else None
        self._profile_overrides = list(profile_overrides or [])
        self._profile = None
        self._rt: _TeleopRuntime | None = None
        self._gen = 0
        self._rt_lock = threading.Lock()
        self.last_refusal: str | None = None        # 最近一次 software_teleop 拒绝 / 连接失败的可读原因
        self._loop_ended.connect(self._on_loop_ended, Qt.ConnectionType.QueuedConnection)

        self._nero = None            # realstack.apps.collect.ReadOnlyNero
        self._session = None         # realstack.hw.session.HardwareSession
        self._parked_robot = None    # 从不 disconnect 的 SDK robot, 重连时复用
        self._leader = None          # NeroLeaderArm
        self._cams: dict[str, CamAdapter] = {}
        self.can = None              # CanSniffer (health()/is_disconnected() 与旧 CanStreamer 同键)
        self.cam_wrist: CamAdapter | None = None
        self.cam_high: CamAdapter | None = None
        self._state = "disconnected"
        self._can_disconnected_latch = False

        # 录制输入 (跨重连稳定)
        self.rs_cameras = {"high": _CamProxy(self, "high"), "wrist": _CamProxy(self, "wrist")}
        self.rs_leader = _LeaderProxy(self)
        self.rs_follower = self.read_follower_state
        self.rs_gate = self.teleop_gate_open      # software_teleop 录帧闸门 (firmware_linkage 不用)

        self._health_timer = QTimer()
        self._health_timer.setInterval(1000)
        self._health_timer.timeout.connect(self._emit_health)
        self._cam_reconnect_timer = QTimer()
        self._cam_reconnect_timer.setInterval(self.CAM_RECONNECT_INTERVAL_MS)
        self._cam_reconnect_timer.timeout.connect(self._tick_cam_reconnect)
        self._can_detect_timer = QTimer()
        self._can_detect_timer.setInterval(self.CAN_DETECT_INTERVAL_MS)
        self._can_detect_timer.timeout.connect(self._tick_can_detect)
        self._request_start_timers.connect(self._start_watchdog_timers, Qt.ConnectionType.QueuedConnection)
        self._request_stop_timers.connect(self._stop_watchdog_timers, Qt.ConnectionType.QueuedConnection)

    # ------------------------------------------------------------------ 定时器 (主线程)
    def _start_watchdog_timers(self):
        self._health_timer.start()
        self._cam_reconnect_timer.start()
        self._can_detect_timer.start()

    def _stop_watchdog_timers(self):
        self._health_timer.stop()
        self._cam_reconnect_timer.stop()
        self._can_detect_timer.stop()

    # ------------------------------------------------------------------ 属性 (旧类同名)
    @property
    def state(self) -> str:
        return self._state

    @property
    def robot(self):
        if self._rt is not None:
            return getattr(self._rt.rig.session.arm, "robot", None)
        return self._nero.robot if self._nero is not None else None

    @property
    def effector(self):
        if self._rt is not None:
            return getattr(self._rt.rig.session.arm, "effector", None)
        return getattr(self._nero, "_eff", None) if self._nero is not None else None

    @property
    def is_software_teleop(self) -> bool:
        return self.collect_mode == SOFTWARE_TELEOP

    def is_connected(self) -> bool:
        return self._state == "connected"

    # ------------------------------------------------------------------ 时间基
    def _to_mono(self, t: float | None) -> float:
        if not t:
            return 0.0
        return float(t) - self.clock.now() + time.monotonic()

    def _hw_cfg(self):
        from realstack.config.schema import CameraCfg, HardwareCfg, LeaderCfg
        return HardwareCfg(
            can_interface=self.can_interface, can_channel=str(self.can_channel),
            cameras=[CameraCfg(name="high", index=int(self.cam_high_idx)),
                     CameraCfg(name="wrist", index=int(self.cam_wrist_idx))],
            leader=LeaderCfg(enabled=True, stale_s=self.stale_s, source="sdk_bus"))

    def _drop_dead_parked_robot(self, reason: str = "", force: bool = False) -> bool:
        """停放的 SDK robot 的 CAN 已死 (11-11 上机: 采集中从臂 USB-CAN 掉线重枚举, 进程里的旧句柄永远 0 帧,
        "重连" 只会复用它 -> 必须关 UI 重开) -> 丢掉它, 下次 _robot_factory 新建 (重新扫描通道)。
        判据: robot.is_connected() 为 False (SDK comm 已断), 或 force (连接时总线 0 帧)。
        不调 disconnect (规矩: 永不 disconnect; 死总线上也发不出任何帧), 只丢引用。-> 是否丢弃。"""
        r = self._parked_robot
        if r is None:
            return False
        alive = True
        if not force:
            fn = getattr(r, "is_connected", None)   # 没这个方法 (测试假 SDK) -> 当作活着, 照旧复用
            try:
                alive = True if fn is None else bool(fn())
            except Exception:  # noqa: BLE001
                alive = False
        if alive and not force:
            return False
        print(f"[RealstackHardwareManager] 丢弃停放的 SDK 连接 (总线已断{': ' + reason if reason else ''}), 下次连接新建")
        self._parked_robot = None
        try:
            from realstack.hw.nero import can_detect
            can_detect.LAST_RESOLVED.clear()
        except Exception:  # noqa: BLE001
            pass
        return True

    def _robot_factory(self, cfg, **kw):
        """SDK robot 只创建一次, 创建即停放 (连接失败 / 相机打不开时也停放): 之后的 connect 一律复用,
        绝不对同一 USB-CAN 再建第二个 SDK 实例。"""
        if self._parked_robot is None:
            if self._sdk_factory is not None:
                self._parked_robot = self._sdk_factory(cfg, **kw)
            else:
                from realstack.hw.nero.sdk_arm import _default_sdk_factory
                self._parked_robot = _default_sdk_factory(cfg, **kw)
        return self._parked_robot

    # ------------------------------------------------------------------ profile (software_teleop)
    def runs_root(self) -> Path:
        if self._runs_root is not None:
            return self._runs_root
        from nero_data_ui.app.paths import DATA_ROOT
        return DATA_ROOT / "realstack_runs"

    @property
    def profile(self):
        """software_teleop 用的 realstack profile (collect_software_fast / collect_software), 以 UI 设置覆盖:
        hardware.can_channel = UI 的 CAN channel (agx_cando 下只当偏好, 连接前扫描确认), 两路相机 index = UI 相机映射,
        logging.root = runs_root()。首次访问时加载并缓存 (加载失败抛 ConfigError)。"""
        if self._profile is None:
            from realstack.config.loader import load_profile
            ov = [f"hardware.can_channel={self.can_channel}",
                  f"hardware.cameras=[{{name: high, index: {int(self.cam_high_idx)}}}, "
                  f"{{name: wrist, index: {int(self.cam_wrist_idx)}}}]",
                  f"logging.root={self.runs_root().as_posix()}",
                  *self._profile_overrides]
            p = load_profile(self.collect_profile, ov)
            if p.collect is None or p.collect.mode != SOFTWARE_TELEOP or not p.teleop.enabled:
                from realstack.core.errors import ConfigError
                raise ConfigError(f"profile {self.collect_profile} 不是 software_teleop 采集 profile "
                                  f"(用 {' / '.join(COLLECT_PROFILES)})")
            self._profile = p
        return self._profile

    def _teleop_session(self, profile, clock):
        """software_teleop 的 HardwareSession。= HardwareSession.from_profile (nero_sdk 臂 + 夹爪 + opencv 相机), 差别只在
        SDK robot 走 _robot_factory: 进程内只建一次并停放, 之后每次连接复用 (从不 disconnect 的 SDK 连接不能对同一 USB-CAN
        再开第二个实例 —— 与 firmware_linkage 路径同一策略); 首次创建时 _default_sdk_factory 扫描确认从臂通道。"""
        if self._session_factory is not None:
            return self._session_factory(profile, clock)
        from realstack.hw.session import HardwareSession, arm_extra_kwargs
        hw = profile.hardware
        if hw.arm != "nero_sdk":
            return HardwareSession.from_profile(profile, False, clock)
        from realstack.hw.cameras.factory import make_cameras  # 直连 opencv 或常驻相机服务 (hardware.camera_source)
        from realstack.hw.nero.sdk_arm import NeroSdkArm, NeroSdkGripper
        arm = NeroSdkArm(hw, sdk_factory=self._robot_factory, clock=clock, **arm_extra_kwargs(profile))
        grip = NeroSdkGripper(arm, cfg=hw)
        cams = make_cameras(hw, clock)
        return HardwareSession(arm, grip, cams, can_key=(hw.can_interface, hw.can_channel))

    def dataset_fps(self) -> int | None:
        """software_teleop: 数据集帧率 = collect.fps (与控制环解耦, collect_software_fast = 30); 否则 None (用 UI 设置)。"""
        if not self.is_software_teleop:
            return None
        from realstack.apps.collect import collect_fps
        return collect_fps(self.profile)

    # ------------------------------------------------------------------ 连接
    def connect(self) -> bool:
        if self._state == "connected":
            return True
        if self.is_software_teleop:
            return self._connect_software()
        return self._connect_linkage()

    def _refuse(self, title: str, msg: str) -> None:
        self.last_refusal = msg
        self.error_occurred.emit("teleop_refused", msg.splitlines()[0] if msg else title)
        self.notice.emit(title, msg)
        self.teleop_status.emit(f"{title}: {msg.splitlines()[0] if msg else ''}")

    def _connect_software(self) -> bool:
        """software_teleop 连接 (可能在 _HwConnectThread 里跑, 会阻塞到慢速对齐结束, 最长 teleop.approach_timeout_s)。
        11-11: 停放的 SDK 连接已断 -> 先丢弃再连; 连接因 "从臂总线 0 帧" 失败且用的是停放连接 -> 丢弃后自动重试一次
        (USB-CAN 掉线重枚举后不用关 UI)。"""
        self._drop_dead_parked_robot("连接前检查")
        reused = self._parked_robot is not None
        ok = self._connect_software_once()
        if (not ok and reused and self._parked_robot is not None
                and "0x251" in (self.last_refusal or "") and self._session_factory is None):
            self._drop_dead_parked_robot("连接时从臂总线 0 帧", force=True)
            self.teleop_status.emit("从臂总线无反馈: 已丢弃旧 CAN 连接, 新建连接重试 ...")
            ok = self._connect_software_once()
        return ok

    def _connect_software_once(self) -> bool:
        from realstack.apps.collect import CollectKeySource, SoftwareTeleopRig, _label_meta, follower_reader
        from realstack.config.loader import profile_snapshot
        from realstack.eval.record import RunRecord
        from realstack.hw.nero import can_detect

        self._set_state("connecting")
        self.last_refusal = None
        lines: list[str] = []

        def say(m: str) -> None:
            m = str(m).replace("[collect] ", "")
            lines.append(m)
            print(f"[ui software_teleop] {m}")
            self.teleop_status.emit(m.splitlines()[0])

        rig = record = None
        try:
            profile = self.profile
            can_detect.LAST_RESOLVED.clear()
            self.teleop_status.emit("连接中: 识别 CAN 通道 → 总线核对 → 从臂使能 (之后从臂会动)")
            rig = SoftwareTeleopRig(profile, self.clock, session_factory=self._teleop_session,
                                    leader_factory=self._leader_factory)
            record = RunRecord(profile.logging.root, "ui_collect_software", profile_snapshot(profile),
                               video=profile.logging.video, fps=profile.control.hz, clock=self.clock,
                               extra_meta={**_label_meta(profile, SOFTWARE_TELEOP), "source": "nero_data_ui"})
            obs = _TickObserver(record, self.clock)
            keys = KeyQueue()
            keysrc = CollectKeySource(keys, profile.intervention.keymap, self.clock, sink=record)
            rig.open(obs, keysrc)
        except Exception as e:  # noqa: BLE001 — 通道识别 / 总线身份 / enable / 主臂总线 失败: 可读原因给操作员
            if record is not None:
                try:
                    record.close("error", repr(e))
                except Exception:  # noqa: BLE001
                    pass
            self.error_occurred.emit("connect_failed", repr(e))
            self._refuse("软件遥操连接失败", f"{e}\n\n({type(e).__name__}; 从臂{'可能已使能' if rig is not None and rig.entered else '未使能'})")
            self._set_state("error")
            return False

        hw = profile.hardware
        if "follower" in can_detect.LAST_RESOLVED:   # 复用停放的 SDK robot 时不再扫描: 沿用首次识别的从臂通道
            self._follower_channel_seen = can_detect.LAST_RESOLVED["follower"]
        channels = {"follower": getattr(self, "_follower_channel_seen", None) or str(hw.can_channel),
                    "leader": can_detect.LAST_RESOLVED.get("leader", str(hw.leader.can_channel or hw.can_channel)),
                    "interface": str(hw.can_interface)}
        try:
            self.teleop_status.emit("检查主从对齐 (未对齐时从臂会慢速移到主臂姿态, 请保持主臂不动) ...")
            ok, msg = rig.align(say)
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"对齐检查出错: {e!r}"
        if not ok:
            try:
                record.close("refused", msg)
            except Exception:  # noqa: BLE001
                pass
            try:
                rig.close()
            except Exception as e:  # noqa: BLE001
                self.error_occurred.emit("teardown_session", repr(e))
            text = "\n".join(lines) if lines else msg
            self._refuse("软件遥操拒绝启动", text.replace("[collect]   ", "  "))
            self._set_state("error")
            return False

        with self._rt_lock:
            self._gen += 1
            rt = _TeleopRuntime(rig=rig, record=record, obs=obs, keys=keys, keysrc=keysrc, profile=profile,
                                channels=channels,
                                follower_read=follower_reader(rig.session.arm, rig.session.gripper),
                                gen=self._gen)
            self._rt = rt
            self._leader = rig.leader
            self.can = rig.sniffer
            self._cams = {k: CamAdapter(c, k, self.clock, self._to_mono) for k, c in rig.session.cameras.items()}
            self.cam_high, self.cam_wrist = self._cams.get("high"), self._cams.get("wrist")
            rt.thread = threading.Thread(target=self._loop_body, args=(rt,), name="ui-teleop-loop", daemon=True)
            rt.thread.start()
        self._set_state("connected")
        self._can_disconnected_latch = False
        self._request_start_timers.emit()
        self.teleop_status.emit(f"遥操运行中: 从臂已使能, 跟随主臂 ({profile.name}, {profile.control.hz:g} Hz)")
        return True

    def _loop_body(self, rt: _TeleopRuntime) -> None:
        """控制循环线程: 只跑 loop.run, 结束后经 queued 信号通知主线程 (不碰 Qt 对象)。"""
        try:
            status = rt.rig.loop.run()
        except BaseException as e:  # noqa: BLE001
            status = f"error: {e!r}"
        rt.status = str(status)
        try:
            self._loop_ended.emit(rt.gen, rt.status)
        except RuntimeError:   # QObject 已销毁 (进程退出)
            pass

    def _on_loop_ended(self, gen: int, status: str) -> None:
        """主线程: 控制循环自己结束了 (不是 disconnect 请求的) -> 拆会话 + 提示。"""
        rt = self._rt
        if rt is None or rt.gen != gen or rt.stopping:
            return
        self.error_occurred.emit("teleop_loop_ended", status)
        self.disconnect()
        self._set_state("error")
        self._refuse("软件遥操已停止", f"控制循环意外结束 (status={status}); 从臂不再跟随主臂。\n"
                                        "检查主臂 / 从臂 CAN 后点 '🔌 连接' 重新开始。")

    def _teardown_software(self) -> None:
        """request_stop + join 控制循环 -> 先停嗅探器再离开会话 (rig.close, 永不 disconnect)。"""
        with self._rt_lock:
            rt, self._rt = self._rt, None
        if rt is None:
            return
        rt.stopping = True
        t = rt.thread
        if t is not None and t.is_alive() and rt.rig.loop is not None:
            rt.rig.loop.request_stop()
            t.join(self.LOOP_JOIN_TIMEOUT_S)
            if t.is_alive():
                self.error_occurred.emit("teleop_loop_stuck",
                                         f"控制循环 {self.LOOP_JOIN_TIMEOUT_S:g}s 未退出, 仍释放会话")
        elif t is None:   # 从没跑起来 (不会到这里: 拒绝路径不建 rt), 兜底关记录
            try:
                rt.record.close("refused")
            except Exception:  # noqa: BLE001
                pass
        try:
            rt.rig.close()
        except Exception as e:  # noqa: BLE001
            self.error_occurred.emit("teardown_session", repr(e))
        try:
            rt.keysrc.close()
        except Exception:  # noqa: BLE001
            pass
        self.teleop_status.emit("软件遥操已停止 (从臂保持最后位置, 未断开 SDK)")

    # ------------------------------------------------------------------ software_teleop 操作 (GUI 线程)
    def _push_action(self, action: str) -> bool:
        rt = self._rt
        if rt is None or rt.status is not None:
            return False
        key = next((k for k, v in rt.profile.intervention.keymap.items() if v[0] == action), None)
        if key is None:
            self.error_occurred.emit("teleop_key_missing", f"intervention.keymap 里没有 {action}")
            return False
        rt.keys.push(key)
        return True

    def teleop_hold(self) -> bool:
        """安全态 HOLD (= 控制台 h): 从臂停在最后下发目标, 不再跟主臂。"""
        return self._push_action("hold")

    def teleop_resume(self) -> bool:
        """HOLD -> RUNNING (= g): 经重入混合追上主臂。FAULT 需先 teleop_clear。"""
        return self._push_action("resume")

    def teleop_clear(self) -> bool:
        """FAULT -> HOLD (= x)。"""
        return self._push_action("clear")

    def teleop_running(self) -> bool:
        rt = self._rt
        return rt is not None and rt.status is None and rt.thread is not None and rt.thread.is_alive()

    def safety_mode(self) -> str | None:
        rt = self._rt
        return rt.rig.safety_mode if rt is not None else None

    def teleop_gate_open(self) -> bool:
        """EpisodeRecorder gate (录制线程调用): software_teleop 下 = TeleopGate (RUNNING + teleop 拍); 未连接 -> False。"""
        rt = self._rt
        return bool(rt is not None and rt.rig.gate())

    def teleop_health(self) -> dict:
        """Health 页 / 侧边栏用: 模式 / 安全态 / 控制环频率 / 自动识别的通道。"""
        out = {"mode": self.collect_mode, "profile": self.collect_profile, "running": False}
        rt = self._rt
        if rt is None:
            return out
        obs, now = rt.obs, self.clock.now()
        last = obs.last
        out.update({
            "running": self.teleop_running(),
            "status": rt.status,
            "safety_mode": rt.rig.safety_mode,
            "source": getattr(last, "source", None),
            "loop_hz": obs.hz,
            "loop_hz_target": float(rt.profile.control.hz),
            "backend": rt.profile.control.backend,
            "ticks": obs.n,
            "tick_age_ms": (now - obs.t_last) * 1000 if obs.t_last is not None else -1,
            "channels": dict(rt.channels),
            "run_dir": str(getattr(rt.record, "dir", "")),
            "dataset_fps": self.dataset_fps(),
        })
        return out

    def _connect_linkage(self) -> bool:
        self._set_state("connecting")
        try:
            from realstack.apps.collect import ReadOnlyNero
            from realstack.hw.nero.can_sniffer import NeroLeaderArm, make_sniffer
            from realstack.hw.session import HardwareSession

            cfg = self._hw_cfg()
            nero = ReadOnlyNero(cfg, self.clock, sdk_factory=self._robot_factory,
                                say=lambda msg: self.error_occurred.emit("init_effector_failed", msg))
            cams = {"high": self._camera_factory("high", int(self.cam_high_idx), self.clock),
                    "wrist": self._camera_factory("wrist", int(self.cam_wrist_idx), self.clock)}
            session = HardwareSession(nero, None, cams, can_key=(cfg.can_interface, cfg.can_channel))
            session.__enter__()          # 只读 connect (+ init_effector) + 开相机; 失败时自己收拾
            self._nero, self._session = nero, session
            sniffer = make_sniffer(cfg, self.clock, arm=nero)   # 每次新建 (_ctx 缓存)
            sniffer.start()
            self.can = sniffer
            self._leader = NeroLeaderArm(sniffer, stale_s=self.stale_s)
            self._cams = {k: CamAdapter(c, k, self.clock, self._to_mono) for k, c in cams.items()}
            self.cam_high, self.cam_wrist = self._cams["high"], self._cams["wrist"]
            self._set_state("connected")
            self._can_disconnected_latch = False
            self._request_start_timers.emit()
            return True
        except Exception as e:  # noqa: BLE001
            self.error_occurred.emit("connect_failed", repr(e))
            self.disconnect()
            self._set_state("error")
            return False

    def disconnect(self):
        """释放句柄, **永不 robot.disconnect** (spec §3)。顺序: 停嗅探 (摘 SDK 回调) → 关相机 → 丢臂句柄。
        software_teleop: 先停控制循环 (request_stop + join), 再同顺序释放 (rig.close)。"""
        self._request_stop_timers.emit()
        self._can_disconnected_latch = False
        had_teleop = self._rt is not None
        try:
            self._teardown_software()
        except Exception as e:  # noqa: BLE001
            self.error_occurred.emit("teardown_teleop", repr(e))
        if had_teleop:   # 嗅探器 / 相机已由 rig.close 释放
            self.can = None
        try:
            if self.can is not None:
                self.can.stop()
        except Exception as e:  # noqa: BLE001
            self.error_occurred.emit("teardown_can", repr(e))
        try:
            if self._session is not None:
                self._session.__exit__(None, None, None)   # 关相机 (收集错误) + nero.release (不 disconnect)
        except Exception as e:  # noqa: BLE001
            self.error_occurred.emit("teardown_session", repr(e))
        self._nero = self._session = self._leader = None
        self.can = self.cam_wrist = self.cam_high = None
        self._cams = {}
        self._set_state("disconnected")

    def reconnect(self) -> bool:
        """= 释放 + 重建实例 (SDK robot 复用, 不 disconnect / 不重开 USB-CAN, 故不用旧的 0.5 s 等待)。"""
        self.disconnect()
        return self.connect()

    # ------------------------------------------------------------------ 读数
    def get_leader_snapshot(self):
        s = self.can
        if s is None:
            ld = self._leader if self._rt is not None else None   # software_teleop 无嗅探器 (测试替身主臂)
            if ld is None:
                return None
            try:
                st = ld.read()
            except HardwareError:
                return None
            return leader_snapshot_from(st, st.t_capture, self._to_mono)
        st = s.leader()
        if st is None:
            return None
        g_age = s.age("leader_gripper")
        grip_t = self.clock.now() - g_age if np.isfinite(g_age) else None
        return leader_snapshot_from(st, grip_t, self._to_mono)

    def get_follower_snapshot(self):
        rt = self._rt
        if rt is not None:   # software_teleop: 从臂 = 控制循环最后一拍的实测 state (GUI 线程不读硬件)
            last = rt.obs.last
            if last is None:
                return None
            ts = self._to_mono(rt.obs.t_last)
            q = [float(x) for x in rad2deg(np.asarray(last.state_q, dtype=np.float64))]
            return FollowerSnapshot(joints_deg=q, ts=ts, joint_seen_ts=[ts] * 7, frame_count=int(rt.obs.n))
        s = self.can
        if s is None:
            return None
        st = s.follower()
        return follower_snapshot_from(st, self._to_mono) if st is not None else None

    def get_follower_gripper_mm(self):
        rt = self._rt
        if rt is not None:
            last = rt.obs.last
            g = getattr(last, "state_grip", None) if last is not None else None
            return float(m2mm(g)) if g is not None and np.isfinite(g) else None
        nero = self._nero
        if nero is None:
            return None
        g = nero.read_gripper()
        return float(m2mm(g)) if g is not None else None

    def get_cam_wrist_snapshot(self):
        return self.cam_wrist.snapshot() if self.cam_wrist else None

    def get_cam_high_snapshot(self):
        return self.cam_high.snapshot() if self.cam_high else None

    def read_follower_state(self) -> ArmState:
        """realstack 录制用从臂实测 (rad / m): 关节 = 嗅探 0x251-0x257 (陈旧 / 从未收齐 → HardwareReadError),
        夹爪 = SDK 读数 (读不到 None → 该帧被 FollowerGripperGuard 拒收 "follower_gripper_missing", 不写盘;
        不回退主臂 = 不 copycat)。= LinkageRig.follower。
        software_teleop: = realstack.apps.collect.follower_reader (arm.read + 夹爪读数, = CLI)。"""
        if self.is_software_teleop:
            rt = self._rt
            if rt is None:
                raise HardwareReadError("从臂未连接 (软件遥操未运行)")
            return rt.follower_read()
        s, nero = self.can, self._nero
        if s is None or nero is None:
            raise HardwareReadError("从臂未连接")
        st = s.follower()
        if st is None:
            raise HardwareReadError("从臂关节帧从未收齐 (0x251-0x257)")
        age = s.age("follower")
        if age > self.stale_s:
            raise HardwareReadError(f"从臂关节读数陈旧: age={age * 1000:.0f} ms")
        return ArmState(q=np.asarray(st.value.q, np.float64), gripper=nero.read_gripper(), status={})

    # ------------------------------------------------------------------ 内部
    def _set_state(self, s):
        self._state = s
        self.state_changed.emit(s)

    def can_health(self) -> dict:
        """CAN 健康 (旧 CanStreamer.health() 同键)。software_teleop: 主臂键取主臂单独总线的嗅探器 (或主臂读数),
        从臂键取控制循环 (从臂不在主臂总线上, 嗅探器看不到从臂帧)。"""
        if self._rt is None:
            return self.can.health() if self.can else {}
        rt = self._rt
        h = dict(self.can.health()) if self.can is not None else {}
        if self.can is None:
            try:
                st = self._leader.read()
                h["leader_joints_alive"] = True
                h["leader_joints_age_ms"] = (self.clock.now() - st.t_capture) * 1000
            except Exception:  # noqa: BLE001
                h["leader_joints_alive"] = False
                h["leader_joints_age_ms"] = -1
            h.setdefault("disconnected", False)
        age = (self.clock.now() - rt.obs.t_last) * 1000 if rt.obs.t_last is not None else -1
        h["follower_joints_age_ms"] = age
        h["follower_joints_alive"] = bool(0 <= age < 500 and self.teleop_running())
        h["follower_frame_count"] = int(rt.obs.n)
        h.setdefault("frame_count", int(rt.obs.n))
        return h

    def _emit_health(self):
        if not self.is_connected():
            return
        h = {
            "can": self.can_health(),
            "cam_wrist": self.cam_wrist.health() if self.cam_wrist else {},
            "cam_high": self.cam_high.health() if self.cam_high else {},
        }
        if self.is_software_teleop:
            h["teleop"] = self.teleop_health()
        self.health_update.emit(h)

    def _tick_cam_reconnect(self):
        if not self.is_connected():
            return
        for name, cam in (("wrist", self.cam_wrist), ("high", self.cam_high)):
            if cam is not None and cam.take_reconnected():
                self.cam_reconnected.emit(name)
                self.error_occurred.emit(f"cam_{name}_recovered", "auto-reopened")

    def _tick_can_detect(self):
        if not self.is_connected() or self.can is None:
            return
        try:
            disc = self.can.is_disconnected()
        except Exception as e:  # noqa: BLE001
            self.error_occurred.emit("can_detect_raised", repr(e))
            return
        if disc and not self._can_disconnected_latch:
            self._can_disconnected_latch = True
            self.error_occurred.emit("can_died", "USB-CAN 断开, 请检查适配器并点 '🔁 重连'")
            self.can_disconnected.emit()
        elif (not disc) and self._can_disconnected_latch:
            self._can_disconnected_latch = False
            self.can_reconnected.emit()


__all__ = ["RealstackHardwareManager", "LeaderSnapshot", "FollowerSnapshot", "FrameSnapshot",
           "CamAdapter", "KeyQueue", "leader_snapshot_from", "follower_snapshot_from",
           "SOFTWARE_TELEOP", "FIRMWARE_LINKAGE", "COLLECT_MODES", "DEFAULT_COLLECT_MODE",
           "COLLECT_PROFILES", "DEFAULT_COLLECT_PROFILE"]

"""硬件生命周期管理: 连接/断开/health snapshot."""
import sys
from pathlib import Path
from PyQt6.QtCore import QObject, pyqtSignal, QTimer

# 让 import data_pipeline 工作
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from data_pipeline.core.can_streamer import CanStreamer
from data_pipeline.core.cam_streamer import CamStreamer


def _create_robot(can_channel: str):
    """单独函数方便 mock."""
    from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.V112,
        interface="agx_cando",
        channel=can_channel,
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    return robot


class HardwareManager(QObject):
    state_changed = pyqtSignal(str)        # 'disconnected'/'connecting'/'connected'/'error'
    health_update = pyqtSignal(dict)
    error_occurred = pyqtSignal(str, str)  # category, detail
    # C1: cam 自动重连成功 → 状态栏可以提示一下 (可选订阅)
    cam_reconnected = pyqtSignal(str)      # name = 'wrist' / 'high'
    # C2: CAN 物理离线检测 (第一版不做自动重连, 让用户手动按 sidebar 的重连按钮)
    can_disconnected = pyqtSignal()
    # P1-3: CAN 自己从断开恢复 (latch True→False) → emit 一次, UI 可以 toast 提示
    # "CAN 已恢复". 与 can_disconnected 一样是边沿触发, 不会刷屏.
    can_reconnected = pyqtSignal()
    # 2026-06-05: QTimer 必须在主线程 start,connect() 跑在 _HwConnectThread 子线程
    # 直接 start timer 会 "QObject::startTimer: Timers cannot be started from another thread"
    # → emit 这个 signal, main_window 接到后在主线程 _start_watchdog_timers
    _request_start_timers = pyqtSignal()
    _request_stop_timers = pyqtSignal()

    # C1/C2 watchdog 周期 (ms)
    CAM_RECONNECT_INTERVAL_MS = 5000   # 5s 一次, 不要更频, Windows DSHOW 重开开销大
    CAN_DETECT_INTERVAL_MS = 10000     # 10s 一次, 只是检测 + 状态广播

    def __init__(self, can_channel="0", cam_wrist_idx=1, cam_high_idx=0):
        super().__init__()
        self.can_channel = can_channel
        self.cam_wrist_idx = cam_wrist_idx
        self.cam_high_idx = cam_high_idx

        self.robot = None
        self.effector = None   # v7: AGX 夹爪句柄, 读 follower 真实开合 (state.grip)
        self.can = None
        self.cam_wrist = None
        self.cam_high = None
        self._state = "disconnected"
        # C2: 边沿触发 — 仅在 False → True 翻转时 emit can_disconnected,
        # 避免每 10s timer 都重复 emit 把 UI 刷屏
        self._can_disconnected_latch = False

        self._health_timer = QTimer()
        self._health_timer.setInterval(1000)
        self._health_timer.timeout.connect(self._emit_health)

        # C1: cam reopen watchdog
        self._cam_reconnect_timer = QTimer()
        self._cam_reconnect_timer.setInterval(self.CAM_RECONNECT_INTERVAL_MS)
        self._cam_reconnect_timer.timeout.connect(self._tick_cam_reconnect)

        # C2: CAN disconnected detect watchdog
        self._can_detect_timer = QTimer()
        self._can_detect_timer.setInterval(self.CAN_DETECT_INTERVAL_MS)
        self._can_detect_timer.timeout.connect(self._tick_can_detect)

        # 2026-06-05: connect() 跑在 _HwConnectThread 子线程, 不能直接 timer.start();
        # 通过 signal 让主线程接到再 start, Qt.QueuedConnection 自动跨线程派发
        from PyQt6.QtCore import Qt as _Qt
        self._request_start_timers.connect(self._start_watchdog_timers, _Qt.ConnectionType.QueuedConnection)
        self._request_stop_timers.connect(self._stop_watchdog_timers, _Qt.ConnectionType.QueuedConnection)

    def _start_watchdog_timers(self):
        """主线程 slot — 由 connect() 通过 signal 触发."""
        self._health_timer.start()
        self._cam_reconnect_timer.start()
        self._can_detect_timer.start()

    def _stop_watchdog_timers(self):
        """主线程 slot — 由 disconnect() 通过 signal 触发."""
        self._health_timer.stop()
        self._cam_reconnect_timer.stop()
        self._can_detect_timer.stop()

    def is_connected(self) -> bool:
        return self._state == "connected"

    def connect(self) -> bool:
        if self._state == "connected":
            return True
        self._set_state("connecting")
        try:
            self.robot = _create_robot(self.can_channel)
            # v7 causal-confusion 根治: 初始化夹爪句柄, 录制时读 follower 真实开合 mm
            # 作 state.grip (≠ action 的 leader 命令)。实测无需 enable —
            # grip_master_slave_check.py 验证: slave 主从态下 get_gripper_status 可读,
            # follower 滞后 leader ±31mm, 零扰动主从跟随。失败不致命 (兜底 leader)。
            try:
                self.effector = self.robot.init_effector(
                    self.robot.OPTIONS.EFFECTOR.AGX_GRIPPER
                )
            except Exception as e:
                self.effector = None
                self.error_occurred.emit("init_effector_failed", repr(e))
            bus = self.robot._ctx.get_comm().recv_bus
            self.can = CanStreamer(bus)
            self.can.start()
            self.cam_wrist = CamStreamer(self.cam_wrist_idx, name="wrist", fps=30)
            self.cam_wrist.start()
            self.cam_high = CamStreamer(self.cam_high_idx, name="high", fps=30)
            self.cam_high.start()
            self._set_state("connected")
            # QTimer 必须在主线程 start - emit signal 让主线程接到再启
            self._can_disconnected_latch = False
            self._request_start_timers.emit()
            return True
        except Exception as e:
            self.error_occurred.emit("connect_failed", repr(e))
            self.disconnect()
            self._set_state("error")
            return False

    def disconnect(self):
        # --- 硬件 teardown(2026-06-05 重写)---
        #
        # 关键事实(读 SDK 源):
        #   * pyAgxArm.DriverContext 自己有 _read_loop 调 comm.recv() 持续读 bus,
        #     与我们的 CanStreamer reader **并行抢同一根 bus** — race 元凶
        #   * comm.recv() 默认 timeout 较长,SDK 的 stop_th join 1s 经常超时,
        #     read_th 还活着时 bus 被关 → 段错误潜在
        #   * pyAgxArm.CanComm.close() 内部 try shutdown recv_bus + send_bus,
        #     recv_bus is send_bus(同一对象)→ 一次 close() 等于 double shutdown
        #
        # 干净 teardown 流程:
        #   1) cam 释放(独立 USB cam,无 CAN race)
        #   2) **先停我们的 CanStreamer**(join 1s) — 让我们的 reader 先退,
        #      减少 SDK read_loop 关 bus 时与我们 reader 撞悬空 handle
        #   3) robot.disconnect() 走 ctx.shutdown(join_timeout=2.0) →
        #      stop_th 停 SDK read_loop + comm.close 关 bus (我们不再插手)
        #   4) 不再主动 bus.shutdown(),让 SDK 自己关 — 它知道怎么关自己的 bus
        self._request_stop_timers.emit()
        self._can_disconnected_latch = False

        # 1) cam 先释放(独立资源,无 CAN race)
        for label, cam in (("cam_wrist", self.cam_wrist), ("cam_high", self.cam_high)):
            try:
                if cam is not None:
                    cam.stop()
            except Exception as e:
                self.error_occurred.emit(f"teardown_{label}", repr(e))

        # 2) 我们的 CanStreamer reader 先退出
        try:
            if self.can is not None:
                self.can.stop()
        except Exception as e:
            self.error_occurred.emit("teardown_can", repr(e))

        # 3) robot.disconnect 走 ctx.shutdown — 让 SDK 自己关 read_loop + bus
        try:
            if self.robot is not None:
                self.robot.disconnect(join_timeout=2.0)
        except Exception as e:
            self.error_occurred.emit("teardown_robot", repr(e))

        self.robot = self.can = self.cam_wrist = self.cam_high = self.effector = None
        self._set_state("disconnected")

    def reconnect(self) -> bool:
        import time
        self.disconnect()
        # disconnect 关 USB-CAN handle 后, Windows candleLight 驱动 + SDK
        # 需要短暂 sleep 真释放设备. 实测 (test_reconnect.py) 0.5s 已足够。
        time.sleep(0.5)
        return self.connect()

    def get_leader_snapshot(self):
        return self.can.leader_snapshot() if self.can else None

    def get_follower_snapshot(self):
        return self.can.follower_snapshot() if self.can else None

    def get_follower_gripper_mm(self):
        """读 follower 真实夹爪开合 mm (SDK get_gripper_status, 单位 m→mm).

        v7: 用作 recorder 的 state.grip — 与 action 的 leader 命令天然有主从跟随差
        (实测 ±数十 mm) → 破 causal-confusion copycat (旧版两者都 = leader.gripper_mm
        完全相同, 模型只复读不学视觉)。同步读 (与帧对齐, 无 skew); 读不到返回 None.
        """
        eff = self.effector
        if eff is None:
            return None
        try:
            gs = eff.get_gripper_status()
            if gs is not None and getattr(gs, "msg", None) is not None:
                return float(gs.msg.value) * 1000.0
        except Exception:
            return None
        return None

    def get_cam_wrist_snapshot(self):
        return self.cam_wrist.snapshot() if self.cam_wrist else None

    def get_cam_high_snapshot(self):
        return self.cam_high.snapshot() if self.cam_high else None

    def _set_state(self, s):
        self._state = s
        self.state_changed.emit(s)

    def _emit_health(self):
        if not self.is_connected():
            return
        h = {
            "can": self.can.health() if self.can else {},
            "cam_wrist": self.cam_wrist.health() if self.cam_wrist else {},
            "cam_high": self.cam_high.health() if self.cam_high else {},
        }
        self.health_update.emit(h)

    # ------------------------------------------------------------------
    # C1: cam 自动重连 (5s 一次)
    # ------------------------------------------------------------------
    def _tick_cam_reconnect(self):
        """Watchdog: 任一 cam is_disconnected → 主线程调 try_reopen.

        try_reopen 同步阻塞 (open + 30 帧 warmup ~= 1s), 但跑在 QTimer 主线程
        的影响小于 5s 一次 timer 跑满 5s, 可接受。"""
        if not self.is_connected():
            return
        for name, cam in (("wrist", self.cam_wrist), ("high", self.cam_high)):
            if cam is None or not cam.is_disconnected():
                continue
            try:
                ok = cam.try_reopen()
            except Exception as e:
                ok = False
                self.error_occurred.emit(f"cam_{name}_reopen_raised", repr(e))
            if ok:
                self.cam_reconnected.emit(name)
                self.error_occurred.emit(f"cam_{name}_recovered", "auto-reopened")
            # 失败不刷 error_occurred (会被下一轮 5s timer 继续重试,
            # 日志刷屏没意义);只在 cam_streamer 内部 print 一行

    # ------------------------------------------------------------------
    # C2: CAN 物理离线检测 (10s 一次, 不自动重连)
    # ------------------------------------------------------------------
    def _tick_can_detect(self):
        """Watchdog: CAN bus > 5s 没收到任何帧 → emit can_disconnected (边沿触发).

        自动 reconnect 复杂 (bus 归 robot 持有, 需要 robot.disconnect → _create_robot
        → 新 CanStreamer(bus)), 第一版只检测 + UI 提示, 用户手动按 sidebar
        '重连' 按钮走 hw.reconnect 全套。"""
        if not self.is_connected() or self.can is None:
            return
        try:
            disc = self.can.is_disconnected()
        except Exception as e:
            self.error_occurred.emit("can_detect_raised", repr(e))
            return
        if disc and not self._can_disconnected_latch:
            self._can_disconnected_latch = True
            self.error_occurred.emit("can_died", "USB-CAN 断开, 请检查适配器并点 '🔁 重连'")
            self.can_disconnected.emit()
        elif (not disc) and self._can_disconnected_latch:
            # CAN 自己恢复了 (理论上 USB-CAN 没人 re-init bus 不会恢复, 但保险起见 reset latch)
            # P1-3: emit can_reconnected 让 UI 提示用户可继续录制
            self._can_disconnected_latch = False
            self.can_reconnected.emit()

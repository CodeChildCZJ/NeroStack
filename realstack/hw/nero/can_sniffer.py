"""CAN 被动嗅探 (主臂 0x155-0x159/0x170 + 从臂 0x251-0x257) + NERO 主臂驱动, 注册名 "nero_can" (leader)。

对标: data_pipeline/core/can_streamer.py (CanStreamer, @3f3693e, 冻结副本 tests/legacy_ref/can_streamer.py) 的
     解码设计; ros2_control 的 state interface (只读, 带时间戳); python-can Notifier/Listener 思路
     (sdk_bus 模式 = 挂进 pyAgxArm 自己的帧分发器, 同 pyAgxArm effector/revo2_touch/libstark_bridge.py 的做法)。
差异:
  - **两种取帧方式**:
    * sdk_bus (默认, 与 SDK 共存): **不开 recv 线程, 不碰总线**; 向 pyAgxArm DriverContext 注册帧回调
      (`robot._ctx.register_parser_packet_fun(cb)`, cb(msg: can.Message) 在 SDK 自己的 _read_loop 线程里
      被调用)。原因: agx_cando 的 recv 是"共享队列 + 唤醒一个等待者", 每帧只给一个读者; 旧 CanStreamer
      另起线程 recv 同一根 bus 会抢走 SDK 约一半反馈 (关节/力矩/状态/夹爪/一次性应答, 旧 docstring 的
      BLOCKER 2), 旧代码只因采集期纯只读才没出事, 而遥操/干预要经 SDK 下发命令。
      回调永不抛 (SDK _read_loop 遇异常会 re-raise 杀掉 SDK 读线程, CanCommImpl.recv 还会关总线):
      整个回调体 try/except, 异常计入 callback_errors() / last_error() 后吞掉。
      SDK 无注销 API: stop() 先置 _active=False (回调立即变 no-op), 再以"整表换新"方式把回调从
      _parser_packet_fun_list 拿掉 (SDK 读线程正在遍历的是旧表对象, 不会因原地删除而跳帧)。
    * standalone (纯采集, 无 SDK): 本对象自开并拥有总线, 用自己的 recv 线程 (= 旧 CanStreamer)。
  - 解码输出 SI (rad / m), 与旧 _decode_* 逐值一致 (换回 deg/mm 后 atol 1e-9, 见 test_can_sniffer.py)。
    以旧**代码**为准 (big-endian int32); 旧模块 docstring 写的 int16 LE 是错的。
  - 短帧: 旧 0x159 返回 −1 mm 并刷新 gripper_ts, 旧 0x155-0x170 短帧不改值但仍刷新 joints_ts; 新代码短帧
    → 解码 None, **不改值也不刷新任何时间戳** (坏帧不能让陈旧检测误以为主臂还活着, Review Focus 2)。
  - 时间来自注入的 Clock (测试用 FakeClock), 旧代码写死 time.monotonic。
  - leader()/follower(): 7 轴中任一从未收到 → None (旧代码返回补零的快照); t_capture = 7 轴里**最旧**
    那一帧的时间 (保守: 任一帧 ID 停发即算陈旧), 旧 joints_ts = 最新任一帧。
  - NeroLeaderArm.read(): 关节或夹爪 age > stale_s / 从未有 → HardwareReadError, 不把最后读数当有效值无限转发。
  - 总线所有权: provider 惰性调用一次; 不拥有的总线 stop() 绝不关; owns_bus=True (standalone) 时 stop()
    在 recv 线程确认退出后才 shutdown (旧代码从不自开总线)。start()/stop() 幂等。
  - 收帧线程 (SDK 读线程或本对象 recv 线程) 只写本对象内锁保护的最新值槽, 不碰 SafetyState /
    FaultCounter / sink; recv 抛异常只记 last_error 并退避后继续 (旧线程会直接死掉且无人知晓)。
  - python-can 仅在 bus_standalone 内 import (hw.nero 包导入不强依赖 python-can)。
"""
from __future__ import annotations

import math
import threading
from typing import Any, Callable

import numpy as np

from realstack.core.clock import Clock
from realstack.core.errors import HardwareError, HardwareReadError
from realstack.core.types import ArmState, Stamped
from realstack.hw.base import leader_registry

CAN_BITRATE = 1_000_000           # NERO 固定 1 Mbps (= pyAgxArm create_can_comm_config 默认)
RECV_TIMEOUT_S = 0.05             # = 旧 CanStreamer
JOIN_TIMEOUT_S = 1.0              # = 旧 CanStreamer.stop
ALIVE_WINDOW_S = 0.5              # = 旧 health() 的 *_joints_alive 判据

LEADER_PAIR_IDS = {0x155: (0, 1), 0x156: (2, 3), 0x157: (4, 5)}
LEADER_SINGLE_ID = 0x170          # J7
LEADER_GRIPPER_ID = 0x159
FOLLOWER_JOINT_IDS = {0x251 + i: i for i in range(7)}


# ---------------------------------------------------------------------------
# 纯解码函数 (与 legacy _decode_* 一一对应, SI 输出)
# ---------------------------------------------------------------------------
def _be_i32(b: bytes) -> int:
    return int.from_bytes(b, "big", signed=True)


def decode_leader_pair(data: bytes) -> tuple[float, float] | None:
    """0x155/156/157: byte 0-3 / 4-7 BE int32 millideg → (rad, rad)。< 8 字节 → None (旧: 不更新)。"""
    if len(data) < 8:
        return None
    return math.radians(_be_i32(data[0:4]) * 0.001), math.radians(_be_i32(data[4:8]) * 0.001)


def decode_leader_single(data: bytes) -> float | None:
    """0x170 (J7): byte 0-3 BE int32 millideg → rad。< 4 字节 → None (旧: 不更新)。"""
    if len(data) < 4:
        return None
    return math.radians(_be_i32(data[0:4]) * 0.001)


def decode_gripper_0x159(data: bytes) -> float | None:
    """0x159: (b1<<16 | b2<<8 | b3) / 1000 mm → m。< 4 字节 → None (旧: −1 mm)。"""
    if len(data) < 4:
        return None
    raw = (data[1] << 16) | (data[2] << 8) | data[3]
    return raw / 1000.0 / 1000.0


def decode_follower_0x25x(data: bytes) -> float | None:
    """0x251-0x257: byte 4-7 BE int32 mrad → rad。< 8 字节 → None (= 旧)。"""
    if len(data) < 8:
        return None
    # 必须写成 `mrad * 0.001` (与旧 `mrad * 0.001 * R2D` 同一运算顺序): 乘 R2D 后与旧代码逐位相等;
    # 写成 `mrad / 1000` 约 12% 的值会差 1 ULP (P3 T3 review 实测)。
    return _be_i32(data[4:8]) * 0.001


# ---------------------------------------------------------------------------
# 嗅探器
# ---------------------------------------------------------------------------
class _Slot:
    """一侧 (主/从) 的最新值槽; 只在 CanSniffer._lock 下读写。"""

    def __init__(self):
        self.q = [0.0] * 7
        self.seen = [0.0] * 7          # 每轴最近一帧时间; 0 = 从未
        self.ever = [False] * 7
        self.last = 0.0                # 最近任一关节帧时间
        self.any = False
        self.seq = 0
        self.grip: float | None = None
        self.grip_t = 0.0
        self.grip_ever = False


class CanSniffer:
    """被动嗅探, 只读从不发送。恰好给一个来源:
    - ``ctx_provider`` (sdk_bus): 返回 pyAgxArm DriverContext, start() 时注册帧回调, 不开线程不碰总线;
    - ``bus_provider`` (standalone / 测试): 返回 python-can 总线, start() 起本对象 recv 线程。
    """

    def __init__(self, bus_provider: Callable[[], Any] | None, clock: Clock, disconnect_age_s: float = 5.0,
                 owns_bus: bool = False, *, ctx_provider: Callable[[], Any] | None = None):
        if (bus_provider is None) == (ctx_provider is None):
            raise ValueError("CanSniffer: bus_provider 与 ctx_provider 必须且只能给一个")
        if ctx_provider is not None and owns_bus:
            raise ValueError("CanSniffer: sdk_bus (ctx_provider) 模式不拥有总线")
        self._provider = bus_provider
        self._ctx_provider = ctx_provider
        self.clock = clock
        self.disconnect_age_s = float(disconnect_age_s)
        self.owns_bus = owns_bus
        self._bus: Any = None
        self._ctx: Any = None
        self._active = False           # sdk_bus 回调闸门; False → 回调 no-op
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._leader = _Slot()
        self._follower = _Slot()
        self._frame_count = 0
        self._start_ts = 0.0
        self._last_recv_ts = 0.0
        self._last_error: str | None = None
        self._cb_errors = 0
        self._recv_failed = False      # 只由读线程 (poll_once 调用方) 读写
        self._closed = False

    @property
    def mode(self) -> str:
        return "sdk_hook" if self._ctx_provider is not None else "bus_reader"

    # --- 生命周期 ---
    def _get_bus(self):
        if self._provider is None:
            raise HardwareError("CanSniffer(sdk_bus) 不读总线: 帧由 SDK 分发器回调送入")
        if self._bus is None:
            if self._closed:
                raise HardwareError("CanSniffer 已关闭 (owns_bus), 需重建实例")
            self._bus = self._provider()
        return self._bus

    def mark_started(self) -> None:
        """记启动时刻 (uptime / 启动期 disconnected 判定); start() 自动调用。"""
        now = self.clock.now()
        with self._lock:
            self._start_ts = now
            self._last_recv_ts = now

    def start(self) -> None:
        """幂等: 已在运行则不做任何事。"""
        if self._ctx_provider is not None:
            if self._active:
                return
            if self._ctx is None:
                self._ctx = self._ctx_provider()
            self.mark_started()
            self._active = True
            if self._on_sdk_frame not in self._ctx._parser_packet_fun_list:
                self._ctx.register_parser_packet_fun(self._on_sdk_frame)
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._get_bus()
        self.mark_started()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="CanSniffer")
        self._thread.start()

    def stop(self) -> None:
        """幂等。sdk_bus: 关闸门 + 从 SDK 回调表摘除 (不碰总线)。bus_reader: 停 recv 线程 (等其退出);
        只有 owns_bus 时才 shutdown 总线, 且只在线程确认退出后。"""
        if self._ctx_provider is not None:
            self._active = False
            ctx = self._ctx
            if ctx is not None:
                # 整表换新 (不原地 remove): SDK 读线程正在 for 遍历的旧表不受影响, 不会跳过其它回调
                ctx._parser_packet_fun_list = [c for c in ctx._parser_packet_fun_list if c != self._on_sdk_frame]
            return
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=JOIN_TIMEOUT_S)
            if t.is_alive():
                with self._lock:
                    self._last_error = "reader thread did not exit in 1s; bus left open"
                return                 # 线程还卡在 recv: 关总线会让它拿悬空句柄
            self._thread = None
        if self.owns_bus and self._bus is not None:
            bus, self._bus = self._bus, None
            self._closed = True
            try:
                bus.shutdown()
            except Exception as e:  # noqa: BLE001 — 关闭失败只记录
                with self._lock:
                    self._last_error = f"bus.shutdown: {e!r}"

    def reader_alive(self) -> bool:
        """正在收帧: sdk_bus = 回调已挂且闸门开; bus_reader = recv 线程活着。"""
        if self._ctx_provider is not None:
            return self._active
        return self._thread is not None and self._thread.is_alive()

    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def callback_errors(self) -> int:
        """sdk_bus 回调里被吞掉的异常次数 (回调绝不向 SDK 读线程抛)。"""
        with self._lock:
            return self._cb_errors

    def _on_sdk_frame(self, msg) -> None:
        """pyAgxArm DriverContext 帧回调: cb(msg: can.Message), 在 SDK _read_loop 线程调用; 永不抛。"""
        try:
            if not self._active or msg is None or getattr(msg, "is_error_frame", False):
                return
            self.feed(msg.arbitration_id, bytes(msg.data))
        except Exception as e:  # noqa: BLE001 — 抛给 SDK 会杀掉其读线程并关总线
            try:
                with self._lock:
                    self._cb_errors += 1
                    self._last_error = f"sdk callback: {e!r}"
            except Exception:  # noqa: BLE001
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self.poll_once(RECV_TIMEOUT_S) and self._recv_failed:
                self._stop.wait(RECV_TIMEOUT_S)   # recv 出错: 退避后重试, 不忙等

    # --- 收帧 ---
    def poll_once(self, timeout: float = RECV_TIMEOUT_S) -> bool:
        """收一帧并处理; 返回是否收到 (非错误帧)。测试可在主线程直接调用。sdk_bus 模式 → HardwareError。"""
        bus = self._get_bus()          # 配置错误 (hook 模式 / 已关闭) 直接抛, 不当作 recv 抖动吞掉
        try:
            m = bus.recv(timeout=timeout)
        except Exception as e:  # noqa: BLE001 — USB 抖动等, 记录后继续
            with self._lock:
                self._last_error = f"recv: {e!r}"
            self._recv_failed = True
            return False
        self._recv_failed = False
        if m is None or getattr(m, "is_error_frame", False):
            return False
        self.feed(m.arbitration_id, bytes(m.data))
        return True

    def feed(self, aid: int, data: bytes) -> None:
        """处理一帧 (纯解码在锁外, 写槽在锁内)。"""
        now = self.clock.now()
        if aid in LEADER_PAIR_IDS:
            v, kind = decode_leader_pair(data), "pair"
        elif aid == LEADER_SINGLE_ID:
            v, kind = decode_leader_single(data), "single"
        elif aid == LEADER_GRIPPER_ID:
            v, kind = decode_gripper_0x159(data), "grip"
        elif aid in FOLLOWER_JOINT_IDS:
            v, kind = decode_follower_0x25x(data), "follower"
        else:
            v, kind = None, None
        with self._lock:
            self._frame_count += 1             # = 旧: 任何非错误帧都计数 (含未识别 ID)
            self._last_recv_ts = now
            if v is None:
                return
            L = self._leader
            if kind == "pair":
                a, b = LEADER_PAIR_IDS[aid]
                self._set(L, a, v[0], now)
                self._set(L, b, v[1], now)
            elif kind == "single":
                self._set(L, 6, v, now)
            elif kind == "grip":
                L.grip, L.grip_t, L.grip_ever = v, now, True
            else:
                self._set(self._follower, FOLLOWER_JOINT_IDS[aid], v, now)

    @staticmethod
    def _set(slot: _Slot, j: int, v: float, now: float) -> None:
        slot.q[j], slot.seen[j], slot.ever[j] = v, now, True
        slot.last, slot.any = now, True
        slot.seq += 1

    # --- 读数 ---
    @staticmethod
    def _stamped(slot: _Slot, with_grip: bool) -> Stamped[ArmState] | None:
        if not all(slot.ever):
            return None
        grip = slot.grip if (with_grip and slot.grip_ever) else None
        return Stamped(value=ArmState(q=np.asarray(slot.q, dtype=np.float64), gripper=grip, status={}),
                       t_capture=min(slot.seen), t_receive=slot.last, seq=slot.seq)

    def leader(self) -> Stamped[ArmState] | None:
        """主臂 7 轴 rad + 夹爪 m (夹爪从未收到 → gripper=None); 任一关节从未收到 → None。"""
        with self._lock:
            return self._stamped(self._leader, with_grip=True)

    def follower(self) -> Stamped[ArmState] | None:
        """从臂 7 轴 rad (CAN 不含从臂夹爪, gripper=None); 任一关节从未收到 → None。"""
        with self._lock:
            return self._stamped(self._follower, with_grip=False)

    def age(self, which: str) -> float:
        """which ∈ {"leader", "leader_gripper", "follower"}; 关节取 7 轴最旧一帧; 从未收到 → inf。"""
        now = self.clock.now()
        with self._lock:
            if which == "leader_gripper":
                return now - self._leader.grip_t if self._leader.grip_ever else math.inf
            if which in ("leader", "follower"):
                s = self._leader if which == "leader" else self._follower
                return now - min(s.seen) if all(s.ever) else math.inf
        raise ValueError(f"age(): 未知读数 {which!r}, 可选 leader / leader_gripper / follower")

    def _disconnected_locked(self, now: float) -> bool:
        last = self._last_recv_ts or self._start_ts
        return bool(last) and (now - last) > self.disconnect_age_s

    def is_disconnected(self) -> bool:
        """= 旧 is_disconnected: disconnect_age_s 内没收到任何有效帧 (启动期以 start 时刻起算)。"""
        now = self.clock.now()
        with self._lock:
            return self._disconnected_locked(now)

    def health(self) -> dict:
        """键与旧 CanStreamer.health() 相同; age 单位 ms, 从未收到 → -1。
        注意: 短帧 (解码 None) 只计 frame_count / last_recv, **不刷新** leader_joints_age_ms /
        leader_gripper_age_ms (旧代码短帧也会刷新 joints_ts / gripper_ts)。"""
        now = self.clock.now()

        def age_ms(t, have):
            return (now - t) * 1000 if have else -1

        def alive(s: _Slot):  # = 旧: 7 轴都见过且每轴 < 0.5 s
            return all(s.ever) and all((now - t) < ALIVE_WINDOW_S for t in s.seen)

        with self._lock:
            L, F = self._leader, self._follower
            return {
                "uptime_s": now - self._start_ts,
                "frame_count": self._frame_count,
                "leader_joints_age_ms": age_ms(L.last, L.any),
                "leader_gripper_age_ms": age_ms(L.grip_t, L.grip_ever),
                "follower_joints_age_ms": age_ms(F.last, F.any),
                "leader_joints_alive": alive(L),
                "follower_joints_alive": alive(F),
                "follower_frame_count": F.seq,
                "disconnected": self._disconnected_locked(now),
                "last_recv_age_ms": age_ms(self._last_recv_ts, bool(self._last_recv_ts)),
            }


# ---------------------------------------------------------------------------
# 主臂驱动
# ---------------------------------------------------------------------------
@leader_registry.register("nero_can")
class NeroLeaderArm:
    """LeaderArm 实现: 读嗅探器的主臂槽; 关节或夹爪陈旧 / 从未有 → HardwareReadError。"""

    def __init__(self, sniffer: CanSniffer, stale_s: float = 0.1):
        s = float(stale_s)
        if not s > 0:   # NaN 也拒
            raise ValueError(f"stale_s 必须 > 0, 得到 {stale_s}")
        self.sniffer = sniffer
        self.stale_s = s

    def read(self) -> Stamped[ArmState]:
        st = self.sniffer.leader()
        if st is None:
            raise HardwareReadError("主臂关节帧从未收齐 (0x155/0x156/0x157/0x170)")
        age = self.sniffer.age("leader")
        if age > self.stale_s:
            raise HardwareReadError(f"主臂关节读数陈旧: age={age * 1000:.0f} ms > {self.stale_s * 1000:.0f} ms")
        if st.value.gripper is None:
            raise HardwareReadError("主臂夹爪帧 (0x159) 从未收到")
        g_age = self.sniffer.age("leader_gripper")
        if g_age > self.stale_s:
            raise HardwareReadError(f"主臂夹爪读数陈旧: age={g_age * 1000:.0f} ms > {self.stale_s * 1000:.0f} ms")
        return st


# ---------------------------------------------------------------------------
# 总线来源 (Review Focus 1)
# ---------------------------------------------------------------------------
def ctx_from_sdk(arm) -> Any:
    """pyAgxArm DriverContext = arm.robot._ctx (arm_driver_abstract.py:49); sdk_bus 模式在其上挂帧回调。"""
    robot = getattr(arm, "robot", None)
    if robot is None:
        raise HardwareError("ctx_from_sdk: NERO 未 connect (arm.robot is None)")
    ctx = getattr(robot, "_ctx", None)
    if ctx is None or not hasattr(ctx, "register_parser_packet_fun") or not hasattr(ctx, "_parser_packet_fun_list"):
        raise HardwareError("ctx_from_sdk: robot._ctx 不是预期的 pyAgxArm DriverContext (缺帧回调接口)")
    return ctx


def bus_from_sdk(arm) -> Any:
    """SDK 已打开的接收总线 = arm.robot._ctx.get_comm().recv_bus (pyAgxArm DriverContext.get_comm →
    CanCommImpl.recv_bus; recv_bus is send_bus)。不新开设备。SDK 未 connect / 总线已关 → HardwareError。
    注意: SDK 自己的 _read_loop 在 recv 这根总线; **不要**再对它起第二个 recv 读者 (agx_cando 每帧只给一个
    读者, 会抢走 SDK 反馈)。sdk_bus 嗅探走 ctx_from_sdk + 帧回调, 本函数只用于诊断 / 身份核对。"""
    robot = getattr(arm, "robot", None)
    if robot is None:
        raise HardwareError("bus_from_sdk: NERO 未 connect (arm.robot is None)")
    comm = robot._ctx.get_comm()
    bus = getattr(comm, "recv_bus", None) if comm is not None else None
    if bus is None:
        raise HardwareError("bus_from_sdk: SDK 通信未建立或已关闭 (get_comm()/recv_bus 为 None)")
    return bus


def bus_standalone(cfg) -> Any:
    """无 SDK (纯采集) 时自开总线; interface/channel 原样透传给 python-can (= pyAgxArm CanComm.connect,
    agx_cando 是 python-can 已注册的后端, Linux 用 socketcan)。调用方 (CanSniffer owns_bus=True) 负责关闭。"""
    import can  # noqa: PLC0415 — 仅此处需要 python-can
    from realstack.hw.nero.can_detect import resolve_leader_channel
    iface, ch = leader_bus_params(cfg)
    ch = resolve_leader_channel(iface, ch)  # agx_cando: 扫描确认是"只有主臂帧"的那根, 否则自动换 / auto
    try:
        # = pyAgxArm CanComm: 必须显式关 loopback / 自收。agx_cando 默认 local_loopback=True -> CANDO_MODE_LOOP_BACK,
        # 收不到总线上的帧 (2026-11-10 上机实测: 两个适配器都 0 帧)。
        return can.Bus(interface=iface, channel=ch, bitrate=CAN_BITRATE,
                       receive_own_messages=False, local_loopback=False)
    except Exception as e:
        raise HardwareError(f"打开主臂 CAN 总线失败 (interface={iface}, channel={ch}): {e!r}") from e


def leader_bus_params(cfg) -> tuple[str, str]:
    """standalone 主臂总线 = leader.can_interface/can_channel, 未给则沿用从臂 hardware.can_interface/can_channel。"""
    ld = getattr(cfg, "leader", None)
    iface = (getattr(ld, "can_interface", None) or cfg.can_interface)
    ch = (getattr(ld, "can_channel", None) or cfg.can_channel)
    return iface, ch


def make_sniffer(hw_cfg, clock: Clock, arm=None, disconnect_age_s: float = 5.0) -> CanSniffer:
    """按 hw_cfg.leader.source 组装:
    - sdk_bus: 需 arm (NeroSdkArm); 挂 SDK 帧回调, 不开线程不碰总线, 不拥有总线。
      ctx 在 start() 时才取, 故须在 arm.connect() 之后 start。
    - standalone: 自开并拥有总线 (bus_standalone), 自己的 recv 线程; 不可与 SDK 同时开同一设备。
    停止顺序: **先 sniffer.stop(), 再 arm.release()**。回调模式下顺序错了也不危险 (回调只写本对象槽,
    且永不抛), 但按此顺序才能在 release 前把回调从 SDK ctx 摘除。"""
    src = hw_cfg.leader.source
    if src == "sdk_bus":
        if arm is None:
            raise HardwareError("leader.source=sdk_bus 需要已创建的 NeroSdkArm (纯采集请用 standalone)")
        return CanSniffer(None, clock, disconnect_age_s, ctx_provider=lambda: ctx_from_sdk(arm))
    if arm is not None and "auto" not in leader_bus_params(hw_cfg)             and leader_bus_params(hw_cfg) == (hw_cfg.can_interface, hw_cfg.can_channel):
        raise HardwareError("leader.source=standalone 且同进程 SDK 已占同一 USB-CAN "
                            f"({hw_cfg.can_interface}:{hw_cfg.can_channel}); 主臂须单独适配器 (leader.can_channel)")
    return CanSniffer(lambda: bus_standalone(hw_cfg), clock, disconnect_age_s, owns_bus=True)

# 冻结参照 (只读, 永不修改)。
# 来源: data_pipeline/core/can_streamer.py @ commit 3f3693e532ad6b5c2bb10b70e4dcd397fc079df5,
#       取自 HEAD 树 (git show 3f3693e:<path>), 非工作区。
#       该文件在 3f3693e 与 HEAD 0aa802a 之间无改动; 主工作区版本内容相同, 仅行尾 CRLF。
# 对标: data_pipeline/core/can_streamer.py (原样)。
# 差异: 仅在顶部加了本注释块 (7 行); 其后逐字节等于源 blob。
# 注意: 模块 docstring 写的 "int16 LE" 是错的, 以代码 (big-endian int32) 为准。
"""CAN 后台 sniff 器:持续读总线,同时维护 leader + follower 最新快照.

单 bus reader 设计 — 因为 NERO SDK 与 CanStreamer 共享同一根总线,
若 SDK 发 RTR 等 reply 而 CanStreamer 在另一个线程 recv,reply 会被偷走 →
get_joint_angles 永远 timeout (BLOCKER 2).
所以 follower joints 也必须 sniff,不能走 SDK.

Leader 关节帧 (协议已实锤,200Hz):
  0x155: [J1_h, J1_l, J2_h, J2_l, ...]   J1+J2 control target
  0x156: J3+J4
  0x157: J5+J6
  0x170: J7
  每个 int16 LE,单位 0.001 deg

Leader 夹爪帧 (100Hz):
  0x159: byte 1+2+3 big-endian uint24 / 1000 = mm

Follower 关节反馈 (~60Hz,解码格式未实锤):
  0x251..0x257 = J1..J7
  假设: byte 0-1 LE int16,单位 0.001 deg(与 leader 0x155-0x157 同 schema)
  这是 NERO/AGX 系列普遍约定,但实测后若数值离谱需要重调.
  TODO: 拿实物示教器摆个已知姿态,对比 SDK get_joint_angles 校验.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Optional
import can


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------
@dataclass
class LeaderSnapshot:
    joints_deg: list = field(default_factory=lambda: [0.0] * 7)
    gripper_mm: float = 0.0
    joints_ts: float = 0.0          # 最近一次任一 leader joint 帧
    gripper_ts: float = 0.0
    joint_seen_ts: list = field(default_factory=lambda: [0.0] * 7)


@dataclass
class FollowerSnapshot:
    joints_deg: list = field(default_factory=lambda: [0.0] * 7)
    ts: float = 0.0                 # 最近一次任一 follower joint 帧
    joint_seen_ts: list = field(default_factory=lambda: [0.0] * 7)
    frame_count: int = 0


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------
def _decode_joints_pair(data: bytes, j_idx_a: int, j_idx_b: int, out_deg: list, out_seen: list, now: float):
    """0x155/156/157 每帧含 2 关节,byte 0-3 BE int32 = J_a, byte 4-7 BE int32 = J_b.
    单位:millideg (0.001 deg).实测 R² > 0.97 (2026-06-04 实锤)."""
    if len(data) < 8:
        return
    mdeg_a = int.from_bytes(data[0:4], "big", signed=True)
    mdeg_b = int.from_bytes(data[4:8], "big", signed=True)
    out_deg[j_idx_a] = mdeg_a * 0.001
    out_deg[j_idx_b] = mdeg_b * 0.001
    out_seen[j_idx_a] = now
    out_seen[j_idx_b] = now


def _decode_joint_single(data: bytes, j_idx: int, out_deg: list, out_seen: list, now: float):
    """0x170 J7,byte 0-3 BE int32 millideg → deg (byte 4-7 恒 0)."""
    if len(data) < 4:
        return
    mdeg = int.from_bytes(data[0:4], "big", signed=True)
    out_deg[j_idx] = mdeg * 0.001
    out_seen[j_idx] = now


def _decode_gripper_0x159(data: bytes) -> float:
    if len(data) < 4:
        return -1.0
    raw = (data[1] << 16) | (data[2] << 8) | data[3]
    return raw / 1000.0


def _decode_follower_joint_0x25X(data: bytes) -> Optional[float]:
    """0x251-0x257 byte 4-7 big-endian int32 = mrad (毫弧度),返回 deg.
    实测验证:对照 SDK get_joint_angles 误差 < 0.05 deg (2026-06-04).
    byte 0-3 暂未用 (推测 velocity/current,未验证)."""
    if len(data) < 8:
        return None
    mrad = int.from_bytes(data[4:8], "big", signed=True)
    return mrad * 0.001 * 57.295779513082323   # mrad → rad → deg


# ---------------------------------------------------------------------------
# Streamer
# ---------------------------------------------------------------------------
class CanStreamer:
    """单 bus reader 后台线程,同时维护 leader + follower snapshot."""

    LEADER_JOINT_IDS = {0x155, 0x156, 0x157, 0x170}
    LEADER_GRIPPER_ID = 0x159
    # 0x251 -> J1 (idx 0) ... 0x257 -> J7 (idx 6)
    FOLLOWER_JOINT_IDS = {0x251 + i: i for i in range(7)}

    # C2: leader 与 follower snapshot age 双双超阈值 → 视为 USB-CAN 适配器离线
    # 真采时 leader (~200Hz) / follower (~60Hz) 帧密集,5s 静默基本只可能是物理断开
    DISCONNECT_AGE_S = 5.0

    def __init__(self, bus: can.BusABC):
        self.bus = bus
        self._leader = LeaderSnapshot()
        self._follower = FollowerSnapshot()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.frame_count = 0
        self.start_ts = 0.0
        # C2: 最近一次收到任意有效帧的 monotonic 时间戳,is_disconnected 用
        self._last_recv_ts = 0.0

    def start(self):
        self.start_ts = time.monotonic()
        # C2: 初始化为 start_ts, 让 is_disconnected 启动期内自然返回 False
        self._last_recv_ts = self.start_ts
        self._thread = threading.Thread(target=self._loop, daemon=True, name="CanStreamer")
        self._thread.start()

    def stop(self):
        # 只停 reader 线程, 不关 bus —— bus 归 robot (pyAgxArm.CanComm) 所有,
        # 由 HardwareManager.disconnect() 唯一显式关闭。
        #
        # **必须等 reader 真退出再返回**, 否则 reader 还在 bus.recv(0.05) 阻塞,
        # 上层 bus.shutdown() 关 handle 时 reader 拿悬空 handle → 段错误/heap corruption.
        self._stop.set()
        if self._thread:
            # bus.recv timeout=0.05 → reader 一轮最长 50ms 醒来检 stop flag.
            # 1s wait 充裕 (理论 50ms 内就退); 超时打 warn 让上层知道
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                print("[CanStreamer.stop WARN] reader thread did not exit in 1s, "
                      "bus shutdown may race — consider USB-CAN replug")
            self._thread = None

    # --- public snapshots ---
    def leader_snapshot(self) -> LeaderSnapshot:
        with self._lock:
            return LeaderSnapshot(
                joints_deg=list(self._leader.joints_deg),
                gripper_mm=self._leader.gripper_mm,
                joints_ts=self._leader.joints_ts,
                gripper_ts=self._leader.gripper_ts,
                joint_seen_ts=list(self._leader.joint_seen_ts),
            )

    def follower_snapshot(self) -> FollowerSnapshot:
        with self._lock:
            return FollowerSnapshot(
                joints_deg=list(self._follower.joints_deg),
                ts=self._follower.ts,
                joint_seen_ts=list(self._follower.joint_seen_ts),
                frame_count=self._follower.frame_count,
            )

    # 兼容旧 snapshot() 调用(返回 leader)
    def snapshot(self) -> LeaderSnapshot:
        return self.leader_snapshot()

    def health(self) -> dict:
        now = time.monotonic()
        l_snap = self.leader_snapshot()
        f_snap = self.follower_snapshot()
        return {
            "uptime_s": now - self.start_ts,
            "frame_count": self.frame_count,
            "leader_joints_age_ms": (now - l_snap.joints_ts) * 1000 if l_snap.joints_ts else -1,
            "leader_gripper_age_ms": (now - l_snap.gripper_ts) * 1000 if l_snap.gripper_ts else -1,
            "follower_joints_age_ms": (now - f_snap.ts) * 1000 if f_snap.ts else -1,
            "leader_joints_alive": (
                all((now - t) < 0.5 for t in l_snap.joint_seen_ts if t > 0)
                and sum(1 for t in l_snap.joint_seen_ts if t > 0) == 7
            ),
            "follower_joints_alive": (
                all((now - t) < 0.5 for t in f_snap.joint_seen_ts if t > 0)
                and sum(1 for t in f_snap.joint_seen_ts if t > 0) == 7
            ),
            "follower_frame_count": f_snap.frame_count,
            # C2: USB-CAN 物理离线诊断
            "disconnected": self.is_disconnected(),
            "last_recv_age_ms": (now - self._last_recv_ts) * 1000 if self._last_recv_ts else -1,
        }

    def is_disconnected(self) -> bool:
        """C2: leader & follower 双 snapshot age 都 > DISCONNECT_AGE_S → 视为 USB-CAN 离线.

        判定保守: 真采时 leader (200Hz) + follower (60Hz) 不会同时停 5s,
        只要一边还活就不报 disconnected (避免单边 power 抖动误报)."""
        now = time.monotonic()
        # 启动 grace: 还没收到任何帧时, 用 start_ts 判定;若启动 > DISCONNECT_AGE_S
        # 仍未收到任何帧也视为 disconnected
        last = self._last_recv_ts if self._last_recv_ts else self.start_ts
        if not last:
            return False  # 还没 start, 不该被叫
        if (now - last) <= self.DISCONNECT_AGE_S:
            return False
        # 至少 5s 没收到任何有效帧 → disconnected
        return True

    # --- main loop ---
    def _loop(self):
        while not self._stop.is_set():
            m = self.bus.recv(timeout=0.05)
            if m is None or m.is_error_frame:
                continue
            self.frame_count += 1
            aid = m.arbitration_id
            now = time.monotonic()
            # C2: 任何有效帧(含未识别 ID)都刷新 last_recv_ts,
            # 用以与 is_disconnected 对齐 — 关注的是"bus 还在不在",不是 leader 帧
            self._last_recv_ts = now
            data = bytes(m.data)
            if aid in self.LEADER_JOINT_IDS:
                with self._lock:
                    if aid == 0x155:
                        _decode_joints_pair(data, 0, 1, self._leader.joints_deg, self._leader.joint_seen_ts, now)
                    elif aid == 0x156:
                        _decode_joints_pair(data, 2, 3, self._leader.joints_deg, self._leader.joint_seen_ts, now)
                    elif aid == 0x157:
                        _decode_joints_pair(data, 4, 5, self._leader.joints_deg, self._leader.joint_seen_ts, now)
                    elif aid == 0x170:
                        _decode_joint_single(data, 6, self._leader.joints_deg, self._leader.joint_seen_ts, now)
                    self._leader.joints_ts = now
            elif aid == self.LEADER_GRIPPER_ID:
                mm = _decode_gripper_0x159(data)
                with self._lock:
                    self._leader.gripper_mm = mm
                    self._leader.gripper_ts = now
            elif aid in self.FOLLOWER_JOINT_IDS:
                j_idx = self.FOLLOWER_JOINT_IDS[aid]
                deg = _decode_follower_joint_0x25X(data)
                if deg is not None:
                    with self._lock:
                        self._follower.joints_deg[j_idx] = deg
                        self._follower.joint_seen_ts[j_idx] = now
                        self._follower.ts = now
                        self._follower.frame_count += 1

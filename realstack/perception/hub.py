"""SensorHub: 读臂/夹爪/相机, 给每路打时间戳, 检测陈旧, 瞬时故障沿用上一值。

对标: ROS message_filters ApproximateTime (各流带时间戳, 取最近值, 报告时间差) + UMI/DexUMI (t_capture 口径)。
差异: 不用 ROS, 进程内同步取最新值而非队列配对; 陈旧 = (快照时刻 - t_capture) > stale_after_s, 只标记不丢弃;
     臂/夹爪读失败沿用上一值并计数 (连续 N 次由 FaultCounter 触发 HOLD); 绝不合成全零图 (旧 A 线会, 属故障路径修正)。
     故障计数器按鸭子类型接收 (.ok()/.fail(detail)), perception 不依赖 safety 层。
     每拍时间戳 (snapshot_stamps): arm = 臂读数 t_capture; cam_<name> = 估计采集时刻 = t_capture
     (有延迟标定时 t_capture - latency, 不是 t_receive - latency), 与陈旧判断同一基准。
     力矩 (Plan 2a T7): torque_every_n=0 (默认) 完全不读; n>0 时 tick>=0 且 tick%n==0 才读 arm.read_motor_torques()
     (启动期快照 tick<0 不读), 读失败沿用上一值 (seq 不变) 并计入独立的 torque_faults (不碰 arm 计数);
     非读拍沿用上一值且不动计数, 新鲜度看 seq。
     主臂 (Plan 3 T6, 可选): 给 leader (LeaderArm) 时每拍读一次放进 SensorSnapshot.leader; 读失败/陈旧 (HardwareError)
     -> 本拍 None, **不计任何故障** (主臂只供遥测与遥操; 遥操丢主臂由 TeleopSource -> 仲裁器 source 故障计数处理),
     不沿用上一值 (陈旧主臂读数不能冒充当前读数)。snapshot_stamps 在有主臂读数时多一个 "leader" 流。
     接收证据门控 (r5, 2026-11-13, rx_gating=hardware.rx_freshness, 默认关 = 上面的旧行为逐字不变):
     开时, 驱动在 ArmState.status["rx"] 给出 RxEvidence (NERO SDK 公开回调, hw/nero/rx_monitor.py) 的读数才按
     "接收" 定样本: 只有 proven 且 t_rx 比上一样本的 t_capture 新, 才是新样本 (seq+1, t_capture = t_rx = 各组里
     最旧那组被 SDK 解析的主机时刻, 晚于物理采集, 排队延迟未测); 否则 (重复 poll 同一份缓存 / unproven / 读失败)
     沿用上一样本, seq / t_capture / 值都不变, 只更新 t_receive —— 旧缓存不能冒充新样本 (SDK-REUSE-08)。
     新样本的 status 带 "freshness" (proven / unproven) 和 "gripper" (夹爪驱动 last_status: width / force / mode /
     rx)。启动第一份样本即使 unproven 也照发 (控制环要 q), freshness=unproven, 依赖新鲜度的消费者须拒绝。
     驱动不给 RxEvidence (假臂 / 回放) 时按旧行为, freshness="unknown"。
     r6 (8f #35 P1): 沿用的样本 freshness="held:<原因>" (read_failed / no_new_frame / unproven 的 reason), 不再带着
     上一份的 "proven"; 沿用样本的 t_capture 离本拍超过 stale_after_s -> stale["arm"]=True 并
     arm_faults.fail("arm_rx_stale:<原因>") (同拍不 ok(), 连续 fault_hold_after 拍 -> HOLD)。门控开时故障判定在门控之后做,
     否则"读成功但证据一直 unproven"会每拍 ok() 清零计数, 冻结的样本永远到不了 HOLD。门控关时 stale 不含 "arm" 键。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from realstack.core.clock import Clock
from realstack.core.errors import CameraError, ConfigError, HardwareError, HardwareReadError
from realstack.core.types import ArmState, Image, RxEvidence, Stamped
from realstack.hw.base import ArmDriver, Camera, GripperDriver, LeaderArm
from realstack.perception.q_history import QHistory


class _Faults(Protocol):
    def ok(self) -> None: ...

    def fail(self, detail: str = "") -> int: ...


@dataclass(frozen=True)
class SensorSnapshot:
    tick: int
    t: float
    arm: Stamped[ArmState]
    images: dict[str, Stamped[Image]]
    stale: dict[str, bool]
    torques: Stamped[np.ndarray] | None = None  # (7,) N·m; 未启用为 None
    leader: Stamped[ArmState] | None = None     # Plan 3 T6: 主臂读数 (rad / m); 无主臂或本拍读不到为 None


class SensorHub:
    def __init__(self, arm: ArmDriver, gripper: GripperDriver, cameras: dict[str, Camera], clock: Clock,
                 arm_faults: _Faults, cam_faults: dict[str, _Faults], stale_after_s: float = 0.5,
                 camera_latency_s: dict[str, float] | None = None, torque_every_n: int = 0,
                 torque_faults: _Faults | None = None, leader: LeaderArm | None = None,
                 rx_gating: bool = False):
        if set(cam_faults) != set(cameras):
            raise ConfigError(f"cam_faults keys {sorted(cam_faults)} != cameras keys {sorted(cameras)}")
        self.arm = arm
        self.gripper = gripper
        self.cameras = cameras
        self.clock = clock
        self.arm_faults = arm_faults
        self.cam_faults = cam_faults
        self.stale_after_s = stale_after_s
        self.camera_latency_s = dict(camera_latency_s or {})  # 相机名 -> 秒; t_capture_est = t_capture - latency
        self._last_arm: Stamped[ArmState] | None = None
        self._last_grip: float | None = None
        self._seq = 0
        self._last_imgs: dict[str, Stamped[Image]] = {}
        self.torque_every_n = int(torque_every_n)
        self.torque_faults = torque_faults  # 独立计数; None = 只沿用上一值不计数
        self._last_torques: Stamped[np.ndarray] | None = None
        self._torque_seq = 0
        self.leader = leader  # Plan 3 T6: 可选主臂 (None = 旧行为, 不读)
        self.rx_gating = bool(rx_gating)  # r5: 按接收证据定样本 (默认关 = 旧行为)
        self._arm_stale = False  # r6: 门控开时, 本拍的臂样本是沿用的且已陈旧 (> stale_after_s)
        # §10 第 2 步: 门控开时维护关节读数历史区间 (perception/q_history.py; 只收 proven 新样本, 沿用样本断链)
        self.q_history = QHistory() if self.rx_gating else None

    def _read_torques(self, tick: int, t: float) -> None:
        """按 torque_every_n 读力矩; 失败沿用上一值 (可能仍为 None) 并计 torque_faults, 非读拍不动计数。"""
        n = self.torque_every_n
        if n <= 0 or tick < 0 or tick % n != 0:
            return
        fc = self.torque_faults
        try:
            tau = np.array(self.arm.read_motor_torques(), dtype=np.float64)
            if tau.shape != (7,) or not np.all(np.isfinite(tau)):
                raise HardwareReadError(f"bad torques {tau!r}")
        except HardwareReadError as e:
            if fc is not None:
                fc.fail(f"torque: {e}")
            return
        if fc is not None:
            fc.ok()
        tau.flags.writeable = False
        self._torque_seq += 1
        self._last_torques = Stamped(tau, t, t, self._torque_seq)

    def _read_arm(self, t: float, tick: int = -1) -> Stamped[ArmState]:
        self._arm_stale = False
        detail = ""
        state = None
        try:
            state = self.arm.read()
        except HardwareReadError as e:
            if self._last_arm is None:
                raise  # 启动期: 从未成功过
            detail = f"arm: {e}"
        try:
            self._last_grip = float(self.gripper.read())
        except HardwareReadError as e:
            if self._last_grip is None:
                raise
            detail = f"{detail}; gripper: {e}" if detail else f"gripper: {e}"  # 同拍都失败时两条都保留
        self._read_torques(tick, t)  # 先读臂/夹爪, 后读力矩; 力矩故障走独立计数, 不影响 arm 计数
        if self.rx_gating:
            gated = self._gated_arm(state, t)
            if gated is not None:
                # r6 (8f #35 P1): 故障判定放在门控之后 —— 读成功但证据一直 unproven 时, 若照旧先 ok() 计数器每拍清零,
                # 冻结样本永远到不了 HOLD。沿用样本陈旧 (> stale_after_s) 时 fail("arm_rx_stale:<原因>") 且不 ok()。
                sample, held = gated
                self._arm_stale = held is not None and (t - sample.t_capture) > self.stale_after_s
                d = "; ".join(x for x in (detail, f"arm_rx_stale:{held}" if self._arm_stale else "") if x)
                if d:
                    self.arm_faults.fail(d)
                else:
                    self.arm_faults.ok()
                self.q_history.feed(sample)
                return sample
        if detail:
            self.arm_faults.fail(detail)
        else:
            self.arm_faults.ok()
        self._seq += 1
        if state is None:  # 臂沿用上一值 (含其 t_capture)
            prev = self._last_arm
            st = ArmState(q=prev.value.q, gripper=self._last_grip, status=prev.value.status)
            self._last_arm = Stamped(st, prev.t_capture, t, self._seq)
        else:
            status = state.status
            if self.rx_gating:  # 驱动没给 RxEvidence (假臂 / 回放): 旧行为, 但标明新鲜度未知
                status = {**(state.status if isinstance(state.status, dict) else {}), "freshness": "unknown"}
            st = ArmState(q=state.q, gripper=self._last_grip, status=status)
            self._last_arm = Stamped(st, t, t, self._seq)
        return self._last_arm

    def _hold(self, prev: Stamped[ArmState], t: float, reason: str) -> tuple[Stamped[ArmState], str]:
        """沿用上一样本: q / seq / t_capture 不变, 只更新 t_receive; status.freshness 改为 "held:<原因>"
        (r6, 8f #35: 不能带着上一份的 "proven" 冒充新鲜)。"""
        st = ArmState(q=prev.value.q, gripper=prev.value.gripper,
                      status={**prev.value.status, "freshness": f"held:{reason}"})
        self._last_arm = Stamped(st, prev.t_capture, t, prev.seq)
        return self._last_arm, reason

    def _gated_arm(self, state: ArmState | None, t: float) -> tuple[Stamped[ArmState], str | None] | None:
        """r5 接收证据门控。返回 None = 驱动不提供证据, 调用方走旧行为; 否则 (样本, 沿用原因 | None=新样本)。"""
        prev = self._last_arm
        if state is None:  # 读失败: 沿用上一样本, seq / t_capture 都不变 (不制造新样本)
            if prev is not None and isinstance(prev.value.status, dict) and "freshness" in prev.value.status \
                    and prev.value.status["freshness"] != "unknown":
                return self._hold(prev, t, "read_failed")
            return None
        ev = state.status.get("rx") if isinstance(state.status, dict) else None
        if not isinstance(ev, RxEvidence):
            return None
        proven = ev.state == "proven"
        if prev is not None and not (proven and ev.t_rx > prev.t_capture):
            # 没有新帧 (重复 poll 同一份缓存) 或无法证明新鲜: 不是新样本, 值 / seq / t_capture 全沿用
            return self._hold(prev, t, "no_new_frame" if proven else (ev.reason or "unproven"))
        self._seq += 1
        status = dict(state.status)
        status["freshness"] = "proven" if proven else "unproven"
        grip = getattr(self.gripper, "last_status", None)
        if isinstance(grip, dict):
            status["gripper"] = dict(grip)
        st = ArmState(q=state.q, gripper=self._last_grip, status=status)
        self._last_arm = Stamped(st, ev.t_rx if proven else t, t, self._seq)
        return self._last_arm, None

    def snapshot(self, tick: int) -> SensorSnapshot:
        t = self.clock.now()
        arm = self._read_arm(t, tick)
        images: dict[str, Stamped[Image]] = {}
        stale: dict[str, bool] = {}
        if self.rx_gating:  # r6: 只在门控开时多一个 "arm" 键 (关时 stale 只含相机, 与旧行为相同)
            stale["arm"] = self._arm_stale
        for name, cam in self.cameras.items():
            err = None
            try:
                img = cam.read()
            except CameraError as e:
                if name not in self._last_imgs:
                    raise
                img, err = self._last_imgs[name], e
            else:
                lat = self.camera_latency_s.get(name)
                if lat is not None:
                    img = replace(img, t_capture=img.t_capture - lat)  # 以驱动 t_capture 为基准: 冻帧 t_capture 不动 -> 仍会陈旧
            self._last_imgs[name] = img
            is_stale = err is not None or (t - img.t_capture) > self.stale_after_s
            stale[name] = is_stale
            if is_stale:
                self.cam_faults[name].fail(str(err) if err else f"stale {t - img.t_capture:.3f}s")
            else:
                self.cam_faults[name].ok()
            images[name] = img
        return SensorSnapshot(tick=tick, t=t, arm=arm, images=images, stale=stale, torques=self._last_torques,
                              leader=self._read_leader())

    def _read_leader(self) -> Stamped[ArmState] | None:
        if self.leader is None:
            return None
        try:
            return self.leader.read()
        except HardwareError:  # 陈旧 / 从未收齐: 本拍无主臂读数 (不计故障, 不沿用)
            return None


def snapshot_stamps(snap: SensorSnapshot) -> tuple[dict[str, float], dict[str, int]]:
    """每流估计采集时刻 + 相机帧 seq (供 TickRecord.stamps/seqs 与 eval.align)。

    口径与陈旧判断同一基准: arm = 臂读数的 t_capture (读失败沿用上一值时也沿用其 t_capture);
    cam_<name> = 帧 t_capture, 有延迟标定时已是 t_capture - latency (snapshot 里替换过)。
    """
    stamps = {"arm": float(snap.arm.t_capture)}
    seqs: dict[str, int] = {}
    for name, img in snap.images.items():
        stamps[f"cam_{name}"] = float(img.t_capture)
        seqs[f"cam_{name}"] = int(img.seq)
    leader = getattr(snap, "leader", None)
    if leader is not None:  # Plan 3 T6: 主臂读数采集时刻 (嗅探器 7 轴最旧一帧)
        stamps["leader"] = float(leader.t_capture)
    return stamps, seqs

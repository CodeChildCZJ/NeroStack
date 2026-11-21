"""NERO 的 RPent observation_mapper：把控制环的快照缓存和共享内存里的深度，组装成上游 RPent 的 (obs, info)。

new-machine-6a 负责；决策见 docs/rpent_coordination/decisions.md 的 D12、D25、D28。

Codex 的 docs/rpent/architecture.md 有两条要求：
  - 观测回调读控制环拥有的原子快照缓存，不能从 RPC 线程另外去读机械臂或相机；
  - 配准深度在 observe/RPC 路径上算，不能进 30 Hz 控制环。
本模块按这两条实现：
  - 机械臂 q / 夹爪 / RGB：只来自 latest_snapshot()，这是控制环每拍 SensorHub.snapshot() 的缓存，由 b8 的组合根提供。
  - 深度：SensorHub 不带深度，所以从 cam-service 的共享内存只读拿（ServiceCamera.read_depth()，不碰硬件），
    再按时间与 RGB 配对（CameraViewBuilder 的 max_pair_dt_s）。
  - 流程对应上游 rlinf_env.py:_capture_observation_once_locked（:997-1100）：
      快照 s0：它的 arm.t_capture 当作"第一次读 qpos"；
      等到快照 s1：所有相机 rgb 的 t_capture - 余量 >= s0 的时刻；
      等到快照 s2：arm.t_capture >= s1 里最晚那帧图像的时刻；
      qpos 用 s2 的（上游也是用 qpos_after）。
  - 腕部夹住判定（SDK-REUSE-20261113-15 / to_codex #39/#40）：**只用** a7 hub 的 q_history 区间
    （ObservationSources.q_history，只收 proven 新样本、断流断链），按腕部这一路的实际采集区间调
    qpos_bracket_from_history，并用它给出的 q 做 fk_flange。没有 q_history 来源、没配 arm_delay_max_s、
    或者历史夹不住时，腕部基座投影报不可用 —— s0 / s2 两端读数相同**不能**代替历史证据
    （rx_freshness 关时 arm.t_capture 只是读缓存的主机时刻）。固定相机（cam_high）不受影响。
  - 注意 arm.t_capture 是 SensorHub 开始读臂的时刻（hub.py:_read_arm），比"读完的时刻"略早，所以对夹住条件来说偏宽一点；
    但同时要求关节静止 ≤ 1e-3 rad，并且帧时刻已经往前推了余量 0.1 s，两者相抵。
  - 读臂失败时 SensorHub 会沿用上一拍的 t_capture，这样夹住条件自然不成立，投影报不可用（偏保守，符合预期）。

state.joint_position = 7 个关节（rad）+ 夹爪 clip(开口 m / 0.076, 0, 1)（D6，与服务端 shim 相同）。
这只是格式映射，未截断的实测开口另存在 info["gripper_opening_m"]（D5）。
info 只放感知部分（sensing / camera_capabilities / gripper_opening_m），episode 状态等由 Codex 的 runtime 合并。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import CameraError
from realstack.hw.cameras.rpent_views import CameraViewBuilder
from realstack.perception.hub import SensorSnapshot
from realstack.perception.rpent_upstream_views import (
    STATIC_CAMERAS, Cam2World, QposBracket, cam2world_static, cam2world_wrist, camera_obs_part, capture_interval,
    qpos_bracket_from_history)

__all__ = ["ObservationSources", "NeroObservationMapper", "GRIPPER_OPEN_M"]

GRIPPER_OPEN_M = 0.076          # D6：[0,1] <-> [0,76] mm


@dataclass(frozen=True)
class ObservationSources:
    latest_snapshot: Callable[[], SensorSnapshot | None]                # 控制环快照缓存（b8）；还没有快照时返回 None
    depth_cameras: Mapping[str, Any]                                    # realstack 相机名 -> read_depth()/camera_meta()
    calibration: Callable[[str], Mapping[str, Any] | None]              # kind -> 标定产物 dict，没有就返回 None
    fk_flange: Callable[[np.ndarray], np.ndarray] | None                # q(7, rad) -> T_base_flange；D14 过之前给 None
    serials: Mapping[str, str]                                          # realstack 相机名 -> 序列号
    # 运行时法兰位姿来源（a7 get_robot_state 的 flange_source，如 {"kind": "solver_fk", "solver_id", "profile_hash"}）。
    # 必须和标定产物记录的来源一致，否则 cam2world 不可用（#32 P1-3）；不给就不可用。
    flange_source: Mapping[str, Any] | None = None
    # a7 hub 的关节历史区间（r7 QHistory.intervals 或 get_robot_state()["q_history"]），只读回调；腕部夹住判定只认它。
    q_history: Callable[[], Sequence[Any]] | None = None


class _SnapshotCamera:
    """给 CameraViewBuilder 用：RGB 固定取快照里的那一帧，深度和元数据取共享内存相机。"""

    def __init__(self, name: str, rgb, depth_cam):
        self.name = name
        self._rgb = rgb
        self._depth_cam = depth_cam
        self._want_depth = depth_cam is not None and hasattr(depth_cam, "read_depth")

    def read(self):
        return self._rgb

    def read_depth(self):
        if not self._want_depth:
            raise CameraError(f"{self.name}: no depth source")
        return self._depth_cam.read_depth()

    def camera_meta(self):
        return self._depth_cam.camera_meta() if self._depth_cam is not None else None


class NeroObservationMapper:
    def __init__(self, sources: ObservationSources, *, clock: Clock | None = None,
                 sleep: Callable[[float], None] | None = None, wait_timeout_s: float = 1.0, poll_s: float = 0.005,
                 camera_timeout_s: float = 1.0, qpos_static_tolerance_rad: float = 1e-3,
                 builder_kwargs: Mapping[str, Any] | None = None, arm_delay_max_s: float | None = None):
        self.src = sources
        self.clock = clock or MonotonicClock()
        self._sleep = sleep or time.sleep
        self.wait_timeout_s = float(wait_timeout_s)
        self.poll_s = float(poll_s)
        self.camera_timeout_s = float(camera_timeout_s)
        self.qpos_static_tolerance_rad = float(qpos_static_tolerance_rad)
        self.builder_kwargs = dict(builder_kwargs or {})
        self.margin_s = float(self.builder_kwargs.get("capture_latency_margin_s", 0.1))
        # 臂读数（SDK 解析时刻）比物理采集晚的上限，没测过；不给 = 腕部基座投影不可用（不设默认值）
        if arm_delay_max_s is not None and not (np.isfinite(arm_delay_max_s) and arm_delay_max_s >= 0):
            raise ValueError(f"arm_delay_max_s must be finite and >= 0, got {arm_delay_max_s!r}")
        self.arm_delay_max_s = None if arm_delay_max_s is None else float(arm_delay_max_s)

    # ------------------------------------------------------------------ 等快照
    def _latest(self) -> SensorSnapshot:
        s = self.src.latest_snapshot()
        if s is None:
            raise RuntimeError("control loop has not produced a sensor snapshot yet (loop not running?)")
        return s

    def _wait(self, ok: Callable[[SensorSnapshot], bool], deadline: float) -> tuple[SensorSnapshot, bool]:
        s = self._latest()
        while not ok(s) and self.clock.now() < deadline:
            self._sleep(self.poll_s)
            s = self._latest()
        return s, ok(s)

    def _wrist_bracket(self, vs, cam: str, deadline: float) -> tuple[QposBracket | None, np.ndarray | None, str | None]:
        """按这一路的实际采集区间，从 q_history 找夹住的区间；历史还没覆盖到 host_after + 延迟上限时等一会儿。"""
        if self.src.q_history is None:
            return None, None, "q_history source not configured (rx_freshness off?)"
        if self.arm_delay_max_s is None:
            return None, None, "arm_delay_max_s not configured (arm queue delay unmeasured)"
        try:
            hb, ha = capture_interval(vs, cam)
        except ValueError as e:
            return None, None, str(e)
        wait_until = max(deadline, ha + self.arm_delay_max_s) + 2.0 / 30.0
        while True:
            b, q, why = qpos_bracket_from_history(self.src.q_history(), hb, ha, arm_delay_max_s=self.arm_delay_max_s)
            if b is not None or not why.startswith("no proven joint reading") or self.clock.now() >= wait_until:
                return b, q, why
            self._sleep(self.poll_s)

    def _cam2world(self, cam: str, q_fk: np.ndarray | None, why: str | None = None) -> Cam2World:
        serial = self.src.serials.get(cam)
        if cam == "high":
            return cam2world_static(self.src.calibration("T_base_cam_high"), sensor_serial=serial,
                                    flange_source=self.src.flange_source)
        if cam == "wrist":
            if q_fk is None:
                return Cam2World(None, "unavailable_wrist_not_bracketed",
                                 f"wrist frame not bracketed by q_history: {why}")
            T_bf = None
            if self.src.fk_flange is not None:
                T_bf = np.asarray(self.src.fk_flange(np.asarray(q_fk, dtype=np.float64)), dtype=np.float64)
            return cam2world_wrist(self.src.calibration("T_ee_cam_wrist"), T_bf, sensor_serial=serial,
                                   flange_source=self.src.flange_source)
        return Cam2World(None, f"unavailable_unknown_camera_{cam}", f"missing_or_invalid_{cam}_handeye: unknown camera")

    # ------------------------------------------------------------------ 主入口
    def observe(self) -> tuple[dict[str, Any], dict[str, Any]]:
        deadline = self.clock.now() + self.wait_timeout_s
        s0 = self._latest()
        t_q0 = float(s0.arm.t_capture)
        s1, fresh = self._wait(lambda s: all(float(im.t_capture) - self.margin_s >= t_q0
                                             for im in s.images.values()), deadline)
        t_img = max(float(im.t_capture) for im in s1.images.values())
        s2, after_ok = self._wait(lambda s: s.tick > s1.tick and float(s.arm.t_capture) >= t_img,
                                  deadline + 2.0 / 30.0)          # 再多给两拍，用来拿到"之后"的那次读数
        q0 = np.asarray(s0.arm.value.q, dtype=np.float64)
        q2 = np.asarray(s2.arm.value.q, dtype=np.float64)

        cams = {c: _SnapshotCamera(c, im, self.src.depth_cameras.get(c)) for c, im in s1.images.items()}
        builder = CameraViewBuilder(cams, self.clock, sleep=self._sleep, poll_s=self.poll_s, **self.builder_kwargs)
        vs = builder.capture(not_before_monotonic_s=t_q0, wait_timeout_s=max(0.0, deadline - self.clock.now()))
        brackets: dict[str, QposBracket | None] = {}
        hist: dict[str, dict[str, Any]] = {}
        c2w: dict[str, Cam2World] = {}
        for c in cams:
            if c in STATIC_CAMERAS:
                c2w[c] = self._cam2world(c, None)
                continue
            b, q_b, why = self._wrist_bracket(vs, c, deadline)
            brackets[c] = b
            c2w[c] = self._cam2world(c, q_b, why)
            hist[c] = {"reason": why} if b is None else {
                "before_host_after_monotonic_s": b.before_host_after_monotonic_s,
                "after_host_before_monotonic_s": b.after_host_before_monotonic_s,
                "delta_linf_rad": b.delta_linf_rad, "q_rad": [float(x) for x in q_b]}
        now = self.clock.now()
        frames, views = camera_obs_part(vs, c2w, now_monotonic_s=now, camera_timeout_s=self.camera_timeout_s,
                                        qpos_static_tolerance_rad=self.qpos_static_tolerance_rad,
                                        wall_now_s=time.time(), qpos_brackets=brackets)

        grip_m = s2.arm.value.gripper
        grip01 = float(np.clip((grip_m if grip_m is not None else np.nan) / GRIPPER_OPEN_M, 0.0, 1.0))
        qpos8 = np.concatenate([q2, [grip01]]).astype(np.float64)
        obs = {"frames": frames, "state": {"joint_position": qpos8}, "views": views,
               "snapshot_id": f"nero-t{s2.tick}-a{s2.arm.seq}"}
        info = {
            "gripper_opening_m": None if grip_m is None else float(grip_m),
            "camera_capabilities": dict(vs.capabilities),
            "camera_errors": dict(vs.errors),
            "sensing": {
                "ticks": {"qpos_before": int(s0.tick), "frames": int(s1.tick), "qpos_after": int(s2.tick)},
                "waited_for_fresh_frames": bool(fresh), "qpos_after_found": bool(after_ok),
                # 两端读数只作记录（不用于腕部投影）；腕部夹住判定见 wrist_q_history
                "qpos_endpoints": {"before_t_capture": t_q0, "after_t_capture": float(s2.arm.t_capture),
                                   "delta_linf_rad": float(np.max(np.abs(q2 - q0)))},
                "wrist_q_history": hist, "arm_delay_max_s": self.arm_delay_max_s,
                "rgb_t_capture": {c: float(im.t_capture) for c, im in s1.images.items()},
                "rgb_stale": dict(s1.stale),
                "time_base": "realstack.core.clock.MonotonicClock (time.perf_counter)",
            },
        }
        return obs, info

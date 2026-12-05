"""遥操来源 TeleopSource: 软件转发主臂读数作为从臂目标 (DAgger 人工接管的动作来源)。

对标: HG-DAgger (Kelly et al. 2019) 的 human expert 动作通道; LeRobot teleoperate 的 leader->follower 关节直传
      (`robot.send_action(teleop.get_action())`, 关节一一对应, 夹爪 = 主臂夹爪); nero_data_ui 固件联动 (硬件里直传)。
差异: 不直接下发 —— 返回 TargetSample 交给仲裁器, 之后过安全链 (限位/限速) 再到运控后端 (策略修饰器对人驱动的
      样本原样放行, 见 arbiter.human_tick); 主臂读数失败或陈旧 (LeaderArm.read 抛 HardwareReadError, 如
      NeroLeaderArm 的 age > stale_s) 返回 None (仲裁器转 HOLD 冻结目标并计 source 故障, 连续 N 拍 -> 安全 HOLD),
      绝不把最后一次读数当成仍有效继续转发 (Review Focus 2); teleop_lost 每"一段丢失"只 emit 一次 (恢复读数时
      emit teleop_recovered 并结束该段), reset() 不结束丢失段 (resume 时仍丢失则不重复报)。
      leader_error() / gripper_error() 供仲裁器接管前做对齐检查 (Review Focus 3 + ruling P3-R2)。
      夹爪: 目标 = clip(gripper_scale × 主臂夹爪, 安全链夹爪限位)。主臂夹爪刻度 (约 0–100 mm) 与从臂开口 (约 76 mm)
      不同, gripper_scale (TeleopCfg.leader_gripper_scale, 默认 1.0 = 不换算) **必须上机实测**: 固件联动下主臂扳机
      全开时从臂实际开口 / 主臂读数; 关节一一对应 (同号同零位) 同样要上机核对 (见 realstack/docs/TUNING_ON_ROBOT.md)。
"""
from __future__ import annotations

import math

import numpy as np

from realstack.core.clock import Clock
from realstack.core.errors import HardwareError
from realstack.core.events import EventSink, LoopEvent
from realstack.core.types import ArmState, JointTarget, Source, TargetSample
from realstack.hw.base import LeaderArm
from realstack.perception.hub import SensorSnapshot


class TeleopSource:
    name = Source.TELEOP

    def __init__(self, leader: LeaderArm, sink: EventSink, clock: Clock | None = None, gripper_scale: float = 1.0,
                 gripper_limits_m: tuple[float, float] | None = None):
        s = float(gripper_scale)
        if not (s > 0 and math.isfinite(s)):
            raise ValueError(f"gripper_scale must be finite > 0, got {gripper_scale}")
        self.leader = leader
        self.sink = sink
        self.clock = clock
        self.gripper_scale = s
        self.gripper_limits_m = None if gripper_limits_m is None else (float(gripper_limits_m[0]),
                                                                       float(gripper_limits_m[1]))
        self._lost = False  # 当前处于一段主臂丢失中 (已 emit 过 teleop_lost)
        # 主臂镜像 (11-19): 主臂受控时到不了的关节范围 ((7,2) rad)。对齐检查比 "主臂 vs 裁到这里的从臂" ——
        # 从臂在主臂够不到处 (如 j7 96 > 主臂 90) 时主臂已收敛到边界, 接管混合过渡把从臂挪过去 (≤ align_ref_max_clip)。
        # 超出边界更多 -> 用原值比 (照样拒, 防切换时从臂大跳)。None = 旧行为。
        self.align_ref_limits_rad = None
        self.align_ref_max_clip_rad = math.radians(10.0)

    def _t(self) -> float:
        return self.clock.now() if self.clock is not None else 0.0

    def reset(self) -> None:
        pass  # 无块/计时状态; 丢失段跨 reset 保持 (见模块 docstring)

    def read(self) -> ArmState:
        """主臂当前读数; 失败/陈旧 -> HardwareReadError (由 LeaderArm 实现判定)。"""
        return self.leader.read().value

    def target_gripper(self, leader_grip: float | None) -> float | None:
        """主臂夹爪 -> 从臂夹爪目标 (m): 乘 gripper_scale 再裁到安全链夹爪限位。"""
        if leader_grip is None:
            return None
        g = float(leader_grip) * self.gripper_scale
        if self.gripper_limits_m is not None:
            g = float(np.clip(g, *self.gripper_limits_m))
        return g

    def align_ref(self, follower_q) -> np.ndarray:
        """对齐检查用的从臂参考姿态: 没设 align_ref_limits_rad = 原值; 否则裁到主臂可达范围 (每轴裁剪量 >
        align_ref_max_clip_rad 的轴不裁)。"""
        fq = np.asarray(follower_q, dtype=np.float64)
        if self.align_ref_limits_rad is None:
            return fq
        lim = np.asarray(self.align_ref_limits_rad, dtype=np.float64)
        c = np.clip(fq, lim[:, 0], lim[:, 1])
        return np.where(np.abs(c - fq) <= self.align_ref_max_clip_rad, c, fq)

    def leader_error(self, snap: SensorSnapshot) -> float:
        """max |leader.q − 从臂参考 (align_ref)| (rad); 主臂读不到 -> HardwareError 原样抛出 (调用方决定拒绝切换)。"""
        lq = np.asarray(self.read().q, dtype=np.float64)
        fq = self.align_ref(snap.arm.value.q)
        return float(np.max(np.abs(lq - fq)))

    def gripper_error(self, snap: SensorSnapshot, ref: float | None = None) -> float:
        """|target_gripper(leader) − 参考| (m); 参考默认 = follower 实测夹爪, 给 ref (11-22: 从臂最后下发的夹爪目标) 则比它;
        任一方没有值 -> NaN (调用方按未对齐拒绝)。"""
        lg = self.target_gripper(self.read().gripper)
        fg = snap.arm.value.gripper if ref is None else ref
        if lg is None or fg is None:
            return math.nan
        return abs(lg - float(fg))

    def next_target(self, tick: int, snap: SensorSnapshot) -> TargetSample | None:
        try:
            a = self.read()
        except HardwareError as e:
            if not self._lost:
                self._lost = True
                self.sink.emit(LoopEvent(tick=tick, t=self._t(), kind="teleop_lost", data={"error": str(e)}))
            return None
        if self._lost:
            self._lost = False
            self.sink.emit(LoopEvent(tick=tick, t=self._t(), kind="teleop_recovered", data={}))
        return TargetSample(tick=tick, target=JointTarget(q=np.array(a.q, dtype=np.float64, copy=True),
                                                          gripper=self.target_gripper(a.gripper)),
                            source=Source.TELEOP, step=None, model_action=None)


def teleop_source_from_profile(leader: LeaderArm, profile, sink: EventSink, clock: Clock | None = None) -> TeleopSource:
    """按 profile 建 TeleopSource (夹爪刻度 = teleop.leader_gripper_scale, 限位 = safety.gripper_limits_m)。"""
    return TeleopSource(leader, sink, clock=clock, gripper_scale=profile.teleop.leader_gripper_scale,
                        gripper_limits_m=tuple(profile.safety.gripper_limits_m))


def arbiter_teleop_kwargs(profile) -> dict:
    """Arbiter 的 Plan 3 T5 构造参数 (dt = 1/control.hz + TeleopCfg)。"""
    t = profile.teleop
    return {"dt": 1.0 / float(profile.control.hz), "teleop_blend_s": t.blend_s,
            "teleop_align_tol_rad": math.radians(t.align_tol_deg),
            "teleop_align_tol_grip_m": t.align_tol_gripper_mm / 1000.0, "pending_ttl_s": t.pending_ttl_s,
            "teleop_align_grip_ref": (profile.teleop.leader_mirror.grip_ref
                                      if profile.teleop.leader_mirror.enabled else "reading")}

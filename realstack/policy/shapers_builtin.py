"""内置动作修饰器: 夹爪 latch / 悬停强制闭爪 (+下扎) / 操作员干预偏置。

对标: 旧 vla/safety.SafetyFilter.filter 第 5 段 (gripper latch) 与第 6 段 (force_close_on_hover + descend_target),
      experiments/agilex_route/client_b.py 主循环的 intervention 块 (j2/j4/j7 bias ramp + force_grip);
      结构上对标 LeRobot processor pipeline / openpi 输出侧 transforms (逐步改写动作)。
差异: (1) 从安全过滤器里拆出, 放在安全链之前 (SafetyChain 只剩纯安全), 逐帧结果与旧代码一致
      (tests/test_shapers_builtin.py 证明); (2) SI 单位 (rad / m), 阈值按旧值换算;
      (3) latch 比较用先按 gripper_limits_m 截断的夹爪 (= 旧代码 latch 前已 clip);
      (4) 悬停判静止用"上一拍实际下发目标" (SentAware.on_sent, = 旧 _prev_action) 与按关节限位截断后的目标比较
          (旧代码比的是限位+限速后的值; 限速只在 >8°/拍 时生效, 不改变 <2° 的判定); 尚未下发过时用实测关节;
      (5) 干预偏置与夹爪覆盖都在安全链之前写入 (旧代码夹爪覆盖在 safety 之后, 但 0 / 76mm 都在 [0,100]mm 内,
          结果相同); 'reset_bias' = 旧 'r' 键 (清偏置目标 + 取消夹爪覆盖);
      (6) 来源为 HOLD 的拍原样放行且不推进内部状态 (HOLD 冻结目标不被改写; 旧代码无 HOLD);
      (7) 改动只在状态迁移时上报 sink 事件 kind="shaper" (data={name, what, ...}), 不每拍刷屏;
      (8) 多个 shaper 串联时彼此看到的是上一个的输出 (旧代码 force-close 看的是 latch 之前的夹爪) ——
          latch + hover 同开时, latch 进行中模型重新张爪 >30mm 的悬停计数会与旧代码不同 (旧 client_b 从未同开);
      (9) HOLD->恢复 (ruling P2-R2, ResumeAware.on_resume): 操作员意图 (偏置目标 / 已叠偏置 / 夹爪覆盖) 保留并继续
          按 3°/拍 ramp, 计时器 (latch 计数 / 悬停计数) 清零, 进行中的下扎取消回空闲; 旧代码无 HOLD;
          交还 (TELEOP -> POLICY, final fix wave) 同样走 on_resume: 接管期间修饰器不 apply、状态冻结, 交还拍清掉
          latch / 悬停 / 下扎; 接管期间按的偏置键 / force_close|open 照常记进意图 (on_intervention 不看来源),
          交还后从接管前的 bias_app 起按 ramp 叠上 (不跳变), 不想要就在交还前按 reset_bias;
      (10) descend_target 超出关节限位 -> 构造时 ConfigError (旧代码下扎会越过限位); 运行中下发目标连续
          15 拍不前进 (被安全链截住) -> 上报 descend_blocked 并在当前位姿闭爪, 绝不静默悬住。
      (11) policy.action_hz 解耦 (控制环快于策略步, policy/rate.py): 所有"每拍"的量都按**策略步**解释 (= 训练帧率下的
          旧语义), 构造时换算到控制拍, 使行为与控制频率无关 —— still_rad / descend_ramp_rad / bias ramp_rad (每步角度)
          × action_hz/control_hz; latch trigger_frames / descend_blocked_ticks (步数) × control_hz/action_hz 向上取整;
          hold_s / trigger_s 本来就是秒 (按 control_hz 换拍)。latch 计数在夹爪零阶保持下按拍数近似 (步边界不对齐时
          ±1 拍)。shaper_params 里显式给的值同样按每策略步解释。未解耦时不传 action_hz, 行为逐字不变。
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Protocol, runtime_checkable

import numpy as np

from realstack.config.calib import load_joint_limits
from realstack.config.schema import decoupled_action_hz
from realstack.core.errors import ConfigError
from realstack.core.events import EventSink, InterventionEvent, LoopEvent
from realstack.core.types import JointTarget, Source, TargetSample
from realstack.core.units import DEG2RAD, MM2M
from realstack.perception.hub import SensorSnapshot

from .shapers import shaper_registry


@runtime_checkable
class InterventionAware(Protocol):
    """控制循环第 ② 步 (映射 hold/resume/clear 之后) 把每个干预事件也转给有此方法的 shaper。"""

    def on_intervention(self, ev: InterventionEvent, tick: int) -> None: ...


@runtime_checkable
class ResumeAware(Protocol):
    """HOLD/FAULT -> RUNNING 时控制循环调用它代替 reset() (保留操作员意图, 只清计时器)。reset() 仅用于运行开始。"""

    def on_resume(self, tick: int) -> None: ...


@runtime_checkable
class SentAware(Protocol):
    """控制循环第 ⑥ 步 arbiter.note_sent(safe) 之后调用: 本拍实际下发的 (过安全链后的) 目标。"""

    def on_sent(self, target: JointTarget) -> None: ...


class _Emitting:
    name = "shaper"

    def __init__(self, sink: EventSink | None):
        self.sink = sink
        self._t = 0.0  # 最近一次 apply 的快照时刻 (给不带时刻的回调事件用)

    def _emit(self, tick: int, t: float, what: str, **data) -> None:
        if self.sink is not None:
            self.sink.emit(LoopEvent(tick=tick, t=t, kind="shaper", data={"name": self.name, "what": what, **data}))


def _rate_scale(control_hz, action_hz) -> float:
    """policy.action_hz 解耦时 每策略步的量 -> 每控制拍 的比例 action_hz / control_hz (<= 1); 未解耦 = 1。"""
    if action_hz is None or control_hz is None:
        return 1.0
    return float(action_hz) / float(control_hz)


def _step_ticks(n_steps, control_hz, action_hz) -> int:
    """n 个策略步 -> 控制拍数 (向上取整, 未解耦原样)。"""
    r = _rate_scale(control_hz, action_hz)
    return int(n_steps) if r == 1.0 else int(math.ceil(int(n_steps) / r - 1e-9))


def _with_gripper(sample: TargetSample, g: float) -> TargetSample:
    return replace(sample, target=JointTarget(q=sample.target.q, gripper=float(g)))


@shaper_registry.register("gripper_latch")
class GripperLatch(_Emitting):
    """连续 trigger_frames 拍 (截断后) 夹爪 < close_threshold_m -> 锁住该低值 hold_s 秒; 期间实测 < release_state_m 提前释放。"""

    name = "gripper_latch"

    def __init__(self, control_hz: float, close_threshold_m: float = 0.015, trigger_frames: int = 3,
                 hold_s: float = 3.0, release_state_m: float = 0.008,
                 gripper_limits_m: tuple[float, float] = (0.0, 0.1), sink: EventSink | None = None,
                 action_hz: float | None = None):
        super().__init__(sink)
        self.close_threshold_m = float(close_threshold_m)
        # trigger_frames = 连续几个**策略步** (解耦时换算成控制拍; 夹爪零阶保持, 一步持续 control/action 拍)
        self.trigger_frames = _step_ticks(trigger_frames, control_hz, action_hz)
        self.hold_frames = int(float(control_hz) * float(hold_s))
        self.release_state_m = float(release_state_m)
        self.lo, self.hi = float(gripper_limits_m[0]), float(gripper_limits_m[1])
        self.reset()

    def reset(self) -> None:
        self._remaining = 0
        self._value = 0.0
        self._below = 0

    def on_resume(self, tick: int) -> None:
        was = self._remaining
        self.reset()
        self._emit(tick, self._t, "resume", latch_cancelled=was > 0)

    def apply(self, sample: TargetSample, snap: SensorSnapshot) -> TargetSample:
        self._t = snap.t
        g = sample.target.gripper
        if sample.source is Source.HOLD or g is None:
            return sample
        gc = float(np.clip(g, self.lo, self.hi))
        meas = snap.arm.value.gripper
        if self._remaining > 0:  # latch 进行中
            out = _with_gripper(sample, self._value)
            self._remaining -= 1
            if meas is not None and meas < self.release_state_m:
                self._remaining = 0
                self._below = 0
                self._emit(sample.tick, snap.t, "latch_release", measured_m=float(meas))
            elif self._remaining == 0:
                self._emit(sample.tick, snap.t, "latch_expire")
            return out
        if gc < self.close_threshold_m:
            self._below += 1  # 注意: 自然到期不清零 (= 旧代码), 仍低则下一拍立即重锁
            if self._below >= self.trigger_frames:
                self._value = gc
                self._remaining = self.hold_frames
                self._emit(sample.tick, snap.t, "latch_on", value_m=gc, frames=self.hold_frames)
                return _with_gripper(sample, gc)
        else:
            self._below = 0
        return sample


def _as_target(t) -> JointTarget | None:
    """JointTarget 原样; 8 维序列按 deg/mm 换 SI。"""
    if t is None or isinstance(t, JointTarget):
        return t
    a = np.asarray(t, dtype=np.float64)
    if a.shape != (8,):
        raise ConfigError(f"descend_target 应为 8 维 [j1..j7 deg, 夹爪 mm], 得到 {a.shape}")
    return JointTarget(q=a[:7] * DEG2RAD, gripper=float(a[7] * MM2M))


@shaper_registry.register("hover_force_close")
class HoverForceClose(_Emitting):
    """张爪 (> open_m) 且关节单拍变化 < still_rad 持续 trigger_s -> 强制闭爪 (或先慢速下扎到 descend_target 再闭)。

    触发后永久生效 (直到 reset)。无 descend_target: 触发拍起夹爪 = close_m。有 descend_target: 触发拍不动,
    之后每拍关节朝目标走 <= descend_ramp_rad (起点 = 上一拍实际下发), 夹爪保持 >= descend_open_m;
    到位 (max 误差 < descend_done_rad) 后保持目标姿态并闭到 descend_target.gripper (海绵厚度, 非 0)。
    """

    name = "hover_force_close"

    def __init__(self, control_hz: float, open_m: float = 0.030, still_rad: float = math.radians(2.0),
                 trigger_s: float = 2.0, descend_target=None, descend_ramp_rad: float = math.radians(1.5),
                 descend_open_m: float = 0.045, descend_done_rad: float = math.radians(1.0),
                 close_m: float = 0.0, joint_limits_rad: np.ndarray | None = None,
                 descend_blocked_ticks: int = 15, descend_blocked_tol_rad: float = 1e-4,
                 sink: EventSink | None = None, action_hz: float | None = None):
        super().__init__(sink)
        r = _rate_scale(control_hz, action_hz)
        self.open_m = float(open_m)
        self.still_rad = float(still_rad) * r  # 每策略步 -> 每控制拍 (同一角速度)
        self.trigger_frames = int(float(control_hz) * float(trigger_s))
        self.descend_target = _as_target(descend_target)
        self.descend_ramp_rad = float(descend_ramp_rad) * r
        self.descend_open_m = float(descend_open_m)
        self.descend_done_rad = float(descend_done_rad)
        self.close_m = (float(self.descend_target.gripper) if self.descend_target is not None
                        and self.descend_target.gripper is not None else float(close_m))
        self.limits = None if joint_limits_rad is None else np.asarray(joint_limits_rad, dtype=np.float64)
        if self.limits is not None and self.descend_target is not None:
            for i, v in enumerate(np.asarray(self.descend_target.q)):
                lo, hi = self.limits[i]
                if not lo <= v <= hi:
                    raise ConfigError(f"descend_target j{i + 1}={math.degrees(v):.3f}° 超出关节限位 "
                                      f"[{math.degrees(lo):.3f}, {math.degrees(hi):.3f}]° (下扎会被安全链截住, 永远到不了)")
        self.blocked_ticks = _step_ticks(descend_blocked_ticks, control_hz, action_hz)
        self.blocked_tol_rad = float(descend_blocked_tol_rad)
        self._prev_sent: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:  # 不清 _prev_sent: 那是"上一拍下发了什么"的事实, 不是本 shaper 的判定状态
        self._count = 0
        self.active = False
        self.descend_done = False
        self._hold_q: np.ndarray | None = None   # 到位/受阻后保持的姿态
        self._block_ref: np.ndarray | None = None
        self._blocked = 0

    def on_resume(self, tick: int) -> None:
        was = "descend" if self.active and self.descend_target is not None else ("close" if self.active else "idle")
        self.reset()
        self._emit(tick, self._t, "resume", cancelled=was)

    def on_sent(self, target: JointTarget) -> None:
        self._prev_sent = np.array(target.q, dtype=np.float64)

    def apply(self, sample: TargetSample, snap: SensorSnapshot) -> TargetSample:
        self._t = snap.t
        if sample.source is Source.HOLD:
            return sample
        g = sample.target.gripper
        prev = self._prev_sent if self._prev_sent is not None else np.asarray(snap.arm.value.q, dtype=np.float64)
        if self.active:
            tgt = self.descend_target
            if tgt is None:
                return _with_gripper(sample, self.close_m)
            if not self.descend_done:
                # 后备: 下发目标连续 blocked_ticks 拍不前进 (被安全链截住) -> 在当前位姿闭爪, 不静默悬住
                if self._block_ref is not None and float(np.abs(prev - self._block_ref).max()) < self.blocked_tol_rad:
                    self._blocked += 1
                else:
                    self._blocked = 0
                self._block_ref = prev.copy()
                if self._blocked >= self.blocked_ticks:
                    self.descend_done = True
                    self._hold_q = prev.copy()
                    self._emit(sample.tick, snap.t, "descend_blocked", ticks=self._blocked, close_m=self.close_m,
                               err_rad=float(np.abs(tgt.q - prev).max()))
                    return replace(sample, target=JointTarget(q=self._hold_q, gripper=self.close_m))
                q = prev + np.clip(tgt.q - prev, -self.descend_ramp_rad, self.descend_ramp_rad)
                grip = max(g if g is not None else 0.0, self.descend_open_m)  # 下扎中保持张爪
                if float(np.abs(tgt.q - q).max()) < self.descend_done_rad:
                    self.descend_done = True
                    self._hold_q = np.array(tgt.q, dtype=np.float64)
                    self._emit(sample.tick, snap.t, "descend_done", close_m=self.close_m)
                return replace(sample, target=JointTarget(q=q, gripper=float(grip)))
            return replace(sample, target=JointTarget(q=self._hold_q, gripper=self.close_m))
        q = np.asarray(sample.target.q, dtype=np.float64)
        if self.limits is not None:
            q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        step = float(np.abs(q - prev).max())
        if g is not None and g > self.open_m and step < self.still_rad:
            self._count += 1
            if self._count >= self.trigger_frames:
                self.active = True
                self._emit(sample.tick, snap.t, "hover_trigger", frames=self.trigger_frames,
                           descend=self.descend_target is not None)
                if self.descend_target is None:
                    return _with_gripper(sample, self.close_m)
                # 有下扎目标: 本拍不动, 下一拍起 ramp
        else:
            self._count = 0
        return sample


_AXES_DEFAULT = {"j2": 1, "j4": 3, "j7": 6}


@shaper_registry.register("intervention_bias")
class InterventionBias(_Emitting):
    """操作员干预: 'bias:<axis>:<+|->' 改偏置目标 ±step_rad, 每拍实际偏置朝目标最多 ramp_rad, 叠到策略目标上;
    'force_close' / 'force_open' 覆盖夹爪; 'reset_bias' 清偏置目标并取消夹爪覆盖 (= 旧 'r')。"""

    name = "intervention_bias"

    def __init__(self, axes: dict | None = None, step_rad: float = math.radians(5.0),
                 ramp_rad: float = math.radians(3.0), open_m: float = 0.076, close_m: float = 0.0,
                 sink: EventSink | None = None, control_hz: float | None = None, action_hz: float | None = None):
        super().__init__(sink)
        self.axes = dict(_AXES_DEFAULT if axes is None else axes)
        self.step_rad = float(step_rad)
        self.ramp_rad = float(ramp_rad) * _rate_scale(control_hz, action_hz)  # 每策略步 -> 每控制拍
        self.open_m = float(open_m)
        self.close_m = float(close_m)
        self._tick = -1
        self.reset()

    def reset(self) -> None:
        self.bias_tgt = {k: 0.0 for k in self.axes}
        self.bias_app = {k: 0.0 for k in self.axes}
        self.force_grip: float | None = None

    def on_resume(self, tick: int) -> None:
        """P2-R2: 意图 (bias_tgt / bias_app / force_grip) 全保留, bias_app 从当前值继续 ramp, 不跳变。"""
        self._tick = tick
        self._emit(tick, self._t, "resume", bias_tgt=dict(self.bias_tgt), bias_app=dict(self.bias_app),
                   force_grip=self.force_grip)

    def on_intervention(self, ev: InterventionEvent, tick: int | None = None) -> None:
        if tick is not None:
            self._tick = tick
        a = ev.action
        if a.startswith("bias:"):
            parts = a.split(":")
            if len(parts) != 3 or parts[1] not in self.axes or parts[2] not in ("+", "-"):
                return
            self.bias_tgt[parts[1]] += self.step_rad if parts[2] == "+" else -self.step_rad
            self._emit(self._tick, ev.t, "bias_target", axis=parts[1], target_rad=self.bias_tgt[parts[1]])
        elif a == "force_close":
            self.force_grip = self.close_m
            self._emit(self._tick, ev.t, "force_close", gripper_m=self.close_m)
        elif a == "force_open":
            self.force_grip = self.open_m
            self._emit(self._tick, ev.t, "force_open", gripper_m=self.open_m)
        elif a == "reset_bias":
            for k in self.bias_tgt:
                self.bias_tgt[k] = 0.0
            self.force_grip = None
            self._emit(self._tick, ev.t, "reset")

    def apply(self, sample: TargetSample, snap: SensorSnapshot) -> TargetSample:
        self._tick = sample.tick
        self._t = snap.t
        if sample.source is Source.HOLD:
            return sample
        q = np.array(sample.target.q, dtype=np.float64)
        for nm, idx in self.axes.items():
            self.bias_app[nm] += float(np.clip(self.bias_tgt[nm] - self.bias_app[nm], -self.ramp_rad, self.ramp_rad))
            q[idx] += self.bias_app[nm]
        biased = any(v != 0.0 for v in self.bias_app.values())
        if not biased and self.force_grip is None:
            return sample
        grip = sample.target.gripper if self.force_grip is None else self.force_grip
        return replace(sample, target=JointTarget(q=q, gripper=grip))


_PARAM_KEY = {"gripper_latch": "latch", "hover_force_close": "hover_force_close",
              "intervention_bias": "intervention_bias"}


def create_shaper(name: str, profile, sink: EventSink | None = None):
    """按名字建 shaper: 内置的注入 control_hz / 限位 / sink + profile.policy.shaper_params 对应段; 其他名字无参创建。"""
    if name not in _PARAM_KEY:
        return shaper_registry.create(name)
    params = dict(getattr(profile.policy.shaper_params, _PARAM_KEY[name]))
    if name == "gripper_latch":
        kw = {"control_hz": profile.control.hz, "gripper_limits_m": tuple(profile.safety.gripper_limits_m)}
    elif name == "hover_force_close":
        kw = {"control_hz": profile.control.hz, "joint_limits_rad": load_joint_limits(profile.safety.joint_limits_file)}
    else:
        kw = {}
    ahz = decoupled_action_hz(profile)
    if ahz is not None:  # 解耦: 逐拍量按策略步解释再换算 (未解耦不传, 构造参数与旧版逐字相同)
        kw.update(control_hz=profile.control.hz, action_hz=ahz)
    kw.update(params)
    kw["sink"] = sink
    try:
        return shaper_registry.create(name, **kw)
    except TypeError as e:
        raise ConfigError(f"shaper '{name}' 参数错误 (policy.shaper_params.{_PARAM_KEY[name]}={params}): {e}") from e

"""SafetyFilter + ActionWatchdog — 全在 client 端兜底。

依赖 (软依赖):
  - numpy: 必装
  - ruckig: 装了就走 jerk-limited online,没装就 fallback 到纯 clip + EMA smooth

设计原则:
  - 接口与 openpi_client.action_chunk_broker 配套, broker 取出每帧 action 后,
    在 Runtime 的 environment.apply_action() 内部先过 SafetyFilter 再下发硬件
  - 任何无法挽救的输入 (NaN / Inf / cycle-too-long) 一律 fallback 到上一帧 hold

物理范围 (来自 NERO SDK 出厂预设, 实跑后再按真机校准):
  - JOINT_LIMITS_DEG 抄自 pyAgxArm/api/constants.py L77-86
    (ROBOT_JOINT_LIMIT_PRESET_DEG['nero'], SDK 自己会在 move_j 内 clamp).
    j1 ±155°, j2 ±100°, j3 ±158°, j4 [-58, +123], j5 ±158°, j6 [-42, +55], j7 ±90°
    注意 j4 / j6 是不对称范围, 不要简单写 ±N
  - 夹爪 0~100 mm (2 指版量到的全开 ~70mm, 这里用 100mm 兜底, 真机校准时改)

参考: docs/05_vla_server_protocol.md §6 Safety
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np

from .protocol import ACTION_DIM_NERO

# === 物理限位 — 默认值来自 SDK 出厂预设, 实测有出入 (例如 j4 / j6 因安装方向偏移) ===
# 长度 = 8 (7 joint deg + 1 gripper mm)
# 数值来源: pyAgxArm/api/constants.py ROBOT_JOINT_LIMIT_PRESET_DEG['nero']
# 用户校准时: 跑 nero_data_ui 拖到极限, 看 Follow J 行的 deg 值, 改这里
JOINT_LIMITS_DEG = np.array(
    [
        [-155.0, 155.0],  # j1 (NERO SDK 默认)
        [-100.0, 100.0],  # j2 (SDK 默认; v1/500 不飞所以放开)
        [-158.0, 158.0],  # j3
        [ -58.0, 123.0],  # j4 (SDK 默认)
        [-158.0, 158.0],  # j5
        [ -42.0,  55.0],  # j6  ← 不对称
        [ -90.0,  90.0],  # j7
    ],
    dtype=np.float32,
)
GRIPPER_LIMIT_MM = np.array([0.0, 100.0], dtype=np.float32)

# === 单帧 Δ 限幅 ===
# 50Hz 控制下 8°/frame ≈ 400°/s (训练 ep0 j2 0→200° 用 3s = 67°/s, 模型 chunk[0] 偶发 23°/帧)
# 3°/frame 太严, 实测让 j2 raw 23°→safe 0.9° (26x 延迟), 模型 reach+grasp 节奏完全跟不上
MAX_JOINT_DELTA_DEG_PER_FRAME = 8.0
MAX_GRIPPER_DELTA_MM_PER_FRAME = 5.0  # gripper 已 bypass, 这个常量没用了


def _try_import_ruckig():
    """软依赖: 装了就用,没装就 fallback,启动时打印一行提示。"""
    try:
        import ruckig  # type: ignore
        return ruckig
    except ImportError:
        print(
            "[SafetyFilter] ruckig 没装, fallback 到纯 clip + EMA smooth. "
            "如需 jerk-limited 平滑: pip install ruckig"
        )
        return None


class SafetyFilter:
    """对每一帧 action 做物理限位 + Δ 限幅 + NaN 防护 + (可选) ruckig 平滑。

    使用:
        sf = SafetyFilter(initial_state=robot.read_joint_8d())
        for frame in action_chunk:           # frame shape = (8,)
            safe = sf.filter(frame)          # 1D (8,)
            robot.apply(safe)
    或:
        sf.filter_chunk(chunk)               # 整 chunk (T, 8) → (T, 8)
    """

    def __init__(
        self,
        initial_state: Optional[np.ndarray] = None,
        max_joint_delta_deg: float = MAX_JOINT_DELTA_DEG_PER_FRAME,
        max_gripper_delta_mm: float = MAX_GRIPPER_DELTA_MM_PER_FRAME,
        use_ruckig: bool = True,
        control_hz: float = 50.0,
        ema_alpha: float = 0.7,
        use_latch: bool = True,
        force_close_on_hover: bool = False,
        descend_target: Optional[np.ndarray] = None,
        descend_ramp_deg: float = 1.5,
    ):
        self.max_dj = float(max_joint_delta_deg)
        self.max_dg = float(max_gripper_delta_mm)
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.ema_alpha = float(ema_alpha)
        # use_latch=False: 关夹爪 latch, 让模型真实夹爪时序裸露 (B 首测看模型学没学会闭-保持-松)
        self.use_latch = bool(use_latch)

        # === Force-close-on-hover (调试测试, 默认关) ===
        # 目的: 判别 "悬海绵正上方不闭爪" 是 触发软(Fix A) 还是 深度不够。
        # 检测 张爪(raw.grip>阈值) + 关节静止(单帧变化<阈值) 持续 N 秒 = 悬停, 强制闭爪到 0 并永久 hold。
        # czj 跑一次看: 夹住海绵=触发问题(锐化数据重训), 抓空=深度问题(得先治下扎)。
        # descend_target: 8 维 [j1..j7 deg, grip mm] = 训练 grasp 标准姿态。给了就"悬停→下扎到该姿态→闭爪",
        # 不给就退化成原 force-close (悬停直接闭)。闭合值取 target[7] (海绵厚度~15mm), 不是 0 (避免 crush)。
        self.force_close_on_hover = bool(force_close_on_hover) or (descend_target is not None)
        self.descend_target = (
            np.asarray(descend_target, dtype=np.float32) if descend_target is not None else None
        )
        self.descend_ramp_deg = float(descend_ramp_deg)       # 下扎每帧关节步进 (慢速安全)
        self._fc_hover_open_mm = 30.0                          # raw.grip > 30mm 视为张爪
        self._fc_joint_still_deg = 2.0                         # 单帧关节最大变化 < 2° 视为静止
        self._fc_trigger_frames = int(self.control_hz * 2.0)  # 悬停 2s 触发
        self._fc_close_mm = float(self.descend_target[7]) if self.descend_target is not None else 0.0
        self._fc_hover_count = 0
        self._fc_active = False
        self._descend_done = False

        # === Gripper latch (防 chunk 切换覆盖闭爪信号) ===
        # 问题: 训练数据 grasp closure 平均 3.36s (60-100+ 帧 @ 30Hz), 但 chunk 只 533ms (16 帧).
        # model 在 chunk[15] 给闭爪指令 5 帧 (~200ms) 后, 新 chunk[0] 又跳回 60mm 张爪, 覆盖闭爪.
        # 修法: 检测连续 N 帧 raw.grip < 阈值 = model 想闭爪, latch 这个低值 K 帧防覆盖.
        # latch 期间 state.grip 真到位 (<5mm) 提前释放, 防错误 latch 卡住.
        self._latch_close_threshold_mm = 15.0   # raw.grip < 15mm 视为想闭爪
        self._latch_trigger_count = 3            # 连续 3 帧 raw < 阈值才触发
        self._latch_hold_frames = int(self.control_hz * 3.0)  # latch 3s (~90 帧 @ 30Hz)
        self._latch_state_ok_mm = 8.0            # state.grip < 8mm 视为已闭到位, 提前释放
        self._latch_remaining = 0
        self._latch_value = 0.0
        self._below_count = 0

        # 上一帧"成功下发"的 action,作为 hold / Δ-clip 基线
        if initial_state is None:
            self._prev_action: Optional[np.ndarray] = None
        else:
            self._prev_action = np.asarray(initial_state, dtype=np.float32).copy()

        # ruckig (可选)
        self.ruckig_mod = _try_import_ruckig() if use_ruckig else None
        self._ruckig_otg = None
        if self.ruckig_mod is not None:
            self._init_ruckig()

    # ------------------------------------------------------------------
    # ruckig setup (jerk-limited online trajectory generator)
    # ------------------------------------------------------------------
    def _init_ruckig(self):
        """初始化 ruckig OTG。

        参数 (vel/acc/jerk) 是粗略保守值,实跑后用户按 NERO 真机表现 tune。
        """
        try:
            R = self.ruckig_mod
            # DOF = 8 (7 joint + 1 gripper),控制周期 = dt
            self._ruckig_otg = R.Ruckig(ACTION_DIM_NERO, self.dt)
            self._ruckig_inp = R.InputParameter(ACTION_DIM_NERO)
            self._ruckig_out = R.OutputParameter(ACTION_DIM_NERO)

            # 限位 — 7 关节 + 1 夹爪 (单位混 deg / mm, ruckig 不关心单位只关心数值)
            # max_velocity / acc / jerk 按经验值, 用户实跑可改
            self._ruckig_inp.max_velocity = [180.0] * 7 + [200.0]      # deg/s, mm/s
            self._ruckig_inp.max_acceleration = [360.0] * 7 + [400.0]  # deg/s², mm/s²
            self._ruckig_inp.max_jerk = [1800.0] * 7 + [2000.0]        # deg/s³, mm/s³
        except Exception as e:
            print(f"[SafetyFilter] ruckig 初始化失败 {e!r}, fallback EMA")
            self.ruckig_mod = None
            self._ruckig_otg = None

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def filter(self, action: np.ndarray, state_gripper_mm: Optional[float] = None) -> np.ndarray:
        """单帧 (8,) → 安全 (8,). state_gripper_mm 可选, 用于 latch 提前释放判断."""
        a = np.asarray(action, dtype=np.float32).copy()
        if a.shape != (ACTION_DIM_NERO,):
            raise ValueError(f"action shape must be ({ACTION_DIM_NERO},), got {a.shape}")

        # 1) NaN / Inf 防护 — 直接退回 hold (上一帧)
        if not np.isfinite(a).all():
            if self._prev_action is not None:
                print("[SafetyFilter] NaN/Inf in action, hold last frame")
                return self._prev_action.copy()
            # 启动时还没 prev,只能 zero
            print("[SafetyFilter] NaN/Inf in action AND no prev, zero")
            a = np.zeros(ACTION_DIM_NERO, dtype=np.float32)

        # 2) per-joint 物理限位
        a[:7] = np.clip(a[:7], JOINT_LIMITS_DEG[:, 0], JOINT_LIMITS_DEG[:, 1])
        a[7] = float(np.clip(a[7], GRIPPER_LIMIT_MM[0], GRIPPER_LIMIT_MM[1]))
        # Gripper bypass: 二指夹爪本质是开/合两态, 训练数据 ep0 演化是 0→71 一次性跨度.
        # delta_clip + EMA 会把 raw 27mm 磨成 1.5mm/帧, 16-step chunk 内永远爬不到目标.
        # 保留 grip raw (已 clip 到 [0, 100]), 跳过 delta + EMA, 直接返回前由 prev[7] 占位.
        gripper_target = a[7]

        # 3) per-frame Δ 限幅 — 仅 joints, gripper 跳过 (二指夹爪不需要 smooth)
        if self._prev_action is not None:
            d = a - self._prev_action
            d[:7] = np.clip(d[:7], -self.max_dj, self.max_dj)
            # d[7] 不限, gripper 走直通
            a[:7] = self._prev_action[:7] + d[:7]

        # 4) 平滑已去掉 — 业界 (openpi/lerobot/droid/aloha) 真机 client 全部 raw 直发,
        # EMA 引入相位滞后, 跟 action chunk 时序设计冲突, contact 时机敏感动作会差一拍.
        # delta clip 已足够防"模型甩飞", NaN+limit 保护边界. 完事.
        a[7] = gripper_target  # gripper 直通

        # 5) Gripper latch — 防 chunk 切换覆盖闭爪信号
        # 训练 grasp closure 3.36s 但 chunk 只 533ms, model 闭爪信号 5 帧后被新 chunk 60mm 覆盖.
        # 检测连续 N 帧 raw < 阈值 → latch 低值 K 帧, state 到位则提前释放.
        raw_grip = gripper_target
        if self.use_latch:
            if self._latch_remaining > 0:
                # latch 进行中, 强制 hold 低值
                a[7] = self._latch_value
                self._latch_remaining -= 1
                # state 到位 → 提前释放
                if state_gripper_mm is not None and state_gripper_mm < self._latch_state_ok_mm:
                    self._latch_remaining = 0
                    self._below_count = 0
            else:
                # 监测 raw, 连续低值触发 latch
                if raw_grip < self._latch_close_threshold_mm:
                    self._below_count += 1
                    if self._below_count >= self._latch_trigger_count:
                        self._latch_value = float(raw_grip)
                        self._latch_remaining = self._latch_hold_frames
                        a[7] = self._latch_value
                        print(f"[SafetyFilter] gripper latch ON: hold {raw_grip:.1f}mm for {self._latch_hold_frames} frames")
                else:
                    self._below_count = 0

        # 6) Force-close / 下扎验证 (默认关) — 悬停判别器, 最后裁决覆盖
        if self.force_close_on_hover:
            if self._fc_active:
                if self.descend_target is not None:
                    # 下扎模式: 慢速 ramp 关节到训练 grasp 姿态, 到位再闭爪 (闭到海绵厚度不是0)
                    tgt = self.descend_target[:7]
                    if not self._descend_done:
                        cur = self._prev_action[:7] if self._prev_action is not None else a[:7]
                        step = np.clip(tgt - cur, -self.descend_ramp_deg, self.descend_ramp_deg)
                        a[:7] = cur + step
                        a[7] = max(gripper_target, 45.0)  # 下扎中保持张爪, 别提前闭撞
                        if float(np.abs(tgt - a[:7]).max()) < 1.0:
                            self._descend_done = True
                            print(f"[SafetyFilter] ★ 下扎到位 (j4={a[3]:.0f}° → 训练{tgt[3]:.0f}°), 闭爪到 {self._fc_close_mm:.0f}mm. 看夹住没!")
                    else:
                        a[:7] = tgt              # 保持 grasp 姿态
                        a[7] = self._fc_close_mm  # 闭到海绵厚度 (~15mm)
                else:
                    a[7] = self._fc_close_mm  # 无下扎目标: 原 force-close 直接闭 (看能否抓住)
            else:
                joint_step = (
                    float(np.abs(a[:7] - self._prev_action[:7]).max())
                    if self._prev_action is not None else 99.0
                )
                grip_open = gripper_target > self._fc_hover_open_mm
                if grip_open and joint_step < self._fc_joint_still_deg:
                    self._fc_hover_count += 1
                    if self._fc_hover_count >= self._fc_trigger_frames:
                        self._fc_active = True  # 下一帧起进入下扎/闭爪 (本帧不动, 留给 _fc_active 分支)
                        if self.descend_target is not None:
                            print(
                                f"[SafetyFilter] ★ 悬停 {self._fc_trigger_frames} 帧触发 → 开始下扎到训练 grasp 姿态 "
                                f"(j4 {a[3]:.0f}°→{self.descend_target[3]:.0f}°), 慢速 ramp 后闭爪. 急停在手!"
                            )
                        else:
                            a[7] = self._fc_close_mm
                            print(
                                f"[SafetyFilter] ★ FORCE-CLOSE 触发: 悬停 {self._fc_trigger_frames} 帧 → "
                                f"强制闭爪到 {self._fc_close_mm}mm 并 hold. 夹住=触发问题 / 抓空=深度问题"
                            )
                else:
                    self._fc_hover_count = 0

        self._prev_action = a.copy()
        return a

    def filter_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """(T, 8) → (T, 8) 整 chunk 走一遍 filter。"""
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[1] != ACTION_DIM_NERO:
            raise ValueError(f"chunk shape must be (T, {ACTION_DIM_NERO}), got {chunk.shape}")
        out = np.empty_like(chunk)
        for t in range(chunk.shape[0]):
            out[t] = self.filter(chunk[t])
        return out

    # ------------------------------------------------------------------
    # 内部 — smoothing
    # ------------------------------------------------------------------
    def _smooth(self, target: np.ndarray) -> np.ndarray:
        if self._ruckig_otg is not None and self._prev_action is not None:
            try:
                R = self.ruckig_mod
                self._ruckig_inp.current_position = self._prev_action.tolist()
                self._ruckig_inp.current_velocity = [0.0] * ACTION_DIM_NERO
                self._ruckig_inp.current_acceleration = [0.0] * ACTION_DIM_NERO
                self._ruckig_inp.target_position = target.tolist()
                self._ruckig_inp.target_velocity = [0.0] * ACTION_DIM_NERO
                self._ruckig_inp.target_acceleration = [0.0] * ACTION_DIM_NERO
                # 跑一步 — Working / Finished 都是合法 (Error 才退回 EMA)
                result = self._ruckig_otg.update(self._ruckig_inp, self._ruckig_out)
                if result in (R.Result.Working, R.Result.Finished):
                    return np.asarray(self._ruckig_out.new_position, dtype=np.float32)
            except Exception as e:
                # ruckig 偶尔出问题就 fallback 别炸
                print(f"[SafetyFilter] ruckig step error {e!r}, fallback EMA")

        # EMA fallback (无 prev / 无 ruckig / ruckig 报错)
        if self._prev_action is None:
            return target
        return self.ema_alpha * target + (1.0 - self.ema_alpha) * self._prev_action

    # ------------------------------------------------------------------
    # 重置 — reset 到新基线 (例如 env.reset() 之后)
    # ------------------------------------------------------------------
    def reset_baseline(self, state: np.ndarray):
        self._prev_action = np.asarray(state, dtype=np.float32).copy()


class ActionWatchdog:
    """监控 server 推理流是否卡死。

    用法 (Runtime 主循环里每收到一个 chunk 就调一次 feed()):

        wd = ActionWatchdog(soft_stop_cb=lambda: env.soft_stop())
        ...
        chunk = client.infer(obs)["actions"]
        wd.feed()
        ...
        action = safety.filter(chunk[i])
        if wd.is_idle_long():
            action = wd.last_safe_action  # hold

    阈值:
      idle > IDLE_HOLD_S  → 沿用末帧 (is_idle_long 返回 True)
      idle > IDLE_STOP_S  → 调 soft_stop_cb (一次性触发,需手动 reset)
    """

    IDLE_HOLD_S = 1.0
    IDLE_STOP_S = 3.0

    def __init__(
        self,
        soft_stop_cb: Optional[Callable[[], None]] = None,
        idle_hold_s: float = IDLE_HOLD_S,
        idle_stop_s: float = IDLE_STOP_S,
    ):
        self.idle_hold_s = float(idle_hold_s)
        self.idle_stop_s = float(idle_stop_s)
        self._cb = soft_stop_cb
        self._last_feed_ts: float = time.monotonic()
        self._stop_fired = False
        self.last_safe_action: Optional[np.ndarray] = None

    def feed(self, last_action: Optional[np.ndarray] = None):
        """收到新 chunk / 成功下发了一帧 → 心跳。"""
        self._last_feed_ts = time.monotonic()
        self._stop_fired = False
        if last_action is not None:
            self.last_safe_action = np.asarray(last_action, dtype=np.float32).copy()

    def idle_s(self) -> float:
        return time.monotonic() - self._last_feed_ts

    def is_idle_long(self) -> bool:
        """超过 hold 阈值 → 上层应改成沿用 last_safe_action。"""
        return self.idle_s() > self.idle_hold_s

    def check_soft_stop(self) -> bool:
        """超过 stop 阈值 → 调一次 soft_stop_cb。 返回是否触发。"""
        if self.idle_s() > self.idle_stop_s and not self._stop_fired:
            self._stop_fired = True
            if self._cb is not None:
                try:
                    self._cb()
                except Exception as e:
                    print(f"[ActionWatchdog] soft_stop_cb raised {e!r}")
            return True
        return False

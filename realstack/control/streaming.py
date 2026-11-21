"""流式运动后端: 控制环 (30 Hz) 只推目标, 独立线程按 rate_hz 插值后 move_js 下发。

对标: ros2_control JointTrajectoryController (控制器自己的 update 周期在两个目标之间插值, 跑在 controller_manager
      线程) + libfranka 的 "通信超时 -> 停" 看门狗; SDK 侧 = pyAgxArm nero move_js (JS 模式, 无平滑无规划,
      官方注释 "Risk level: EXTREMELY HIGH" —— 所以平滑只能由我们这层的插值提供)。
差异: 只做线性内插, 永不外推 (见 interp.py); 卡顿检测 (Plan 1 R13 留下的): 最新目标陈旧 > stale_s ->
      不再插值, 重复最后一次实际发出的 q (正常情况下 = 最后目标, 因 stale_s > 控制周期, 段早已走完),
      并 write_faults.fail("stale_target") 每次陈旧只报一次; 恢复 (或写失败) 后的第一段从 "最后一次实际
      发出的 q" 起步, 绝不跳变; 首段起点 = start() 时读到的臂实测 q (读不到就拒绝启动)。
      每次下发再按 max_speed_rad_s / rate_hz 逐关节钳在 "上一次实际发出的 q" 附近 (fix round 1: 两个目标
      背靠背推入时, 新段从插值中途起步会把剩余量叠到下一段上, 单发可超安全链限速 —— 钳位是最后一道保证)。
      rate_hz 无默认值 (需上机标定, 见 realstack/docs/TUNING_ON_ROBOT.md)。
      step(now) 是全部单步逻辑, 线程只负责定时调它 (测试不起线程, 用 FakeClock 逐步驱动)。
      set_target 不碰硬件 (只 push, 持锁极短); 夹爪按控制频率写 = 每个新目标写一次, 由线程发出。
      ⚠ write_faults 在这里按 "每次发送" (rate_hz, 如 100 Hz) 计数, 不是按控制帧 (30 Hz): fault_hold_after=3
        意味着连续 3 次发送失败 (~30 ms) 就 HOLD, 比 movej 后端更敏感。
      线程里的 write_faults.fail/ok 跨线程进 SafetyState (其模式迁移已加锁) / 事件 sink。
      发送线程死后 set_target: motion_thread_dead 事件 + 控制台一行各只报一次 (每次 start 重新武装);
      write_faults.fail 只在 FaultCounter 计数 < hold_after 时调 (到 HOLD 即停, 不每拍刷 fault 事件;
      resume 清计数后线程仍死 -> 再 fail 到 HOLD)。stale_s 默认值取 schema.STALE_S_DEFAULT (唯一来源)。

Ruckig 平滑 (D42 / D43, 2026-11-14; smoothing=None 时以上行为逐字不变):
  smoothing={"speed_percent", "accel", "jerk"} 时, 每次下发不再取线性插值本身, 而是让 online_ruckig.OnlineTracker
  跟踪插值参考 (目标 = 参考在下一个发送时刻的位置 + 段斜率), 命令流 v / a / j 全程限幅, 新目标只换参考不清状态。
  - v 上限 = 固件 max_spd (start() 时经 arm.joint_speed_limits() 只读读入, 读不到拒绝启动) x speed_percent / 100,
    再逐关节不超过 max_speed_rad_s; accel / jerk 是上机再调的初值。
  - 只在策略驱动时生效: 控制环每拍调 set_smoothing(policy=非人驱动, hold=非 RUNNING); 遥操 / 接管 (采集数据) 走旧路径。
    切换在下一次 set_target 时原子生效: 开 -> 生成器从最后实际发出的 q + 最近两次发送的差分速度起步 (不当静止,
    否则 move_js 上是速度阶跃); 关 -> 新段从最后实际发出的 q 起步 (= 原 resync)。
  - 陈旧 / HOLD / FAULT: 生成器用速度接口在 a / j 限内刹到 0 (不回退, 不再走向最后目标 —— 平滑跟踪可能落后目标
    好几度, 照旧"走到最后目标"会在 HOLD 后继续动), 停住后保持; 陈旧故障照旧只报一次; 恢复后新段从停住的 q 起步。
  - Ruckig 出错 -> 本拍保持在最后实际发出的 q + write_faults.fail("ruckig: ..."), 生成器从那里静止重起 (不把原始插值
    当成功发出)。夹爪不进 Ruckig。joint_limits=(7,2) 时交给生成器的 q_bounds (与 ROS 适配同一份逻辑, czj 11-14
    "ROS 也改成钳位, 和 streaming 统一"): 跟踪在折返处越过末目标 ~1 deg 时只拦继续往外, 越过的那个关节钳在限位上
    并停下 (v = a = 0), 其它关节不受影响; 起点本就在限位外时不硬拉回 (跳变); 计数 limit_clamped。
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque

import numpy as np

from realstack.config.schema import STALE_S_DEFAULT, check_rate_hz, check_stale_s
from realstack.control.base import FaultSink, motion_registry
from realstack.control.interp import Interpolator
from realstack.control.online_ruckig import Limits, OnlineTracker, RuckigFailure
from realstack.core.clock import Clock
from realstack.core.errors import ConfigError, HardwareError
from realstack.core.events import LoopEvent
from realstack.core.types import JointTarget
from realstack.hw.base import ArmDriver, GripperDriver

_SEED_READ_TRIES = 3
_SPIN_S = 0.0015  # 最后 1.5 ms 自旋 (sleep(0) 让出 GIL), 避开 Windows 粗粒度 sleep
_JOIN_TIMEOUT_S = 2.0


class _StreamingBase:
    NAME = "streaming"

    def __init__(self, arm: ArmDriver, gripper: GripperDriver | None, gripper_force_n: float,
                 write_faults: FaultSink, clock: Clock, rate_hz: float | None, stale_s: float = STALE_S_DEFAULT,
                 dt_control: float = 1.0 / 30.0, *, max_speed_rad_s: float, sink=None, send_transform=None,
                 smoothing: dict | None = None, joint_limits=None):
        self.rate_hz = check_rate_hz(rate_hz, self.NAME)
        self.stale_s = check_stale_s(stale_s, float(dt_control))
        v = float(max_speed_rad_s)
        if not (np.isfinite(v) and v > 0):
            raise ConfigError(f"{self.NAME}: max_speed_rad_s 必须为有限正数, 得到 {max_speed_rad_s!r}")
        self.max_speed = v
        self.max_step = v / self.rate_hz  # 每次发送每关节最大位移 (rad)
        self.send_transform = send_transform  # 只有 StreamingJSBackend._send 用 (重力下垂补偿, control/sag.py)
        self.arm = arm
        self.gripper = gripper
        self.force = float(gripper_force_n)
        self.faults = write_faults
        self.sink = sink
        self.clock = clock
        self.interp = Interpolator(dt_control)
        self._lock = threading.Lock()
        self._anchor: np.ndarray | None = None  # 最后一次实际 (成功) 发出的 q; 或 start 时读到的实测 q
        self._resync = True                     # True -> 下一个 push 的段起点 = _anchor
        self._pending_grip: float | None = None
        self._stale = False
        self.stale_count = 0
        self.clamped = 0
        self.sent = 0
        self.errors = 0
        self.n_targets = 0
        self._last_step_t: float | None = None
        self._intervals = deque(maxlen=2000)  # 相邻两次 step 的间隔 (s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._dead_reported = False  # motion_thread_dead 已报过 (只报一次)
        self.last_error: str | None = None
        # ---- Ruckig 平滑 (smoothing=None: 全部不生效) ----
        self._smooth_cfg = _check_smoothing(smoothing, self.NAME)
        self._jl = None if joint_limits is None else _check_joint_limits(joint_limits, self.NAME)
        self._tracker: OnlineTracker | None = None   # start() 读到固件 max_spd 后建
        self._want_smooth = self._smooth_cfg is not None  # 控制环 set_smoothing 设; 缺省 = 策略驱动
        self._smooth_active = False                  # 当前是否由生成器出命令 (只在 start / set_target 里切换)
        self._hold = False                           # 控制环: 非 RUNNING (HOLD / FAULT) -> 平滑模式下刹停
        self._prev_anchor: np.ndarray | None = None  # 倒数第二次成功发出的 q (切入平滑时估速度)
        self._sent_va: tuple | None = None           # 最后成功发出那一拍的生成器 (v, a)
        self._step_since: float | None = None        # 发送线程当前这次 step 开始的时刻 (不在 step 里 = None)
        self._hang_reported = False
        self.hang_s = max(0.25, 10.0 / self.rate_hz)  # 一次下发超过它没返回 = 卡死 (正常一拍 < 1/rate)
        self.ruckig_errors = 0
        self._clamp_reported = False                 # smoothing_limit_clamp 事件只报一次
        # 执行回执 (D30/D34/D35, control/receipts.py): None = 不记 (旧行为)。_ref_arm = 当前段对应的 submit seq,
        # 段终点 (未被限速截断) 发出后清掉并记 written; 终点写到之前来了新目标 -> superseded。_ref_grip 同理。
        self._receipts = None
        self._ref_arm: int | None = None
        self._ref_grip: int | None = None
        self._seg_clamped = False

    def bind_receipts(self, log) -> None:
        """loop 构造时注入 ReceiptLog; 之后 set_target 要带 ref (= submit seq)。"""
        self._receipts = log

    # ---- 事件 / 故障 (线程里也会调: 自身绝不抛) ----
    def _emit(self, kind: str, data: dict) -> None:
        if self.sink is None:
            return
        try:
            self.sink.emit(LoopEvent(tick=-1, t=self.clock.now(), kind=kind, data={"backend": self.NAME, **data}))
        except Exception:
            pass

    def _fail(self, detail: str) -> None:
        try:
            self.faults.fail(detail)
        except Exception:
            pass

    # ---- 起点 ----
    def seed(self, q) -> None:
        q = np.asarray(q, dtype=np.float64).copy()
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError(f"seed q 非法: {q!r}")
        with self._lock:
            self._anchor = q
            self._prev_anchor = None
            self._sent_va = None
            self._resync = True

    def seed_from_arm(self) -> None:
        err = None
        for _ in range(_SEED_READ_TRIES):
            try:
                self.seed(self.arm.read().q)
                return
            except Exception as e:
                err = e
        raise HardwareError(f"{self.NAME}: 启动时读不到臂实测 q, 拒绝启动 (首段会跳变): {err!r}")

    # ---- MotionBackend ----
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.seed_from_arm()
        if self._smooth_cfg is not None:
            self._start_smoothing()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"Motion[{self.NAME}]")
        self._started = True
        self._dead_reported = False
        self._thread.start()

    def stop(self) -> None:
        self._started = False
        self._stop.set()
        th = self._thread
        if th is not None:
            th.join(timeout=_JOIN_TIMEOUT_S)
            if th.is_alive():
                msg = f"{self.NAME}: 发送线程 {_JOIN_TIMEOUT_S}s 内未退出 (可能卡在 SDK 写)"
                print(f"[realstack] WARNING {msg}", flush=True)
                self._emit("backend_stop_timeout", {"timeout_s": _JOIN_TIMEOUT_S})
            else:
                self._thread = None
        with self._lock:
            self._resync = True

    def set_target(self, t: JointTarget, ref: int | None = None) -> bool:
        """推一个新目标 (不碰硬件)。返回 True = 已进插值队列 (accepted, **不是已写**); False = 发送线程已死。"""
        now = self.clock.now()
        sup = []
        with self._lock:
            if self._ref_arm is not None:  # 上一段终点还没写到就被顶掉 (streaming 常态)
                end = None if self.interp.empty else np.asarray(self.interp.latest.q, dtype=np.float64)
                res = None if (end is None or self._anchor is None) else float(np.max(np.abs(self._anchor - end)))
                sup.append((self._ref_arm, "arm", res, self._seg_clamped))
            if t.gripper is not None and self._ref_grip is not None:
                sup.append((self._ref_grip, "gripper", None, None))
            switched = self._commit_smoothing()
            start = self._anchor if (self._resync or self.interp.empty or switched
                                     or (self._smooth_active and self._hold)) else None
            self.interp.push(t, now, start=start)
            self._resync = False
            self._ref_arm, self._seg_clamped = ref, False
            if t.gripper is not None:
                self._pending_grip = float(t.gripper)
                self._ref_grip = ref
            self.n_targets += 1
            log = self._receipts
            if log is not None:  # 后端锁内追加 (ReceiptLog 是叶子锁, 没有先拿它再拿后端锁的路径 -> 不会死锁)
                for r, part, res, cl in sup:
                    log.superseded(r, part, residual_rad=res, clamped=cl, t=now)
        since = self._step_since
        if self._started and since is not None and now - since > self.hang_s:
            # 2026-11-16 真机: 从臂 CAN 断开时 move_js 写阻塞, 线程活着但一帧不发, 旧代码不报 (整轮 "ok" 空跑)。
            if not self._hang_reported:
                self._hang_reported = True
                print(f"[realstack] !!! {self.NAME}: 发送线程卡在一次下发里 {now - since:.2f}s (CAN 写阻塞? 线 / 接头 / "
                      "从臂掉电) —— 将转 HOLD, 停下排查", flush=True)
                self._emit("motion_thread_hung", {"stuck_s": now - since})
            cnt, lim = getattr(self.faults, "count", None), getattr(self.faults, "hold_after", None)
            if cnt is None or lim is None or cnt < lim:
                self._fail(f"{self.NAME}: 发送线程卡住 {now - since:.2f}s, 目标未下发")
        elif since is None or now - since <= self.hang_s:
            self._hang_reported = False
        if self._started and (self._thread is None or not self._thread.is_alive()):
            # 线程死了 = 目标再也不会下发。事件 + 控制台只报一次 (每次 start 重新武装); fail 只在
            # FaultCounter 计数未达 HOLD 阈值时调 (到 HOLD 后不再每拍刷 fault 事件; resume 清计数后
            # 线程仍死 -> 再 fail 到 HOLD, 不会偷偷恢复)。无 count/hold_after 的 FaultSink -> 每拍 fail。
            if not self._dead_reported:
                self._dead_reported = True
                print(f"[realstack] !!! {self.NAME}: 发送线程已退出, 目标不再下发 (last_error={self.last_error}); "
                      "将转 HOLD —— 停下排查后重启", flush=True)
                self._emit("motion_thread_dead", {"last_error": self.last_error})
            cnt, lim = getattr(self.faults, "count", None), getattr(self.faults, "hold_after", None)
            if cnt is None or lim is None or cnt < lim:
                self._fail(f"{self.NAME}: 发送线程已退出, 目标未下发")
            return False
        return True

    def status(self) -> dict:
        with self._lock:
            iv = np.asarray(self._intervals, dtype=np.float64) * 1000.0
            return {"backend": self.NAME, "running": self._thread is not None and self._thread.is_alive(),
                    "rate_hz": self.rate_hz, "stale_s": self.stale_s, "n_targets": self.n_targets,
                    "sent": self.sent, "stale_count": self.stale_count, "stale": self._stale,
                    "clamped": self.clamped, "max_step_rad": self.max_step,
                    "errors": self.errors, "last_error": self.last_error,
                    "jitter_ms_p50": float(np.percentile(iv, 50)) if iv.size else None,
                    "jitter_ms_p99": float(np.percentile(iv, 99)) if iv.size else None,
                    "smoothing": None if self._smooth_cfg is None else {
                        "active": self._smooth_active, "hold": self._hold,
                        "v": None if self._tracker is None else self._tracker.limits.v.tolist(),
                        "accel": self._smooth_cfg["accel"], "jerk": self._smooth_cfg["jerk"],
                        "limit_clamped": self.limit_clamped, "ruckig_errors": self.ruckig_errors,
                        "sync_fallbacks": None if self._tracker is None else self._tracker.sync_fallbacks}}

    def tick_extra(self) -> dict:
        """控制环每拍记进 TickRecord.extra (2026-11-16 平滑上机: 区分"命令超速"还是"臂超速")。
        cmd_q / cmd_v = 此刻最后一次成功发出的 q 和生成器速度 (没发过 / 没开平滑 -> NaN, 保证列逐拍对齐);
        其余为累计计数 (逐拍差分即可得每拍增量)。只读, 持锁取快照, 不碰硬件。"""
        with self._lock:
            nan7 = np.full(7, np.nan)
            q = nan7 if self._anchor is None else np.asarray(self._anchor, np.float64).copy()
            v = nan7 if self._sent_va is None or self._sent_va[0] is None else np.asarray(self._sent_va[0], np.float64).copy()
            return {"cmd_q": q, "cmd_v": v, "cmd_sent": int(self.sent), "cmd_stale_count": int(self.stale_count),
                    "cmd_clamped": int(self.clamped), "cmd_limit_clamped": int(self.limit_clamped),
                    "cmd_ruckig_errors": int(self.ruckig_errors),
                    "cmd_sync_fallbacks": 0 if self._tracker is None else int(self._tracker.sync_fallbacks),
                    "cmd_smooth_active": int(bool(self._smooth_active))}

    # ---- Ruckig 平滑 ----
    @property
    def limit_clamped(self) -> int:
        """生成器里有关节被关节限位钳住的发送拍数 (q_bounds; 没开平滑 = 0)。"""
        return 0 if self._tracker is None else self._tracker.limit_clamped

    def _start_smoothing(self) -> None:
        """start() 里: 读固件 max_spd (只读) -> 建生成器 (只建一次) -> 从刚读到的实测 q 静止起步。"""
        if self._tracker is None:
            cfg = self._smooth_cfg
            reader = getattr(self.arm, "joint_speed_limits", None)
            if reader is None:
                raise HardwareError(f"{self.NAME}: 平滑需要读固件 max_spd, 臂驱动没有 joint_speed_limits()")
            try:
                spd = np.asarray(reader(), dtype=np.float64).reshape(-1)
                lim = Limits.from_firmware(spd, cfg["speed_percent"], cfg["accel"], cfg["jerk"])
            except Exception as e:
                raise HardwareError(f"{self.NAME}: 读固件 max_spd 失败, 拒绝启动平滑 (VLA 不可用): {e!r}") from e
            if lim.dof != 7:
                raise HardwareError(f"{self.NAME}: 固件 max_spd 需要 7 个值, 得到 {lim.dof}")
            lim = lim.capped(self.max_speed)
            try:
                self._tracker = OnlineTracker(lim, 1.0 / self.rate_hz, q_bounds=self._jl)
            except ImportError as e:
                raise HardwareError(f"{self.NAME}: 平滑已开但没装 ruckig, 拒绝启动: {e}") from e
            print(f"[realstack] {self.NAME} Ruckig 平滑: v={np.round(lim.v, 3).tolist()} rad/s "
                  f"(固件 max_spd x {cfg['speed_percent']:g}%), a={cfg['accel']:g} rad/s^2, "
                  f"j={cfg['jerk']:g} rad/s^3", flush=True)
            self._emit("smoothing_limits", {"v": lim.v.tolist(), "accel": cfg["accel"], "jerk": cfg["jerk"],
                                            "max_spd": spd.tolist(), "speed_percent": cfg["speed_percent"]})
        with self._lock:
            self._tracker.reset(self._anchor)
            self._smooth_active = self._want_smooth
            self._hold = False

    def set_smoothing(self, policy: bool, hold: bool = False) -> None:
        """控制环每拍调 (在 set_target 之前): policy = 本拍由策略驱动; hold = 安全状态非 RUNNING。
        未配置平滑时无操作。开 / 关在下一次 set_target 时原子生效; hold 立即生效 (下一个发送拍开始刹)。"""
        if self._smooth_cfg is None:
            return
        with self._lock:
            self._want_smooth = bool(policy)
            if self._hold and not hold:
                self._resync = True  # 恢复: 新段从停住的 q 起步
            self._hold = bool(hold)

    def _commit_smoothing(self) -> bool:
        """持锁调用。按 _want_smooth 切换平滑开关; 返回是否刚切换 (刚切换 -> 本段从 _anchor 起步)。"""
        if self._tracker is None or self._want_smooth == self._smooth_active or self._anchor is None:
            return False
        if self._want_smooth:
            v0 = None
            if self._prev_anchor is not None:
                v0 = (self._anchor - self._prev_anchor) * self.rate_hz  # 最近两次实际发送的差分速度
            self._tracker.reset(self._anchor, v0)
        self._smooth_active = self._want_smooth
        self._emit("smoothing_switch", {"active": self._smooth_active})
        return True

    def _smooth_sample(self, now: float, brake: bool) -> tuple[np.ndarray, np.ndarray]:
        """持锁调用。生成器出本拍命令: 刹停 (陈旧 / HOLD / FAULT) 或跟踪参考在下一个发送时刻的状态。"""
        tr = self._tracker
        if brake:
            q, v, _, _ = tr.brake()
        else:
            rq, rv = self.interp.sample(now + 1.0 / self.rate_hz)
            q, v, _ = tr.step(rq, rv)
        return q, v

    # ---- 单步 (线程与测试共用) ----
    def _send(self, q: np.ndarray, dq: np.ndarray) -> None:
        raise NotImplementedError

    _send_name = "send"

    def step(self, now: float) -> np.ndarray | None:
        """一个发送周期: 取插值 (或陈旧保持) -> 限速钳位 -> 下发臂 (+ 待写夹爪) -> 记故障。

        返回本步下发的 q (无目标时 None)。
        """
        new_stale = False
        with self._lock:
            if self._last_step_t is not None:
                self._intervals.append(now - self._last_step_t)
            self._last_step_t = now
            if self.interp.empty:
                return None
            smooth = self._smooth_active and self._tracker is not None
            smooth_err = None
            stale_now = now - self.interp.latest_t > self.stale_s
            if stale_now:
                if not self._stale:
                    self._stale, new_stale = True, True
                    self.stale_count += 1
                self._resync = True  # 恢复段从最后实际发出的 q 起步
            else:
                self._stale = False
            if smooth:
                brake = stale_now or self._hold
                if brake:
                    self._resync = True
                try:
                    q, dq = self._smooth_sample(now, brake)
                except RuckigFailure as e:  # 显式失败: 保持在最后实际发出的 q, 生成器从那里静止重起
                    smooth_err = f"ruckig: {e}"
                    self.ruckig_errors += 1
                    q, dq = self._anchor.copy(), np.zeros(7)
                    self._tracker.reset(q)
                    self._resync = True
            elif stale_now:
                q = (self._anchor if self._anchor is not None else np.asarray(self.interp.latest.q)).copy()
                dq = np.zeros(7)
            else:
                q, dq = self.interp.sample(now)
            if self._anchor is not None:  # 限速: 每关节离上一次实际发出的 q 不超过 max_step
                lo, hi = self._anchor - self.max_step, self._anchor + self.max_step
                qc = np.clip(q, lo, hi)
                if smooth and np.max(np.abs(qc - q)) <= 1e-9:
                    qc = q  # 生成器 v <= max_speed: 只剩浮点误差, 不算钳位
                if not np.array_equal(qc, q):
                    self.clamped += 1
                    if smooth:  # 不应发生; 发生了就让生成器从实际发出的点接着走
                        self._tracker.reset(qc, (qc - self._anchor) * self.rate_hz)
                    self._seg_clamped = True
                    q = qc
            if smooth and self._tracker.limit_clamped and not self._clamp_reported:  # 钳位在生成器里 (q_bounds)
                self._clamp_reported = True
                self._emit("smoothing_limit_clamp", {"q": q.tolist()})
            dq = np.clip(dq, -self.max_speed, self.max_speed)
            sent_va = self._tracker.state[1:] if smooth else None
            grip, self._pending_grip = self._pending_grip, None
            stale = self._stale
            # 回执: 本次发出的就是段终点 (插值走完且没被限速截断) -> 发成功后记 written(arm)
            at_end = (not stale) and np.array_equal(q, np.asarray(self.interp.latest.q, dtype=np.float64))
            ref_arm = self._ref_arm if at_end else None
            ref_grip = self._ref_grip if grip is not None else None  # 写成功后才在第二段锁里清 (8f r2 复核)
        errs: list[str] = []
        arm_ok = True
        grip_ok = False
        t_arm = t_grip = now  # r5 (Codex 11-13 ②): written 取各部件 SDK 调用成功返回之后的 clock.now(), 不用本步入口 now
        try:
            self._send(q, dq)
            t_arm = self.clock.now()
        except Exception as e:
            arm_ok = False
            errs.append(f"{self._send_name}: {e!r}")
        if grip is not None and self.gripper is not None:
            try:
                self.gripper.write(grip, self.force)
                grip_ok = True
                t_grip = self.clock.now()
            except Exception as e:
                errs.append(f"gripper.write: {e!r}")
        with self._lock:
            if arm_ok:
                self._prev_anchor = None if self._anchor is None else self._anchor.copy()
                self._anchor = q.copy()
                self._sent_va = sent_va
                self.sent += 1
                # 发之前到发之后之间若被新目标顶掉 (已记 superseded), 这里不再记 written (保守: 宁可少记)
                if ref_arm is not None and self._ref_arm == ref_arm:
                    self._ref_arm = None
                else:
                    ref_arm = None
            else:
                self._resync = True  # 臂没收到这一拍: 下一段从最后成功发出的 q 起步
                if smooth and self._anchor is not None:  # 生成器退回到最后成功发出的那一拍
                    v, a = self._sent_va if self._sent_va is not None else (None, None)
                    self._tracker.reset(self._anchor, v, a)
                ref_arm = None
            if grip_ok and ref_grip is not None and self._ref_grip == ref_grip:
                self._ref_grip = None
            else:  # 写失败: ref 留着, 下一个带夹爪的目标会把它记成 superseded; 被顶掉: 已记 superseded
                ref_grip = None
            # 清 ref 和追加 written 必须在同一把锁里 (8f r2 复核: 原先锁外追加, 控制线程插在缺口里 set_target(next)
            # 会看到 ref 已空 -> 不记 superseded(prev), 于是 ack(next) 先于 written(prev), 消费者误判中间未结案)。
            # 现在 set_target 要么在清之前拿到锁 (记 superseded), 要么在之后 (written 已在日志里)。
            log = self._receipts
            if log is not None:
                if ref_arm is not None:
                    log.written(ref_arm, "arm", t=t_arm)
                if ref_grip is not None:
                    log.written(ref_grip, "gripper", t=t_grip)
            if errs:
                self.errors += 1
                self.last_error = "; ".join(errs)
        if new_stale:
            self.faults.fail("stale_target")
        if smooth_err is not None:
            errs.insert(0, smooth_err)
            with self._lock:
                self.errors += 1
                self.last_error = "; ".join(errs)
        if errs:
            self.faults.fail("; ".join(errs))
        elif not stale:
            self.faults.ok()
        return q

    # ---- 线程 ----
    def _run(self) -> None:
        win_timer = _win_timer_begin()
        try:
            period = 1.0 / self.rate_hz
            nxt = time.perf_counter()
            while not self._stop.is_set():
                self._step_since = self.clock.now()  # 卡死检测: set_target 看这一拍 step 进去多久没回来
                try:
                    self.step(self._step_since)
                except Exception as e:  # step 自己吞硬件异常; 这里兜底: 线程不死, 但必须报出来
                    with self._lock:
                        self.errors += 1
                        self.last_error = f"step: {e!r}"
                    self._emit("motion_step_error", {"error": repr(e)})
                    self._fail(f"step: {e!r}")
                self._step_since = None
                nxt += period
                rem = nxt - time.perf_counter()
                if rem <= 0:
                    nxt = time.perf_counter()  # 超时: 不追拍
                    continue
                if rem > _SPIN_S:
                    self._stop.wait(rem - _SPIN_S)
                while time.perf_counter() < nxt and not self._stop.is_set():
                    time.sleep(0)
        finally:
            _win_timer_end(win_timer)


def _check_smoothing(cfg, name: str) -> dict | None:
    if cfg is None:
        return None
    try:
        out = {"speed_percent": float(cfg["speed_percent"]), "accel": float(cfg["accel"]),
               "jerk": float(cfg["jerk"])}
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"{name}: smoothing 需要 speed_percent / accel / jerk, 得到 {cfg!r}") from e
    if not 0 < out["speed_percent"] <= 100:
        raise ConfigError(f"{name}: smoothing.speed_percent 必须在 (0, 100], 得到 {out['speed_percent']}")
    for k in ("accel", "jerk"):
        if not (np.isfinite(out[k]) and out[k] > 0):
            raise ConfigError(f"{name}: smoothing.{k} 必须为有限正数, 得到 {out[k]}")
    return out


def _check_joint_limits(jl, name: str) -> np.ndarray:
    a = np.asarray(jl, dtype=np.float64)
    if a.shape != (7, 2) or not np.all(np.isfinite(a)) or not np.all(a[:, 0] < a[:, 1]):
        raise ConfigError(f"{name}: joint_limits 需要 (7,2) 有限且 lo < hi, 得到 {jl!r}")
    return a.copy()


def _win_timer_begin() -> bool:
    """Windows 默认 sleep 粒度 ~15.6 ms, 100 Hz 发送需要 1 ms 定时器分辨率。"""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return ctypes.windll.winmm.timeBeginPeriod(1) == 0
    except Exception:
        return False


def _win_timer_end(on: bool) -> None:
    if on:
        try:
            import ctypes
            ctypes.windll.winmm.timeEndPeriod(1)
        except Exception:
            pass


@motion_registry.register("streaming_js")
class StreamingJSBackend(_StreamingBase):
    """send_transform (可选, 如 control/sag.SagCompensator): 只作用在最终下发的那一刻 —— 插值 / 限速 / 陈旧保持 /
    _anchor 全在"目标空间"里算, 补偿量随 q 缓变, 不进限速链。None = 旧行为。"""
    NAME = "streaming_js"
    _send_name = "move_js"

    def start(self, *args, **kw):
        if self.send_transform is not None and hasattr(self.send_transform, "reset"):
            self.send_transform.reset()
        return super().start(*args, **kw)

    def _send(self, q: np.ndarray, dq: np.ndarray) -> None:
        self.arm.move_js(q if self.send_transform is None else self.send_transform(q))

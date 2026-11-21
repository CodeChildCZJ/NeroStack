"""realstack zero-g: MIT 模式 + URDF 重力前馈, 刚度分档降到 0 (零重力手拖) 的上机测试。

流程 (每一步出问题都 -> 锁住: 逐关节 move_cpv 到当前读数 = 固件位置保持, 不 disconnect):
  0. (可选) 慢速移到测试姿态 (默认 gravity_check_poses.yaml 的 p03: 前伸, j2 重力大, 法兰 z 0.30 m), 位置保持下
     采 1 s 力矩做基线 (与模型对照)。
  1. 进入 MIT: 高刚度 kp0 + 低阻尼 kd_lo + 无前馈 -> 应出现 "下垂" e0 ≈ -g/kp (同时验证 p_des 与读数同坐标)。
  2. 前馈方向自检: 前馈 0.5g -> 下垂应减半; 若反而变大 = 固件前馈方向与模型相反 -> 中止。再上全前馈 -> 下垂 ≈ 0。
  3. 阻尼方向自检: p_des 阶跃 +step 再回, kd_lo 与 kd 各一次, 比较 "走过的路程 / 阶跃" (振荡越多越大);
     高阻尼明显更晃 = 阻尼方向反 (SDK 注释: 固件速度方向有 bug) -> 中止。
  4. 刚度分档往下降 (默认 100% / 50% / 25% / 10% / 5% / 0%), 每档 ramp_s 秒线性过渡, 操作员推一推感受,
     Enter=下一档 / b=回上一档 / q 或 空格=锁住结束。换档时 p_des 重设为当前读数 (不会弹回旧位置)。
     最后一档 kp=0 = 零重力: 只剩重力前馈 + 阻尼。
守护 (任何阶段): 连续读失败 / 关节速度超限 / 进安全限位余量 / 法兰或腕心低于 floor_m / Ctrl+C -> 锁住;
  自动检查阶段另加 "偏离 p_des 超过 drift_deg" (人推的分档阶段不查, 故意让人推)。
前馈: 每拍用实测 q 算 g(q), 逐关节截到 ±tff_cap (远小于 SDK ±16 N·m), 截了会计数报告。

对标: franka / Kinova "gravity compensation mode" 手拖示教 (kp=0 + 重力前馈 + 关节阻尼);
      上机流程对标 ros2_control 新控制器 "先高增益验证方向, 再降增益" 的 bring-up 习惯。
差异: 不走 ControlLoop / MitImpedanceBackend (那俩要求 kp>0 且插值目标, 这里是增益在线变化的测试工具);
      键盘非阻塞 (msvcrt) 以便等待按键时控制环照常 100 Hz; 夹爪不发指令。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from realstack.apps import gravity_check as gc
from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import HardwareError

DEFAULT_POSE = "p03"
# 2026-11-19: 速度守护改用 >= 50 ms 窗口差分。11-11 的 5 次中止 (j3/j4 "120-222 deg/s") 全是逐拍差分的假尖峰:
# 读数是 "几拍不变 + 一拍跳一截" 的台阶, 除以 3-10 ms 的拍间隔放大成 100+ deg/s; 同一段按 90 ms 算只有 ~44 deg/s (人手推)。
VEL_WINDOW_S = 0.05


class WindowedVelocity:
    """v = (q_now - q_old) / (t_now - t_old), q_old = 窗口内最早且距今 >= window 的样本 (不足窗口时用最早样本)。
    抗读数台阶; 真实持续超速仍在 ~window 内报出 (延迟 <= window)。"""

    def __init__(self, window_s: float):
        from collections import deque
        self.window = float(window_s)
        self._buf = deque()

    def push(self, t: float, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        self._buf.append((t, q))
        while len(self._buf) > 2 and t - self._buf[1][0] >= self.window:
            self._buf.popleft()
        t0, q0 = self._buf[0]
        return np.zeros_like(q) if t <= t0 else (q - q0) / (t - t0)
ENTER = ("\r", "\n", "")


@dataclass
class ZeroGCfg:
    rate_hz: float = 100.0
    kp: tuple = (150.0, 150.0, 150.0, 150.0, 40.0, 40.0, 40.0)        # N m/rad, 100% 档
    kd: tuple = (1.5, 1.5, 1.0, 1.0, 0.2, 0.2, 0.2)                   # N m s/rad, 分档阶段用
    kd_lo: tuple = (0.3, 0.3, 0.2, 0.2, 0.05, 0.05, 0.05)             # 进入 / 自检阶段的保守阻尼
    # kp 比例。11-11 上机: 固件实际刚度 = 名义 kp 的 ~20-30 倍 (j2 150 -> ~4600 N m/rad), 所以对数往下排得很低
    # 分档 = 相对 "基准档" 的比例; 基准档 = 自检测出的 1/kp_eff_ratio (实际刚度 ≈ 名义 kp, 约 4%)。
    # 11-11 上机: 名义 100% 档实际 ~3900 N m/rad, 比位置模式还硬, 且配 kd>=1.5 时 j1 振荡 -> 用户分档不再出现它。
    # 11-11 czj 手感: 基准 x1 "很硬没回弹" / x0.3 不错偏硬 / x0.1 还行偏软 / 0 真零重力 -> 去掉 x1, 中间补 x0.2
    stages: tuple = (0.4, 0.3, 0.2, 0.1, 0.0)   # czj 要 0.4~0.1 都试
    chatter_window: int = 20
    chatter_nm: float = 1.2       # 上机记录: 正常 <= 0.81, kd1.0@100% 1.74, kd1.5 3.6, kd2.25 61
    kd_floor: float = 0.1           # 分档阻尼 = kd * max(sqrt(kp 比例), kd_floor) (近似保持阻尼比); +/- 键再乘系数
    ramp_s: float = 1.5
    tff_cap: tuple = (3.0, 14.0, 5.0, 7.0, 2.0, 2.0, 2.0)             # 前馈截幅 N m
    check_hold_s: float = 1.5
    step_deg: float = 1.5
    step_s: float = 1.0
    step_ramp_s: float = 0.3        # 阻尼自检的目标移动用斜坡, 不用瞬时阶跃
    drift_deg: float = 8.0
    vmax_deg_s: float = 180.0       # 11-11: 120 时手拖稍快就被锁 (j3/j4 128-135); 180 = NERO j1-3 硬件最高速
    floor_m: float = 0.18
    limit_margin_deg: float = 2.0
    read_fail_max: int = 5
    min_check_tau: float = 1.0      # |g| 低于此的关节不判前馈方向
    min_sag_deg: float = 0.03       # 下垂小于此不判前馈方向 (11-11 上机实测 j2 下垂只有 0.10 deg: 固件刚度远大于名义)
    auto: bool = False              # 不等按键 (演练 / 测试)
    auto_stage_s: float = 2.0


class _Abort(Exception):
    pass


class _UserQuit(Exception):
    pass


@dataclass
class ZeroGResult:
    status: str                      # ok / quit / abort / interrupted / error / refused
    msg: str
    checks: dict = field(default_factory=dict)
    stage_reached: float | None = None


def windows_keys() -> Callable[[], str | None]:
    try:
        import msvcrt
    except ImportError:  # 非 Windows: 退化为无按键 (只能 Ctrl+C)
        return lambda: None

    def poll():
        if msvcrt.kbhit():
            return msvcrt.getwch()
        return None
    return poll


class ZeroG:
    def __init__(self, arm, model, cfg: ZeroGCfg, clock: Clock, limits_rad, keys: Callable[[], str | None],
                 say: Callable[[str], None] = print):
        self.arm, self.model, self.cfg, self.clock = arm, model, cfg, clock
        self.keys, self.say = keys, say
        self.kp0 = np.asarray(cfg.kp, dtype=np.float64)
        self.kd_hi = np.asarray(cfg.kd, dtype=np.float64)
        self.kd_lo = np.asarray(cfg.kd_lo, dtype=np.float64)
        self.cap = np.asarray(cfg.tff_cap, dtype=np.float64)
        lim = np.asarray(limits_rad, dtype=np.float64)
        m = math.radians(cfg.limit_margin_deg)
        self.lo, self.hi = lim[:, 0] + m, lim[:, 1] - m
        self.dt = 1.0 / cfg.rate_hz
        self.vmax = math.radians(cfg.vmax_deg_s)
        self.drift = math.radians(cfg.drift_deg)
        # 在线状态
        self.anchor: np.ndarray | None = None
        self.kp_scale = 1.0
        self._ramp: tuple[float, float, float] | None = None   # (t0, from, to)
        self.ff_scale = 0.0
        self.kd = self.kd_lo.copy()
        self.kd_user = 1.0
        self.base_scale = 1.0     # 用户分档的基准 kp 比例 (自检后 = 1/kp_eff_ratio)
        self.kp_eff_ratio: np.ndarray | None = None
        self.check_drift = True
        self.in_mit = False
        self.q = None
        self._vel = WindowedVelocity(VEL_WINDOW_S)
        self.v = np.zeros(7)
        self._fails = 0
        self._next = None
        self.clipped = np.zeros(7, dtype=np.int64)
        self.log: dict[str, list] = {k: [] for k in ("t", "q", "v", "kp", "kd", "ff", "tau", "stage")}
        self.stage_label = "init"
        self._last_status = -1e9

    # ---------------------------------------------------------------- 底层
    def _read(self) -> np.ndarray:
        try:
            q = np.asarray(self.arm.read().q, dtype=np.float64)[:7]
            self._fails = 0
        except HardwareError as e:
            self._fails += 1
            if self._fails >= self.cfg.read_fail_max:
                raise _Abort(f"连续 {self._fails} 次读关节失败: {e}")
            return self.q
        now = self.clock.now()
        self.v = self._vel.push(now, q)
        self.q = q
        return q

    def _chatter_guard(self, tau):
        """电机高频振荡 (11-11 上机: kp150 x 固件~26 倍 + kd>=1.5 时 j1 力矩逐拍跳 2.4 / kd 2.25 跳 ±55 N m, 大声响)。
        判据 = 最近 N 拍逐拍力矩差绝对值的中位数 (持续抖才高; 换档 / 进 MIT 的单次跳变不影响中位数;
        人手推是平滑的)。"""
        n = self.cfg.chatter_window
        T = self.log["tau"]
        if len(T) <= n:
            return
        d = np.diff(np.asarray(T[-n - 1:]), axis=0)
        rms = np.nanmedian(np.abs(d), axis=0)
        j = int(np.nanargmax(rms))
        if rms[j] > self.cfg.chatter_nm:
            raise _Abort(f"j{j + 1} 电机振荡 (逐拍力矩跳变中位数 {rms[j]:.1f} N m > {self.cfg.chatter_nm}) -> 阻尼/刚度过大")

    def _guards(self, q):
        bad = np.flatnonzero(np.abs(self.v) > self.vmax)
        if bad.size:
            j = int(bad[0])
            raise _Abort(f"j{j + 1} 速度 {math.degrees(self.v[j]):.0f} deg/s 超过 {self.cfg.vmax_deg_s:.0f}")
        out = np.flatnonzero((q < self.lo) | (q > self.hi))
        if out.size:
            j = int(out[0])
            raise _Abort(f"j{j + 1} = {math.degrees(q[j]):.1f} deg 进入限位余量 {self.cfg.limit_margin_deg} deg")
        hp = gc.height_problems(q, self.cfg.floor_m)
        if hp:
            raise _Abort("高度过低: " + "; ".join(hp))
        if self.check_drift and self.anchor is not None:
            e = np.abs(q - self.anchor)
            j = int(np.argmax(e))
            if e[j] > self.drift:
                raise _Abort(f"自检阶段 j{j + 1} 偏离目标 {math.degrees(e[j]):.1f} deg > {self.cfg.drift_deg}")

    def _kp_now(self) -> float:
        if self._ramp is None:
            return self.kp_scale
        t0, a, b = self._ramp
        s = (self.clock.now() - t0) / max(self.cfg.ramp_s, 1e-9)
        if s >= 1.0:
            self._ramp = None
            self.kp_scale = b
            return b
        return a + (b - a) * s

    def tick(self):
        if self._next is None:
            self._next = self.clock.now()
        q = self._read()
        if q is None:
            raise _Abort("还没有任何关节读数")
        self._guards(q)
        kps = self._kp_now()
        kp = kps * self.kp0
        g = np.asarray(self.model.torque(q), dtype=np.float64)
        ff_raw = self.ff_scale * g
        ff = np.clip(ff_raw, -self.cap, self.cap)
        self.clipped += (ff != ff_raw)
        p_des = q if kps == 0.0 else self.anchor
        errs = []
        for j in range(7):
            try:
                self.arm.move_mit(j + 1, float(p_des[j]), 0.0, float(kp[j]), float(self.kd[j]), float(ff[j]))
            except Exception as e:  # noqa: BLE001 — 单关节写失败: 其余关节照发, 本拍记错
                errs.append(f"j{j + 1}: {e!r}")
        self.in_mit = True
        if errs:
            self._fails += 1
            if self._fails >= self.cfg.read_fail_max:
                raise _Abort("连续写 MIT 失败: " + "; ".join(errs))
        try:
            tau = np.asarray(self.arm.read_motor_torques(), dtype=np.float64)[:7]
        except HardwareError:
            tau = np.full(7, np.nan)
        L = self.log
        L["t"].append(self.clock.now())
        L["q"].append(q)
        L["v"].append(self.v.copy())
        L["kp"].append(kp)
        L["kd"].append(self.kd.copy())
        L["ff"].append(ff)
        L["tau"].append(tau)
        L["stage"].append(kps)
        self._chatter_guard(tau)
        self._status(q, kps, ff, tau)
        self._next += self.dt
        now = self.clock.now()
        if self._next < now - self.dt:   # 落后不追 (同 ControlLoop)
            self._next = now
        self.clock.sleep_until(self._next)

    def _status(self, q, kps, ff, tau):
        now = self.clock.now()
        if now - self._last_status < 1.0:
            return
        self._last_status = now
        e = np.degrees(q - self.anchor) if self.anchor is not None else np.zeros(7)
        self.say(f"  [{self.stage_label}] 刚度 {kps * 100:5.1f}% 阻尼 x{self.kd_user:.2f}  偏离 max {np.max(np.abs(e)):5.2f} deg  "
                 f"速度 max {np.max(np.abs(np.degrees(self.v))):5.1f} deg/s  "
                 f"j2 前馈/实测 {ff[1]:+5.2f}/{tau[1]:+5.2f}  j4 {ff[3]:+5.2f}/{tau[3]:+5.2f} Nm")

    def run_for(self, seconds: float) -> np.ndarray:
        t_end = self.clock.now() + seconds
        qs = []
        while self.clock.now() < t_end:
            self.tick()
            qs.append(self.q.copy())
        return np.asarray(qs)

    def wait_key(self) -> str:
        if self.cfg.auto:
            self.run_for(self.cfg.ramp_s + self.cfg.auto_stage_s)   # 过渡走完再停 auto_stage_s
            return "\r"
        while True:
            k = self.keys()
            if k is not None:
                return k
            self.tick()

    def _apply_kd(self, scale: float):
        f = max(math.sqrt(max(scale, 0.0)), self.cfg.kd_floor) * self.kd_user
        self.kd = np.clip(self.kd_hi * f, 0.0, 5.0)

    def set_kp(self, scale: float):
        """换档: p_des 先重设为当前读数 (被人推开的位置不会弹回), 再线性过渡到新刚度。"""
        self.anchor = self.q.copy()
        self._ramp = (self.clock.now(), self._kp_now(), float(scale))
        self.kp_scale = float(scale)
        self._apply_kd(scale)

    # ---------------------------------------------------------------- 锁住
    def lock(self) -> None:
        """切回位置模式: 逐关节 move_cpv 到当前读数, 连发 3 轮 (单帧丢失自愈), 不 disconnect。"""
        try:
            q = np.asarray(self.arm.read().q, dtype=np.float64)
        except Exception:  # noqa: BLE001
            q = self.q
        if q is None:
            self.say("[zero-g] 锁住失败: 没有关节读数, 交给急停")
            return
        for _ in range(3):
            for j in range(1, 8):
                try:
                    self.arm.move_cpv(j, float(q[j - 1]))
                except Exception as e:  # noqa: BLE001
                    self.say(f"[zero-g] 锁住 j{j} 发送失败: {e!r}")
            self.clock.sleep_until(self.clock.now() + 0.1)
        self.in_mit = False
        try:
            q2 = np.asarray(self.arm.read().q, dtype=np.float64)
            d = float(np.max(np.abs(np.degrees(q2 - q))))
            self.say(f"[zero-g] 已锁住 (位置模式) @ {gc._deg(q)} deg; 锁住后 0.3 s 内移动 {d:.2f} deg")
        except Exception:  # noqa: BLE001
            self.say(f"[zero-g] 已发锁住指令 @ {gc._deg(q)} deg (回读失败)")

    # ---------------------------------------------------------------- 自检
    def _settle_err(self, seconds: float) -> np.ndarray:
        qs = self.run_for(seconds)
        tail = qs[len(qs) // 2:]
        return np.median(tail, axis=0) - self.anchor

    def check_ff_sign(self, g0: np.ndarray) -> dict:
        say = self.say
        say("[zero-g] 自检 1/2 前馈方向: 无前馈 -> 半前馈 -> 全前馈, 看下垂是否依次减小")
        self.ff_scale = 0.0
        e0 = self._settle_err(self.cfg.check_hold_s)
        self.ff_scale = 0.5
        e05 = self._settle_err(self.cfg.check_hold_s)
        pred = -g0 / self.kp0
        out = {"e0_deg": np.degrees(e0).round(3).tolist(), "e05_deg": np.degrees(e05).round(3).tolist(),
               "pred_e0_deg": np.degrees(pred).round(3).tolist(), "judged": [], "verdict": "ok", "kp_eff": {}}
        ratios = []
        for j in range(7):
            if abs(g0[j]) < self.cfg.min_check_tau:
                continue
            a, b = math.degrees(e0[j]), math.degrees(e05[j])
            if abs(a) < self.cfg.min_sag_deg:
                say(f"    j{j + 1}: 无前馈下垂只有 {a:+.2f} deg (静摩擦扛住), 不判")
                continue
            ratio = b / a
            ok = ratio < 0.85
            # 平衡: e = (ff - g) / kp_eff -> kp_eff = d(ff) / d(e)
            de = e05[j] - e0[j]
            kp_eff = (0.5 * g0[j]) / de if de != 0 else float("inf")
            out["judged"].append({"joint": j + 1, "e0": a, "e05": b, "ratio": ratio, "ok": ok, "kp_eff": kp_eff})
            out["kp_eff"][j + 1] = kp_eff
            if ok and np.isfinite(kp_eff) and kp_eff > 0:
                ratios.append(kp_eff / self.kp0[j])
            say(f"    j{j + 1}: 重力 {g0[j]:+.2f} Nm, 无前馈下垂 {a:+.3f} deg (按名义 kp 预测 {math.degrees(pred[j]):+.2f}), "
                f"半前馈 {b:+.3f} deg, 比值 {ratio:.2f} {'OK' if ok else '<- 反了!'}; "
                f"实际刚度约 {kp_eff:.0f} Nm/rad (= 名义 x{kp_eff / self.kp0[j]:.1f})")
            if not ok:
                out["verdict"] = "flipped"
        if ratios:
            self.kp_eff_ratio = float(np.median(ratios))
            out["kp_eff_ratio"] = self.kp_eff_ratio
        if out["verdict"] != "ok":
            return out
        if not out["judged"]:
            out["verdict"] = "inconclusive"
            return out
        self.ff_scale = 1.0
        e1 = self._settle_err(self.cfg.check_hold_s)
        out["e1_deg"] = np.degrees(e1).round(3).tolist()
        say("    全前馈后残余偏差 (deg): " + " ".join(f"{x:+.2f}" for x in np.degrees(e1)))
        return out

    def _step_path(self, delta: np.ndarray) -> np.ndarray:
        """p_des 在 step_ramp_s 内线性移 delta, 共观察 step_s 秒, 回 (各关节走过的路程 / |阶跃|, 净位移 / 阶跃)。
        11-11 上机: 瞬时阶跃在实际刚度 ~4800 N m/rad 下 = 1.5 deg 产生 ~125 N m, j2 一拍冲到 132 deg/s 被速度守护锁住。"""
        start = self.q.copy()
        a0 = self.anchor.copy()
        t0 = self.clock.now()
        qs = []
        while self.clock.now() - t0 < self.cfg.step_s:
            f = min(1.0, (self.clock.now() - t0) / max(self.cfg.step_ramp_s, 1e-9))
            self.anchor = a0 + f * delta
            self.tick()
            qs.append(self.q.copy())
        self.anchor = a0 + delta
        qs = np.asarray(qs)
        path = np.sum(np.abs(np.diff(np.vstack([start, qs]), axis=0)), axis=0)
        net = qs[-1] - start
        return path / np.abs(delta), net / delta

    def check_damping(self) -> dict:
        say = self.say
        say(f"[zero-g] 自检 2/2 阻尼方向: 目标阶跃 {self.cfg.step_deg} deg 再回, 低阻尼 / 正常阻尼各一次, 比振荡")
        step = np.full(7, math.radians(self.cfg.step_deg))
        # 先把刚度降到 "实际 ≈ 名义 kp" 的档 (固件放大 ~25x 时 = 4%), 否则 1.5 deg 阶跃力矩太大
        s_chk = float(np.clip(1.0 / self.kp_eff_ratio, 0.01, 1.0)) if self.kp_eff_ratio else 1.0
        self.base_scale = s_chk
        if s_chk < 1.0:
            say(f"    先把刚度过渡到 {s_chk * 100:.1f}% (实际刚度约 = 名义 kp) 再测")
            self.set_kp(s_chk)
            self.kd = self.kd_lo.copy()
            self.run_for(self.cfg.ramp_s + 0.5)
        res = {}
        for name, kd in (("lo", self.kd_lo), ("hi", self.kd_hi)):
            self.kd = kd.copy()
            self.run_for(0.3)
            r1, n1 = self._step_path(step)
            r2, n2 = self._step_path(-step)
            res[name] = ((r1 + r2) / 2.0, (n1 + n2) / 2.0)
        out = {"path_lo": res["lo"][0].round(3).tolist(), "path_hi": res["hi"][0].round(3).tolist(),
               "net_hi": res["hi"][1].round(3).tolist(), "verdict": "ok", "bad": []}
        for j in range(7):
            lo, hi, net = res["lo"][0][j], res["hi"][0][j], res["hi"][1][j]
            moved = net > 0.5
            bad = moved and hi > max(1.3, lo + 0.3)
            say(f"    j{j + 1}: 路程/阶跃 低阻尼 {lo:.2f} 正常阻尼 {hi:.2f} (1.0 = 不晃) 到位比例 {net:.2f}"
                + ("  <- 阻尼越大越晃, 方向反了!" if bad else ("" if moved else "  (没走到位, 不判)")))
            if bad:
                out["bad"].append(j + 1)
        if out["bad"]:
            out["verdict"] = "flipped"
        return out

    # ---------------------------------------------------------------- 主流程
    def run(self, ask_enter: Callable[[str], bool]) -> ZeroGResult:
        say = self.say
        res = ZeroGResult("error", "未开始")
        q0 = self._read()
        if q0 is None:
            return ZeroGResult("refused", "读不到关节角")
        probs = []
        if np.any((q0 < self.lo) | (q0 > self.hi)):
            probs.append("当前姿态在限位余量内")
        probs += gc.height_problems(q0, self.cfg.floor_m + 0.05)
        if probs:
            return ZeroGResult("refused", "当前姿态不适合测试: " + "; ".join(probs))
        g0 = np.asarray(self.model.torque(q0), dtype=np.float64)
        say("[zero-g] 当前姿态 (deg): " + gc._deg(q0))
        say("[zero-g] 模型重力力矩 (Nm): " + " ".join(f"{x:+.2f}" for x in g0))
        try:
            tau = np.asarray(self.arm.read_motor_torques(), dtype=np.float64)[:7]
            say("[zero-g] 位置保持实测 (Nm): " + " ".join(f"{x:+.2f}" for x in tau))
        except HardwareError:
            pass
        if not ask_enter("[zero-g] 扶好手臂、手放急停旁。进入 MIT (高刚度, 先无前馈, 会下垂 1-3 度)?"):
            return ZeroGResult("quit", "操作员取消, 未进入 MIT")
        self.anchor = q0.copy()
        self.kp_scale, self.ff_scale, self.kd = 1.0, 0.0, self.kd_lo.copy()
        self.check_drift = True
        try:
            self.stage_label = "自检"
            ff = self.check_ff_sign(g0)
            res.checks["ff"] = ff
            if ff["verdict"] == "flipped":
                raise _Abort("前馈方向与模型相反 (半前馈下垂反而变大) -> 不能降刚度")
            if ff["verdict"] == "inconclusive":
                say("[zero-g] [警告] 没有关节能判前馈方向 (重力都太小或静摩擦扛住), 换个前伸姿态更可靠")
                say("[zero-g] 仍要继续请按 y; 其它任意键 = 锁住结束")
                if not self.cfg.auto and self.wait_key().lower() != "y":
                    raise _UserQuit()
            self.ff_scale = 1.0
            dmp = self.check_damping()
            res.checks["damping"] = dmp
            if dmp["verdict"] == "flipped":
                raise _Abort(f"阻尼方向疑似反了 (关节 {dmp['bad']}) -> 不能降刚度")
            self.kd = self.kd_hi.copy()
            self.check_drift = False
            say("[zero-g] 自检通过。下面逐档降刚度; Enter=下一档  b=回上一档  +/-=阻尼加/减  q/空格=锁住结束")
            i = 0
            while True:
                rel = self.cfg.stages[i]
                s = rel * self.base_scale
                self.stage_label = "零重力" if s == 0.0 else f"档{i + 1}"
                self.set_kp(s)
                res.stage_reached = s if res.stage_reached is None else min(res.stage_reached, s)
                tip = ("零重力: 只剩重力前馈 + 阻尼, 推到哪停到哪; 松手看会不会自己漂" if s == 0.0
                       else f"档{i + 1} (基准 x{rel:g}; 名义 j2 kp {s * self.kp0[1]:.2f}, 估计实际 j2 约 "
                            f"{s * self.kp0[1] * (self.kp_eff_ratio or 1.0) * math.pi / 180:.2f} Nm/deg): 推一推感受回弹")
                say(f"[zero-g] {tip}")
                while True:
                    k = self.wait_key().lower()
                    if k in ("+", "="):
                        self.kd_user = min(self.kd_user * 1.5, 1.0)   # 只能加回默认, 不能超 (上机 kd 2.25 -> j1 振荡)
                    elif k in ("-", "_"):
                        self.kd_user = max(self.kd_user / 1.5, 0.05)
                    else:
                        break
                    self._apply_kd(s)
                    say(f"[zero-g] 阻尼系数 x{self.kd_user:.2f}: kd = " + " ".join(f"{x:.3f}" for x in self.kd))
                if k in ("q", " ", "\x1b"):
                    raise _UserQuit()
                if k == "b":
                    i = max(0, i - 1)
                    continue
                if k in ENTER:
                    if i == len(self.cfg.stages) - 1:
                        res.status, res.msg = "ok", "全部档位走完"
                        break
                    i += 1
        except _UserQuit:
            res.status, res.msg = "quit", "操作员结束"
        except _Abort as e:
            res.status, res.msg = "abort", f"中止: {e}"
        except KeyboardInterrupt:
            res.status, res.msg = "interrupted", "Ctrl+C"
        except Exception as e:  # noqa: BLE001
            res.status, res.msg = "error", repr(e)
        finally:
            if self.in_mit:
                self.lock()
        if self.clipped.any():
            say(f"[zero-g] 前馈被截幅的拍数 (逐关节): {self.clipped.tolist()}")
        say(f"[zero-g] {res.status}: {res.msg}")
        return res

    def save(self, out_dir: Path, res: ZeroGResult, meta: dict) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        arrs = {k: np.asarray(v, dtype=np.float64) for k, v in self.log.items()}
        np.savez_compressed(out_dir / "log.npz", **arrs)
        import json
        doc = {"status": res.status, "msg": res.msg, "stage_reached": res.stage_reached, "checks": res.checks,
               "clipped": self.clipped.tolist(), **meta}
        (out_dir / "summary.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")


# -------------------------------------------------------------------- CLI

def _floats(s: str, n: int = 7) -> tuple:
    v = tuple(float(x) for x in s.split(","))
    if len(v) == 1:
        v = v * n
    if len(v) != n:
        raise argparse.ArgumentTypeError(f"需要 1 或 {n} 个逗号分隔的数")
    return v


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="realstack zero-g",
                                 description="MIT + 重力前馈: 先高刚度自检前馈/阻尼方向, 再逐档降刚度到零重力手拖")
    ap.add_argument("--profile", default=gc.DEFAULT_PROFILE)
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V")
    ap.add_argument("--pose", default=DEFAULT_POSE, help=f"先移到 gravity_check_poses.yaml 的这个姿态 (默认 {DEFAULT_POSE})")
    ap.add_argument("--here", action="store_true", help="不移动, 就在当前姿态测")
    ap.add_argument("--fake", action="store_true", help="假臂演练 (MIT 动力学仿真, 真重力 = 模型 x1.1)")
    ap.add_argument("--auto", action="store_true", help="不等按键, 每档停 2 s (演练用)")
    ap.add_argument("--kp", type=_floats, default=ZeroGCfg.kp, help="100%% 档 kp (1 个或 7 个, 逗号分隔)")
    ap.add_argument("--kd", type=_floats, default=ZeroGCfg.kd, help="分档阶段 kd")
    ap.add_argument("--stages", type=lambda s: tuple(float(x) for x in s.split(",")), default=ZeroGCfg.stages,
                    help="分档 (相对自检测出的基准档 ~4%%), 递减且在 [0,1] (默认 0.4,0.3,0.2,0.1,0)")
    ap.add_argument("--vmax", type=float, default=ZeroGCfg.vmax_deg_s, help="关节速度上限 deg/s (超了锁住)")
    ap.add_argument("--floor", type=float, default=ZeroGCfg.floor_m, help="法兰/腕心最低高度 m (低于锁住)")
    ap.add_argument("--speed", type=int, default=15, help="移到测试姿态的 speed_percent")
    ap.add_argument("--out", type=Path, default=None)
    return ap


def zero_g_main(argv: list[str], session_factory=None, ask: Callable[[str], str] = input,
                keys: Callable[[], str | None] | None = None, clock: Clock | None = None,
                say: Callable[[str], None] = print, model=None) -> int:
    from realstack.config.calib import load_joint_limits, load_safe_home
    from realstack.config.loader import load_profile
    a = _parser().parse_args(argv)
    if (not a.stages or any(s < 0 or s > 1 for s in a.stages)
            or any(x < y for x, y in zip(a.stages, a.stages[1:]))):
        say("[zero-g] --stages 必须递减且都在 [0,1]")
        return 2
    profile = load_profile(a.profile, [kv for grp in a.overrides for kv in grp])
    q_home, _ = load_safe_home(profile.safe_home_file)
    limits = load_joint_limits(profile.safety.joint_limits_file)
    if model is None:
        model, note = gc.load_model(None)
        if model is None:
            say(f"[zero-g] 重力模型不可用: {note}")
            return 2
    cfg = ZeroGCfg(kp=a.kp, kd=a.kd, stages=a.stages, vmax_deg_s=a.vmax, floor_m=a.floor, auto=a.auto)
    clock = clock or MonotonicClock()
    target = None
    if not a.here:
        poses = {p.name: p for p in gc.load_poses()}
        if a.pose not in poses:
            say(f"[zero-g] 姿态 {a.pose} 不在 {gc.POSES_FILE.name}: {list(poses)}")
            return 2
        target = poses[a.pose].q
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = a.out or (Path(profile.logging.root) / "zero_g" / (stamp + ("_fake" if a.fake else "")))

    if session_factory is not None:
        sess = session_factory(profile)
    elif a.fake:
        from realstack.hw.fake.arm import FakeGripper
        from realstack.hw.fake.mit_arm import FakeMitArm
        true_g = lambda q: 1.1 * np.asarray(model.torque(q), dtype=np.float64)  # noqa: E731
        start = q_home if target is not None else {p.name: p for p in gc.load_poses()}[DEFAULT_POSE].q
        sess = gc._DirectSession(FakeMitArm(q0=np.asarray(start), gravity_fn=true_g, clock=clock),
                                 FakeGripper(width0=0.05, clock=clock))
    else:
        sess = gc._real_session(profile, clock)

    def ask_enter(prompt: str) -> bool:
        if cfg.auto:
            return True
        return ask(prompt + " [Enter=是 / q=否] ").strip().lower() not in ("q", "n", "no")

    say(f"[zero-g] profile={profile.name} kp={list(cfg.kp)} kd={list(cfg.kd)} 档位={list(cfg.stages)} "
        f"{'假臂演练 ' if a.fake else ''}输出 {out_dir}")
    say("[zero-g] 运行中按键 (不用回车): Enter=下一档  b=回上一档  +/-=阻尼加/减  q/空格=锁住结束;  Ctrl+C 也会锁住")
    res = ZeroGResult("error", "未开始")
    zg = None
    try:
        with sess as s:
            arm = s.arm
            if target is not None:
                cur = np.asarray(arm.read().q, dtype=np.float64)
                legs = []
                if gc.max_joint_deg(cur, target) > 25.0 and gc.max_joint_deg(cur, q_home) > 1.5:
                    legs.append((q_home, "SAFE_HOME"))
                legs.append((target, a.pose))
                setp = getattr(arm, "set_speed_percent", None)
                if setp is not None:
                    setp(int(a.speed))
                try:
                    for q_t, label in legs:
                        if not ask_enter(f"[zero-g] 慢速 ({a.speed}%) 移到 {label}?"):
                            say("[zero-g] 取消")
                            return 1
                        hm = gc.HomeMover(arm, None, 0.0, clock, tol_rad=math.radians(1.5), timeout_s=60.0)
                        r = hm.go(q_t, None)
                        if not r.reached:
                            gc._freeze(arm, say)
                            say(f"[zero-g] 移到 {label} 超时 (最大误差 {math.degrees(r.max_err_rad):.2f} deg), 不进入 MIT")
                            return 1
                finally:
                    if setp is not None:
                        setp(int(profile.hardware.speed_percent))
                clock.sleep_until(clock.now() + 1.0)
            zg = ZeroG(arm, model, cfg, clock, limits, keys or windows_keys(), say)
            res = zg.run(ask_enter)
    except KeyboardInterrupt:
        if zg is not None and zg.in_mit:
            zg.lock()
        res = ZeroGResult("interrupted", "Ctrl+C (会话阶段)")
    except HardwareError as e:
        say(f"[zero-g] 硬件错误: {e}")
        res = ZeroGResult("error", str(e))
    if zg is not None and zg.log["t"]:
        zg.save(out_dir, res, {"profile": profile.name, "argv": list(argv), "fake": bool(a.fake), "stamp": stamp,
                               "cfg": cfg.__dict__})
        say(f"[zero-g] 落盘 {out_dir}")
    return 0 if res.status in ("ok", "quit") else 1


if __name__ == "__main__":
    sys.exit(zero_g_main(sys.argv[1:]))

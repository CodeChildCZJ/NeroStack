"""在线 Ruckig 跟踪核心 (D43 / D44 / D45): 关节命令流的 v / a / j 限幅平滑, realstack streaming 与 Loom ROS 适配共用。

对标: franky / MoveIt `ruckig_filter.cpp` 的在线跟踪 (每个控制周期 update + pass_to_input, 新目标只换参考不清状态);
      LeRobot async `latest_only` 的过期行丢弃; Diffusion Policy "截断参考 + 按限速排时刻 + 单调钟采样"。
差异 (用户决定, decisions.md D41-D45):
  - 速度上限 v = 固件 max_spd x speed_percent / 100 (启动时只读读入, 不叠额外上限); 加速度 / jerk 只是可配置初值
    (20 rad/s^2 / 800 rad/s^3), 上机再调。
  - 中间行跟踪经过 (不逐行精确到达), 最后一行精确到达 —— 逐行到达 + jerk 限制在折返处物理上就要停 / 回退。
  - 只用社区版 pip ruckig 的单目标 update; **绝不设置 intermediate_positions** (pip 版会把它转发到云端 API)。
  - Ruckig 返回错误码 / 抛异常 -> RuckigFailure, 调用方必须进停止 / 保持语义, 绝不把原始输入当成功放过去。
  - 夹爪不进 Ruckig (D44 / D45: 直接跟随模型, 只查 NaN / 量程)。
纯数值: 只依赖 numpy + ruckig, 无线程 / 无时钟 / 无硬件 / 无 ROS。时间一律由调用方给 (单调钟秒)。
ruckig (pip, 钉 0.19.4) 只在构造 OnlineTracker 时才 import: 没装 ruckig 的机器 (采集打包 exe / Linux) 照常 import
realstack (streaming 默认不开平滑); Limits / RetimedReference 不需要 ruckig。

ROS 适配的用法 (见 RetimedReference.splice / OnlineTracker.tick_knots): 生成器在 Agent 侧持续运行;
新 chunk 到达 -> splice 得到新参考 (起点 = 旧参考在 t_s 的值, 过期行按执行时钟丢弃) -> 生成器继续 step,
不 reset; 每个 tick 的相位断点 + 端点状态给 JTC (五次 Hermite 在常 jerk 段内精确复现生成的多项式)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

N_ARM = 7
ROW_DT = 1.0 / 30.0
TARGET_V_FRACTION = 0.999  # 目标速度夹到 0.999 v: 给生成器留一点追赶余量 (否则速度饱和时永远追不上参考)
_STOP_V_EPS = 1e-9
# 已收敛吸附阈值 (rad, rad/s, rad/s^2), 见 OnlineTracker.step。按 Ruckig 0.19.4 官方数值精度取
# (profile.hpp: p_precision 1e-8 严格小于 / v_precision 1e-8 / a_precision 1e-10; docs.ruckig.com/background.html):
# 轨迹走完时终点可差 < 1e-8, 而输入与 Ruckig 内存的上一拍输出一致时它不重算, 只沿旧轨迹外推 -> 残差卡在 1e-9 量级
# 永不收敛 (Codex 11-14 WSL 实测 j1 卡 -1.29e-9)。位置阈值 = 1e-8 再留 1e-6 相对余量给 at_time 的浮点舍入。
# 公开给适配层 (ROS 接缝判据 / 收敛判据) 直接引用, 不要各自抄数字。
SETTLE_Q, SETTLE_V, SETTLE_A = 1e-8 * (1 + 1e-6), 1e-7, 1e-5
_SETTLE_Q, _SETTLE_V, _SETTLE_A = SETTLE_Q, SETTLE_V, SETTLE_A


class RuckigFailure(RuntimeError):
    """Ruckig 没给出合法输出。调用方: 显式失败 -> 停止 / 保持 (不得退回原始输入)。"""


def _ruckig():
    try:
        import ruckig
    except ImportError as e:  # 只有开了平滑才会走到这里
        raise ImportError("Ruckig 平滑需要 pip 包 ruckig==0.19.4 "
                          "(conda new_machine: pip install ruckig==0.19.4)") from e
    return ruckig


def _vec(name: str, x, n: int = N_ARM) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} 需要 {n} 个有限值, 得到 {x!r}")
    return a.copy()


def _broadcast(name: str, x, n: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    a = np.full(n, float(a)) if a.ndim == 0 else a.reshape(-1)
    a = _vec(name, a, n)
    if not np.all(a > 0):
        raise ValueError(f"{name} 必须全为正, 得到 {a.tolist()}")
    return a


@dataclass(frozen=True)
class Limits:
    """逐关节 v / a / j 上限 (rad/s, rad/s^2, rad/s^3)。"""
    v: np.ndarray
    a: np.ndarray
    j: np.ndarray

    def __post_init__(self):
        n = len(np.asarray(self.v).reshape(-1))
        for name in ("v", "a", "j"):
            object.__setattr__(self, name, _broadcast(name, getattr(self, name), n))

    @property
    def dof(self) -> int:
        return len(self.v)

    @classmethod
    def from_firmware(cls, max_spd_rad_s, speed_percent: float, accel, jerk) -> "Limits":
        """v = 固件 max_spd x speed_percent / 100 (D41); accel / jerk 标量或逐关节。"""
        spd = _broadcast("max_spd_rad_s", max_spd_rad_s, len(np.asarray(max_spd_rad_s).reshape(-1)))
        p = float(speed_percent)
        if not (math.isfinite(p) and 0 < p <= 100):
            raise ValueError(f"speed_percent 必须在 (0, 100], 得到 {speed_percent!r}")
        n = len(spd)
        return cls(v=spd * p / 100.0, a=_broadcast("accel", accel, n), j=_broadcast("jerk", jerk, n))

    def capped(self, v_max) -> "Limits":
        """v 逐关节再取 min(v, v_max) (例: realstack 安全链限速); 只会更保守。"""
        return Limits(v=np.minimum(self.v, _broadcast("v_max", v_max, self.dof)), a=self.a, j=self.j)


@dataclass(frozen=True)
class TickKnots:
    """最近一个 tick 内的相位断点 + 两端点: offsets 在 [0, dt] 内升序 (含 0 与 dt), q / v / a 形状 (K, dof)。

    traj_time0 = 本 tick 起点在 Ruckig 当前轨迹上的时刻 (内部时间偏移, 只用于诊断 / 复现)。
    相邻两个 knot 之间每个自由度都是常 jerk (位置三次多项式), 五次 Hermite 用端点 (q, v, a) 可精确复现。
    """
    offsets: np.ndarray
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray
    traj_time0: float


class OnlineTracker:
    """持续存在的 Ruckig 在线生成器: 每个 dt 调一次 step(目标位置, 目标速度) 或 brake()。

    状态 (q, v, a) 只在成功的 step / brake / reset 后改变; 失败 (RuckigFailure) 时状态不动, 由调用方决定 reset。

    q_bounds=(dof, 2) 关节限位 (czj 11-14: ROS 与 streaming 统一用钳位, 不整块拒绝): 每个 tick 的输出只拦
    "继续往限位外走" —— 有效限位 = 限位 ∪ 上一 tick 的输出 (起点本在限位外时不硬拉回 = 不制造跳变)。
    越过的关节钳在有效限位上、该关节 v = a = 0 (只停这一个关节, 等同于没平滑时到限位的硬停), 其它关节不受影响;
    计数 limit_clamped, 本 tick 的 tick_knots 同样钳过。跟踪在折返处越过末行 ~1 deg 的情形靠它兜住。
    """

    def __init__(self, limits: Limits, dt: float, q_bounds=None):
        dt = float(dt)
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt 必须为有限正数, 得到 {dt!r}")
        self.limits, self.dt, self.dof = limits, dt, limits.dof
        rk = self._rk = _ruckig()
        self._ok = (rk.Result.Working, rk.Result.Finished)
        self._otg = rk.Ruckig(self.dof, dt)
        self._inp = rk.InputParameter(self.dof)
        self._out = rk.OutputParameter(self.dof)
        self._inp.max_velocity = limits.v.tolist()
        self._inp.max_acceleration = limits.a.tolist()
        self._inp.max_jerk = limits.j.tolist()
        self._vt = TARGET_V_FRACTION * limits.v
        self._q = self._v = self._a = None
        self._last_time: float | None = None  # 最近一次 update 后在当前轨迹上的时刻 (out.time)
        self._held = False                    # 最近一个 tick 是 brake() 的原地保持 (没调 update)
        self.sync_fallbacks = 0               # 同步失败后改用各关节独立重算的次数 (见 _update)
        self._qb = None
        if q_bounds is not None:
            qb = np.asarray(q_bounds, dtype=np.float64)
            if qb.shape != (self.dof, 2) or not np.all(np.isfinite(qb)) or not np.all(qb[:, 0] < qb[:, 1]):
                raise ValueError(f"q_bounds 需要 ({self.dof},2) 有限且 lo < hi, 得到 {q_bounds!r}")
            self._qb = qb.copy()
        self.limit_clamped = 0                # 有关节被钳的 tick 数
        self._clamp = None                    # 最近一个 tick 的钳位 (lo_eff, hi_eff, mask); 没钳 = None

    # ---- 状态 ----
    @property
    def ready(self) -> bool:
        return self._q is not None

    @property
    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._q is None:
            raise LookupError("OnlineTracker 还没 reset")
        return self._q.copy(), self._v.copy(), self._a.copy()

    def reset(self, q, v=None, a=None) -> None:
        """起点 = 自己发出去的命令 (接缝 C2 连续) 或静止实测 (v = a = 0)。v 可超 v 上限: Ruckig 先在 a / j 限内刹回。"""
        self._q = _vec("q", q, self.dof)
        self._v = np.zeros(self.dof) if v is None else _vec("v", v, self.dof)
        self._a = np.zeros(self.dof) if a is None else _vec("a", a, self.dof)
        self._otg.reset()
        self._last_time = None
        self._held = False
        self._clamp = None

    # ---- 单步 ----
    def step(self, target_q, target_v=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """往 (target_q, target_v) 走一个 dt; 返回新 (q, v, a)。

        目标速度逐关节先夹到 0.999 v, 再夹到 "剩余距离内从静止能加速到的速度" (方向与剩余位移相反则取 0):
        否则目标点很近而目标速度很高时 (起步 / 参考加速), 时间最优解要先往回退一段助跑。夹了以后跟踪滞后
        = 该速度的刹车距离, 参考急停时也基本不越过末行。
        """
        tq = _vec("target_q", target_q, self.dof)
        tv = np.zeros(self.dof) if target_v is None else _vec("target_v", target_v, self.dof)
        tv = np.clip(tv, -self._vt, self._vt)
        if self._q is None:
            raise LookupError("OnlineTracker 还没 reset")
        dp = tq - self._q
        reach = _reachable_speed(np.abs(dp), self.limits.a, self.limits.j)
        tv = np.where(np.sign(tv) * np.sign(dp) > 0, np.sign(tv) * np.minimum(np.abs(tv), reach), 0.0)
        # 已收敛的关节 (残差 <= SETTLE_Q ~1e-8 rad / SETTLE_V / SETTLE_A, 目标速度 0) 吸附到目标: ① Ruckig 0.19.4 在
        # 1e-10 量级残差上会报 step 2 同步失败 (6 月数据回放实测); ② 轨迹走完时终点只保证 < 1e-8, 输入不变它就不重算,
        # 不吸附会永远卡在那点残差上 (11-14 Linux wheel 实测)。吸附量远小于编码器分辨率。
        q, v, a = self._q.copy(), self._v.copy(), self._a.copy()
        near = (np.abs(dp) <= _SETTLE_Q) & (np.abs(v) <= _SETTLE_V) & (np.abs(a) <= _SETTLE_A) & (tv == 0)
        q[near], v[near], a[near] = tq[near], 0.0, 0.0
        inp = self._prepare(self._rk.ControlInterface.Position, q, v, a)
        inp.target_position = tq.tolist()
        inp.target_velocity = tv.tolist()
        return self._update()

    def brake(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Velocity 接口把速度减到 0 (a / j 限内最快, 不回退); 返回 (q, v, a, stopped)。已停下则原地保持。"""
        q, v, a = self.state
        if np.all(np.abs(v) <= _STOP_V_EPS) and np.all(np.abs(a) <= _STOP_V_EPS):
            self._v[:] = 0.0
            self._a[:] = 0.0
            self._held = True  # 原地保持: 本 tick 的 knots = 两端同一静止点
            return q, np.zeros(self.dof), np.zeros(self.dof), True
        inp = self._prepare(self._rk.ControlInterface.Velocity)
        inp.target_velocity = [0.0] * self.dof
        q, v, a = self._update()
        stopped = bool(np.all(np.abs(v) <= _STOP_V_EPS) and np.all(np.abs(a) <= _STOP_V_EPS))
        if stopped:
            self._v[:] = 0.0
            self._a[:] = 0.0
            v, a = np.zeros(self.dof), np.zeros(self.dof)
        return q, v, a, stopped

    def tick_knots(self) -> TickKnots:
        """最近一次 step / brake 这个 tick 的相位断点与端点状态 (给 ROS JTC 补点用)。"""
        if self._held:
            z = np.zeros((2, self.dof))
            return TickKnots(offsets=np.array([0.0, self.dt]), q=np.vstack([self._q, self._q]), v=z, a=z.copy(),
                             traj_time0=float("nan"))
        if self._last_time is None:
            raise LookupError("还没有成功的 step / brake")
        traj = self._out.trajectory
        t1 = self._last_time
        t0 = t1 - self.dt
        cuts = {0.0, self.dt}
        for per_dof in traj.profiles:      # 只有一个 section (从不用 intermediate_positions)
            for prof in per_dof:
                for off in _profile_breaks(prof):
                    if t0 < off < t1:
                        cuts.add(off - t0)
        offsets = np.array(sorted(cuts))
        qs, vs, as_ = [], [], []
        for off in offsets:
            q, v, a = traj.at_time(t0 + float(off))
            qs.append(q)
            vs.append(v)
            as_.append(a)
        qs, vs, as_ = np.asarray(qs), np.asarray(vs), np.asarray(as_)
        if self._clamp is not None:  # 本 tick 钳过: knots 同样钳, 被钳处该关节 v = a = 0, 末点 = 钳后状态
            lo, hi, _ = self._clamp
            qc = np.clip(qs, lo, hi)
            hit = qc != qs
            vs[hit], as_[hit] = 0.0, 0.0
            qs = qc
            qs[-1], vs[-1], as_[-1] = self._q, self._v, self._a
        return TickKnots(offsets=offsets, q=qs, v=vs, a=as_, traj_time0=t0)

    # ---- 内部 ----
    def _prepare(self, interface, q=None, v=None, a=None):
        if self._q is None:
            raise LookupError("OnlineTracker 还没 reset")
        q = self._q if q is None else q
        v = self._v if v is None else v
        a = self._a if a is None else a
        inp = self._inp
        inp.control_interface = interface
        inp.current_position = q.tolist()
        inp.current_velocity = _snap(v, self.limits.v).tolist()
        inp.current_acceleration = _snap(a, self.limits.a).tolist()
        inp.target_acceleration = [0.0] * self.dof
        if interface == self._rk.ControlInterface.Velocity:
            inp.target_position = q.tolist()  # Velocity 接口不看目标位置; 给有限值免校验报错
        return inp

    def _call(self):
        try:
            res = self._otg.update(self._inp, self._out)
        except Exception as e:  # pybind 抛的 RuckigError / 输入校验
            return None, f"异常 {e!r}"
        return (res, None) if res in self._ok else (None, f"返回 {res}")

    def _update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        res, err = self._call()
        if res is None:
            # 同步失败的兜底: 各关节独立时间最优重算一次 (仍在 v / a / j 限内, 只是本拍不强制各关节同时到达),
            # 不是把原始输入放过去; 计数 sync_fallbacks 供上报。再失败才 RuckigFailure。
            sync = self._rk.Synchronization
            self._inp.synchronization = sync.No
            try:
                res, err2 = self._call()
            finally:
                self._inp.synchronization = sync.Time
            if res is None:
                raise RuckigFailure(f"ruckig update {err}; 不同步重算也失败: {err2}")
            self.sync_fallbacks += 1
        q = np.asarray(self._out.new_position, dtype=np.float64)
        v = np.asarray(self._out.new_velocity, dtype=np.float64)
        a = np.asarray(self._out.new_acceleration, dtype=np.float64)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(v)) and np.all(np.isfinite(a))):
            raise RuckigFailure("ruckig 输出含非有限值")
        q, v, a = q.copy(), v.copy(), a.copy()
        self._clamp = None
        if self._qb is not None:  # 只拦继续往外: 有效限位 = 限位 ∪ 上一 tick 输出
            lo = np.minimum(self._qb[:, 0], self._q)
            hi = np.maximum(self._qb[:, 1], self._q)
            mask = (q < lo) | (q > hi)
            if mask.any():
                q = np.clip(q, lo, hi)
                v[mask], a[mask] = 0.0, 0.0
                self.limit_clamped += 1
                self._clamp = (lo, hi, mask)
        self._q, self._v, self._a = q.copy(), v.copy(), a.copy()
        self._last_time = float(self._out.time)
        self._held = False
        return q, v, a


def _snap(x: np.ndarray, lim: np.ndarray) -> np.ndarray:
    """只吸收浮点级超限 (|x| 比上限多 <= 1e-9 相对量 -> 正好等于上限): Ruckig 0.19.4 在 "当前速度 = 上限 + 1e-14"
    这类边界上会报 step 2 同步失败。真超限 (reset 带进来的大速度) 原样保留, 由 Ruckig 的前置刹车段处理。"""
    over = np.abs(x) - lim
    return np.where((over > 0) & (over <= 1e-9 * np.maximum(lim, 1.0)), np.sign(x) * lim, x)


def _reachable_speed(d: np.ndarray, a: np.ndarray, j: np.ndarray) -> np.ndarray:
    """从静止出发、距离 d 内 (加速度 a / jerk j 限) 能达到的最大速度, 逐关节 (= 从该速度刹停所需距离的反函数)。

    v <= a^2/j (不触及 a): d = v * sqrt(v / j)          -> v = (d^2 j)^(1/3)
    v >  a^2/j:            d = v^2 / (2a) + v a / (2j)  -> v = a (sqrt(a^2 / (4 j^2) + 2 d / a) - a / (2j))
    两段在 v = a^2/j (d = a^3/j^2) 处连续。
    """
    d = np.maximum(d, 0.0)
    v1 = np.cbrt(d * d * j)
    v2 = a * (np.sqrt(a * a / (4.0 * j * j) + 2.0 * d / a) - a / (2.0 * j))
    return np.where(v1 <= a * a / j, v1, v2)


def _profile_breaks(prof) -> list[float]:
    """一个自由度 profile 在轨迹时间轴上的全部相位切换时刻。
    顺序 = Ruckig at_time 的顺序: 前置刹车段 -> 7 相主段 -> 后置段。"""
    out, t = [], 0.0
    for d in prof.brake.t:
        if d > 0:
            t += d
            out.append(t)
    for d in prof.t:
        if d > 0:
            t += d
            out.append(t)
    for d in prof.accel.t:
        if d > 0:
            t += d
            out.append(t)
    return out


class RetimedReference:
    """按 v_cap 重定时的分段线性参考, 带执行时钟映射。

    knots: 起点 + 各行; 每行带名义执行时刻 row_e (执行时钟, 秒; 第 k 行 = e_obs + (k+1)/30)。
    第 k 段墙钟时长 = max(名义时长, max_j |dq_j| / v_cap_j) (D41: 保位置、只重定时)。
    执行时钟 e(t): 在段内按 名义/墙钟 比例随墙钟前进, 过了末行冻结 = "保持时 e 不走" (#71 第 2 条)。
    """

    def __init__(self, start_q, rows, row_e, v_cap, t0: float, e0: float):
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[0] < 1 or not np.all(np.isfinite(rows)):
            raise ValueError(f"rows 需要 (N>=1, dof) 有限值, 得到 shape {rows.shape}")
        dof = rows.shape[1]
        start = _vec("start_q", start_q, dof)
        vcap = _broadcast("v_cap", v_cap, dof)
        e = np.r_[float(e0), np.asarray(row_e, dtype=np.float64).reshape(-1)]
        if e.shape != (rows.shape[0] + 1,) or not np.all(np.isfinite(e)) or not np.all(np.diff(e) > 0):
            raise ValueError(f"row_e 需要 {rows.shape[0]} 个严格递增且 > e0 的有限值")
        if not (math.isfinite(t0) and math.isfinite(e0)):
            raise ValueError("t0 / e0 必须有限")
        self.q = np.vstack([start, rows])
        self.e = e
        dn = np.diff(e)
        dq = np.abs(np.diff(self.q, axis=0))
        self.seg_dt = np.maximum(dn, np.max(dq / vcap, axis=1))
        self.t = float(t0) + np.r_[0.0, np.cumsum(self.seg_dt)]
        self.v_cap = vcap

    @property
    def t_end(self) -> float:
        return float(self.t[-1])

    @property
    def e_end(self) -> float:
        return float(self.e[-1])

    @property
    def last_row(self) -> np.ndarray:
        return self.q[-1].copy()

    def _seg(self, t: float) -> int:
        return int(min(max(np.searchsorted(self.t, t, side="right") - 1, 0), len(self.seg_dt) - 1))

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(q, v); t <= t0 -> 起点 (v 取首段斜率, 不往回外推); t >= t_end -> (末行, 0)。"""
        t = float(t)
        if t >= self.t[-1]:
            return self.q[-1].copy(), np.zeros(self.q.shape[1])
        k = self._seg(t)
        v = (self.q[k + 1] - self.q[k]) / self.seg_dt[k]
        s = min(max(t - self.t[k], 0.0), self.seg_dt[k])
        return self.q[k] + v * s, v

    def e_at(self, t: float) -> float:
        """墙钟 t -> 执行时钟 e (首段之前 = e0, 末行之后冻结 = e_end)。"""
        t = float(t)
        if t <= self.t[0]:
            return float(self.e[0])
        if t >= self.t[-1]:
            return float(self.e[-1])
        k = self._seg(t)
        return float(self.e[k] + (self.e[k + 1] - self.e[k]) * (t - self.t[k]) / self.seg_dt[k])

    def moving(self, t: float) -> bool:
        return float(t) < self.t[-1]

    @classmethod
    def first(cls, start_q, rows, v_cap, t0: float, e_obs: float, row_dt: float = ROW_DT) -> "RetimedReference":
        """首块 (或保持后的块): 起点 = 静止实测 / 当前命令, 一行都不丢 (保持时 e_now = e_obs)。"""
        n = len(np.asarray(rows))
        return cls(start_q, rows, e_obs + row_dt * np.arange(1, n + 1), v_cap, t0, e_obs)

    def splice(self, t_s: float, rows, e_obs: float, row_dt: float = ROW_DT) -> "SpliceResult":
        """新 chunk 在墙钟 t_s 接入: 起点 = 本参考在 t_s 的值; 执行时刻 <= e(t_s) 的行丢弃 (latest_only)。

        运动中 e(t_s) 已走过 δ (= t_s - now 对应的执行量), 保持中 e 冻结 = 一行不丢, 不需要单独的 δ_e。
        全部过期 -> expired=True, reference=None: 调用方继续跟当前参考到末行后保持, 计数 chunk_expired。
        """
        rows = np.asarray(rows, dtype=np.float64)
        e_cut = self.e_at(t_s)
        row_e = float(e_obs) + row_dt * np.arange(1, len(rows) + 1)
        keep = row_e > e_cut + 1e-12
        dropped = int(len(rows) - np.count_nonzero(keep))
        if not np.any(keep):
            return SpliceResult(None, dropped, True, e_cut)
        k0 = int(np.argmax(keep))
        start, _ = self.sample(t_s)
        ref = RetimedReference(start, rows[k0:], row_e[k0:], self.v_cap, t_s, e_cut)
        return SpliceResult(ref, dropped, False, e_cut)


@dataclass(frozen=True)
class SpliceResult:
    reference: RetimedReference | None
    dropped: int
    expired: bool
    e_cut: float

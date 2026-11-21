"""D43 / D44 / D45: Ruckig 在线跟踪核心 (control/online_ruckig.py) + streaming_js 平滑接入。

核心: v / a / j 不超限 (100 Hz 命令流有限差分, 容差 1.01) / 最后一行精确 / 不早到 / 各自由度同步 (franky #76) /
      刹停不回退 / 出错显式失败 / 从不设 intermediate_positions / tick 相位断点可被五次 Hermite 精确复现 /
      重定时 + 执行时钟 + 过期行丢弃 / 连续 chunk + 模拟推理延迟。
streaming: 读固件 max_spd 定 v / 读不到拒绝启动 / HOLD 与陈旧刹停 (不再走向落后的目标) / 遥操不平滑且切换无跳变 /
           切入平滑无速度阶跃 / Ruckig 出错保持 + 报故障 / 关节限位钳位 / profile 开关 (采集关、VLA 开)。
全部 FakeArm + FakeClock + 手动 step(now), 不起线程。
"""
import numpy as np
import pytest

from realstack.config.loader import load_profile
from realstack.config.schema import SmoothingCfg, StreamingCfg
from realstack.control.online_ruckig import (ROW_DT, Limits, OnlineTracker, RetimedReference, RuckigFailure)
from realstack.control.streaming import StreamingJSBackend
from realstack.core.clock import FakeClock
from realstack.core.errors import ConfigError, HardwareError
from realstack.core.types import JointTarget
from realstack.hw.fake.arm import FACTORY_MAX_SPD, FakeArm

ruckig = pytest.importorskip("ruckig")   # 平滑是可选依赖 (pip ruckig==0.19.4); 没装就跳过本文件
Result = ruckig.Result

MAX_SPD = np.asarray(FACTORY_MAX_SPD)
ACC, JERK = 20.0, 800.0
LIM = Limits.from_firmware(MAX_SPD, 30, ACC, JERK)
DT = 0.01
CTRL_DT = 1.0 / 30.0
SAFETY_MAX = 4.1887902047863905  # profile 默认安全链限速
TOL = 1.01


def _fd_ratios(P, dt, lim=LIM):
    P = np.asarray(P)
    v = np.diff(P, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    j = np.diff(a, axis=0) / dt
    def r(x, m):
        return float(np.max(np.abs(x) / m)) if len(x) else 0.0
    return r(v, lim.v), r(a, lim.a), r(j, lim.j)


def _track(ref, tr, t0=0.0, max_s=10.0):
    P, t = [tr.state[0]], t0
    while t < t0 + max_s:
        rq, rv = ref.sample(t + tr.dt)
        q, v, _ = tr.step(rq, rv)
        t += tr.dt
        P.append(q)
        if t >= ref.t_end and np.max(np.abs(v)) < 1e-12 and np.allclose(q, ref.last_row, atol=1e-12):
            break
    return np.asarray(P)


# ---------------------------------------------------------------- 核心
def test_limits_from_firmware_and_validation():
    assert np.allclose(LIM.v, [0.942] * 4 + [1.176] * 3)
    assert np.allclose(LIM.a, ACC) and np.allclose(LIM.j, JERK)
    assert np.allclose(LIM.capped(1.0).v, [0.942] * 4 + [1.0] * 3)
    for bad in (dict(speed_percent=0), dict(speed_percent=101), dict(accel=0.0), dict(jerk=float("nan"))):
        kw = dict(max_spd_rad_s=MAX_SPD, speed_percent=30, accel=ACC, jerk=JERK) | bad
        with pytest.raises(ValueError):
            Limits.from_firmware(**kw)
    with pytest.raises(ValueError):
        Limits.from_firmware([3.14] * 6 + [0.0], 30, ACC, JERK)


def test_tracker_respects_limits_last_row_exact_not_early_and_dofs_synchronized():
    rng = np.random.default_rng(0)
    start = np.zeros(7)
    rows = np.cumsum(rng.normal(0, 0.03, (8, 7)), axis=0)
    rows[3] += 0.3                                      # 一次 0.3 rad 的跳变 (6 月 raw 边界跳变量级)
    rows[-1] = rows[-2] + np.linspace(0.05, 0.2, 7)     # 末段所有关节都在动 -> 同步到达可测
    ref = RetimedReference.first(start, rows, LIM.v, 0.0, 0.0)
    tr = OnlineTracker(LIM, DT)
    tr.reset(start)
    P = _track(ref, tr)
    rv, ra, rj = _fd_ratios(P, DT)
    assert rv <= TOL and ra <= TOL and rj <= TOL, (rv, ra, rj)
    assert np.max(np.abs(P[-1] - rows[-1])) < 1e-9                       # 最后一行精确
    t = np.arange(len(P)) * DT
    arrive = [t[np.nonzero(np.abs(P[:, j] - rows[-1, j]) > 1e-6)[0][-1] + 1] for j in range(7)]
    assert min(arrive) >= ref.t_end - 1e-9                                # 不早于参考到达 (franky #76)
    assert max(arrive) - min(arrive) <= DT + 1e-9                         # 各自由度同步到达


def test_brake_stops_without_backtracking_and_then_holds():
    tr = OnlineTracker(LIM, DT)
    v0 = np.array([0.9, -0.9, 0.5, -0.2, 1.1, -1.1, 0.0])
    tr.reset(np.zeros(7), v0, np.array([5.0, -5.0, 0, 0, 0, 0, 0]))
    P, stopped, n = [np.zeros(7)], False, 0
    while not stopped and n < 200:
        q, v, a, stopped = tr.brake()
        P.append(q)
        n += 1
    assert stopped and n < 30
    P = np.asarray(P)
    d = np.diff(P, axis=0)
    assert np.all(d * np.sign(v0) >= -1e-12)                              # 每个关节只沿初速方向走, 不回退
    assert np.all(np.abs(d[:, v0 == 0]) < 1e-12)
    _, ra, rj = _fd_ratios(P, DT, Limits(v=np.full(7, 10.0), a=LIM.a, j=LIM.j))
    assert rj <= TOL
    q_hold = P[-1]
    for _ in range(5):
        q, v, a, stopped = tr.brake()
        assert stopped and np.array_equal(q, q_hold) and not v.any() and not a.any()
    k = tr.tick_knots()
    assert np.allclose(k.offsets, [0.0, DT]) and np.allclose(k.q, q_hold)


def test_ruckig_error_is_explicit_failure_and_state_unchanged():
    tr = OnlineTracker(LIM, DT)
    tr.reset(np.zeros(7))

    class Broken:
        def update(self, inp, out):
            return Result.ErrorInvalidInput

        def reset(self):
            pass

    tr._otg = Broken()
    with pytest.raises(RuckigFailure):
        tr.step(np.ones(7))
    with pytest.raises(RuckigFailure):
        tr.reset(np.zeros(7), np.full(7, 0.5)) or tr.brake()
    q, v, a = tr.state
    assert np.allclose(q, 0.0) and np.allclose(v, 0.5)                    # 失败不改状态


def test_settled_residual_from_june_replay_does_not_fail():
    """6 月回放实测输入: j7 残差 v=1.35e-10 / dp=-1.35e-12 -> Ruckig 0.19.4 报 step 2 同步失败; 吸附后正常。"""
    lim = Limits.from_firmware(MAX_SPD, 30, ACC, JERK)
    q = np.array([-0.01894427990098097, 0.8939860268423937, -0.4069588113079853, 1.314444967637722,
                  -0.2587983880800369, -0.6404909079543293, 0.3706889208179242])
    v = np.array([0, 6.938893903907228e-18, -1.734723475976807e-18, 6.938893903907228e-18,
                  -1.084202172485504e-19, 3.469446951953614e-18, 1.350880144633347e-10])
    tgt = q.copy()
    tgt[6] = 0.3706889208165735
    tr = OnlineTracker(lim, DT)
    tr.reset(q, v)
    q1, v1, a1 = tr.step(tgt, np.zeros(7))
    assert np.allclose(q1, tgt, atol=1e-12) and np.max(np.abs(v1)) < 1e-9 and tr.sync_fallbacks == 0


def test_residual_within_ruckig_precision_settles_exactly_even_if_ruckig_never_recomputes():
    """11-14 Codex WSL 长跑: Ruckig 轨迹走完时终点只保证差 < 1e-8 (0.19.4 profile.hpp p_precision), 输入与它内存的上一拍
    输出一致时不重算 -> j1 永远卡在 -1.29e-9 (旧吸附阈值 1e-9 够不着)。核心必须在 Ruckig 精度内自己吸附。
    这里把 _update 换成"不重算、原样返回输入状态"的假 Ruckig, 与平台无关地复现卡住; 精度带外的残差照旧交给 Ruckig。"""
    from realstack.control import online_ruckig as core

    assert core.SETTLE_Q >= 1e-8 and core.SETTLE_V >= 1e-8 and core.SETTLE_A >= 1e-10   # 覆盖 Ruckig 0.19.4 精度
    assert core.SETTLE_Q < 1.1e-8                                                       # 不借机放宽
    tgt = np.array([-0.08774592314209322, 0.6384976650364595, -0.254612814308057, 1.5165011300709061,
                    -0.31261649613949644, -0.37257344018294086, 0.14015534382057698])
    for off, snapped in ((-1.2934026627497985e-09, True), (9.9e-9, True), (-1e-8, True), (2e-8, False)):
        tr = OnlineTracker(LIM, DT)
        q0 = tgt.copy()
        q0[0] += off
        tr.reset(q0, np.r_[2.168404344971009e-19, np.zeros(6)])
        seen = []

        def frozen_update(tr=tr, seen=seen):
            q = np.asarray(tr._inp.current_position, dtype=np.float64)
            seen.append(q.copy())
            tr._q, tr._v, tr._a = q.copy(), np.zeros(7), np.zeros(7)
            tr._last_time, tr._held = DT, False
            return tr.state

        tr._update = frozen_update
        q1, v1, a1 = tr.step(tgt, np.zeros(7))
        if snapped:
            assert np.array_equal(q1, tgt) and seen[0][0] == tgt[0] and not v1.any() and not a1.any()
        else:
            assert seen[0][0] == q0[0]                                    # 精度带外: 不吸附, 交给 Ruckig 去走


# Codex 11-14 历史数据长跑隔离出的生成器输入 (validation/20261114_realdata_chain_r1/generator_reproduction.json 第 1 例):
# Linux cp310 ruckig 0.19.4 wheel 上旧核心第 23 拍起卡住 3000 拍不收敛; Windows wheel 两版都收敛 (数值路径不同)。
_CODEX_CASE_ROWS = np.array([
    [-0.0929669755577879, 0.6024143622689214, -0.25590950744281654, 1.5213403600876891,
     -0.3170999278346448, -0.3623790925567129, 0.14959984515237948],
    [-0.0929669755577879, 0.6024143622689214, -0.25590950744281654, 1.5213403600876891,
     -0.3170999278346448, -0.3623790925567129, 0.14959984515237948],
    [-0.09245135428123494, 0.6117413516176241, -0.2555464520072115, 1.5204828222166835,
     -0.3161325345686735, -0.3657502883121033, 0.14710341459129603],
    [-0.09095995078127693, 0.6208717330988518, -0.25514060290184026, 1.5192441859936878,
     -0.31522725953512837, -0.3684716061824872, 0.14496830841110905],
    [-0.08948775533068114, 0.6304544524912294, -0.2549470743143756, 1.5179235244091174,
     -0.3141320678263469, -0.37095550324169047, 0.1421064588589531],
    [-0.08774592314209322, 0.6384976650364595, -0.254612814308057, 1.5165011300709061,
     -0.31261649613949644, -0.37257344018294086, 0.14015534382057698]])
_CODEX_CASE_E = [2.807522272594654, 2.824810040825853, 2.8581433741591864, 2.89147670749252, 2.9248100408258533,
                 2.9581433741591865]
_CODEX_CASE_BOUNDS = [[-2.7401669256310974, 2.7401669256310974], [-1.7540558982543013, 1.8186330805780915],
                      [-2.8047441079548876, 2.792526803190927], [-1.0471975511965976, 2.199114857512855],
                      [-2.8047441079548876, 2.792526803190927], [-0.7592182246175333, 0.9599310885968813],
                      [-1.6999506914424771, 1.7121679962064371]]


def test_codex_realdata_chunk_converges_exactly_on_every_ruckig_wheel():
    v_cap = [0.942] * 4 + [1.176] * 3
    ref = RetimedReference(_CODEX_CASE_ROWS[0], _CODEX_CASE_ROWS[1:], _CODEX_CASE_E[1:], v_cap, 5.91, _CODEX_CASE_E[0])
    assert ref.t[-1] == pytest.approx(6.060621101564532, abs=1e-12)
    tr = OnlineTracker(Limits(v_cap, ACC, JERK), DT, q_bounds=_CODEX_CASE_BOUNDS)
    tr.reset(_CODEX_CASE_ROWS[0])
    for i in range(60):
        t = (6_110_000_000 + (i + 1) * 10_000_000 - 200_000_000) / 1e9
        q, v, a = tr.step(*ref.sample(t))
        if t >= ref.t_end and np.array_equal(q, ref.last_row) and not v.any() and not a.any():
            break
    else:
        pytest.fail(f"没有精确收敛: 残差 {(q - ref.last_row).tolist()} v {v.tolist()}")
    assert i < 30 and tr.limit_clamped == 0 and tr.sync_fallbacks == 0


def test_sync_failure_falls_back_to_unsynchronized_recompute_within_limits():
    from ruckig import Ruckig, Synchronization

    tr = OnlineTracker(LIM, DT)
    tr.reset(np.zeros(7))
    real = Ruckig(7, DT)
    seen = []

    class FailTimeSync:
        def update(self, inp, out):
            seen.append(inp.synchronization)
            if inp.synchronization == Synchronization.Time:
                raise RuntimeError("[ruckig] error in step 2")
            return real.update(inp, out)

        def reset(self):
            real.reset()

    tr._otg = FailTimeSync()
    P = [np.zeros(7)]
    for k in range(40):
        P.append(tr.step(np.full(7, 0.1), np.zeros(7))[0])
    assert tr.sync_fallbacks == 40 and seen[:2] == [Synchronization.Time, Synchronization.No]
    assert tr._inp.synchronization == Synchronization.Time          # 兜底后恢复默认同步
    rv, ra, rj = _fd_ratios(P, DT)
    assert rv <= TOL and ra <= TOL and rj <= TOL


def test_q_bounds_clamp_only_outward_and_only_the_offending_joint():
    """czj 11-14: ROS 与 streaming 统一用钳位。
    j6 带速冲向下限 (刹车距离 > 剩余距离) -> 只钳 j6 并停下, 其它关节照常。"""
    bounds = np.tile([-5.0, 5.0], (7, 1))
    bounds[5] = [-0.76, 5.0]                       # ~ -43.5 deg
    tr = OnlineTracker(LIM, DT, q_bounds=bounds)
    q0 = np.zeros(7)
    q0[5] = -0.74
    v0 = np.full(7, -0.9)
    v0[5] = -1.1
    tr.reset(q0, v0)
    tq = np.full(7, -0.5)
    tq[5] = -0.76                                  # 目标就在限位上 (= 安全链夹过的行)
    P = [q0]
    for _ in range(80):
        P.append(tr.step(tq, np.zeros(7))[0])
        k = tr.tick_knots()
        assert k.q[:, 5].min() >= -0.76 - 1e-12 and np.allclose(k.q[-1], P[-1])
    P = np.asarray(P)
    assert tr.limit_clamped > 0 and P[:, 5].min() >= -0.76 - 1e-12 and np.isclose(P[-1, 5], -0.76)
    others = [0, 1, 2, 3, 4, 6]
    rv, ra, rj = _fd_ratios(P[:, others], DT, Limits(v=LIM.v[others], a=LIM.a[others], j=LIM.j[others]))
    assert ra <= TOL and rj <= TOL, (ra, rj)     # 其它关节不被连带急停
    assert np.allclose(P[-1, others], -0.5, atol=1e-9)
    # 起点本就在限位外: 不硬拉回 (跳变), 往里平滑走, 不算钳位
    tr2 = OnlineTracker(LIM, DT, q_bounds=bounds)
    q1 = np.zeros(7)
    q1[5] = -0.77
    tr2.reset(q1)
    P2 = [q1] + [tr2.step(np.where(np.arange(7) == 5, -0.7, 0.0))[0] for _ in range(60)]
    P2 = np.asarray(P2)
    assert tr2.limit_clamped == 0 and P2[:, 5].min() >= -0.77 - 1e-12 and np.isclose(P2[-1, 5], -0.7)
    assert max(_fd_ratios(P2, DT)) <= TOL
    with pytest.raises(ValueError):
        OnlineTracker(LIM, DT, q_bounds=np.tile([1.0, -1.0], (7, 1)))


def test_never_sets_intermediate_positions():
    tr = OnlineTracker(LIM, DT)
    tr.reset(np.zeros(7))
    for k in range(20):
        tr.step(np.full(7, 0.01 * k), np.full(7, 0.3))
    tr.brake()
    assert len(tr._inp.intermediate_positions) == 0
    src = (__import__("realstack.control.online_ruckig", fromlist=["x"]).__file__)
    text = open(src, encoding="utf-8").read()
    assert "intermediate_positions =" not in text and "intermediate_positions=" not in text


def _hermite(p0, v0, a0, p1, v1, a1, T, s):
    c3 = (20 * (p1 - p0) - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T * T) / (2 * T ** 3)
    c4 = (30 * (p0 - p1) + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T * T) / (2 * T ** 4)
    c5 = (12 * (p1 - p0) - (6 * v1 + 6 * v0) * T - (a0 - a1) * T * T) / (2 * T ** 5)
    return p0 + v0 * s + a0 / 2 * s * s + c3 * s ** 3 + c4 * s ** 4 + c5 * s ** 5


def test_tick_knots_reproduce_generated_polynomial_with_quintic_hermite():
    rng = np.random.default_rng(1)
    rows = np.cumsum(rng.normal(0, 0.04, (8, 7)), axis=0)
    ref = RetimedReference.first(np.zeros(7), rows, LIM.v, 0.0, 0.0)
    tr = OnlineTracker(LIM, DT)
    tr.reset(np.zeros(7))
    worst, multi, t = 0.0, 0, 0.0
    for _ in range(150):
        rq, rv = ref.sample(t + DT)
        q_prev = tr.state[0]
        q, v, a = tr.step(rq, rv)
        t += DT
        k = tr.tick_knots()
        assert k.offsets[0] == 0.0 and k.offsets[-1] == pytest.approx(DT) and np.all(np.diff(k.offsets) > 0)
        assert np.allclose(k.q[0], q_prev, atol=1e-12) and np.allclose(k.q[-1], q, atol=1e-12)
        multi += len(k.offsets) > 2
        traj = tr._out.trajectory
        for m in range(len(k.offsets) - 1):
            T = k.offsets[m + 1] - k.offsets[m]
            for s in np.linspace(0.0, T, 5):
                exact = np.asarray(traj.at_time(k.traj_time0 + k.offsets[m] + s)[0])
                h = _hermite(k.q[m], k.v[m], k.a[m], k.q[m + 1], k.v[m + 1], k.a[m + 1], T, s)
                worst = max(worst, float(np.max(np.abs(exact - h))))
    assert multi > 0          # 确实有 tick 内的相位切换
    assert worst < 1e-9


def test_reference_retiming_and_execution_clock():
    v = np.full(7, 1.0)
    rows = np.array([np.full(7, 0.01), np.full(7, 0.11), np.full(7, 0.12)])   # 第 2 段 0.1 rad -> 0.1 s
    ref = RetimedReference.first(np.zeros(7), rows, v, t0=5.0, e_obs=2.0)
    assert np.allclose(ref.seg_dt, [ROW_DT, 0.1, ROW_DT])                     # 只拉长, 不缩短
    assert ref.t_end == pytest.approx(5.0 + 2 * ROW_DT + 0.1)
    assert np.allclose(ref.sample(5.0 + ROW_DT + 0.05)[0], 0.06)
    assert np.allclose(ref.sample(5.0 + ROW_DT + 0.05)[1], 1.0)
    # 执行时钟: 拉长的段里按 名义 / 墙钟 比例走; 末行之后冻结; 首段之前 = e_obs
    assert ref.e_at(4.0) == pytest.approx(2.0)
    assert ref.e_at(5.0 + ROW_DT + 0.05) == pytest.approx(2.0 + ROW_DT + ROW_DT / 2)
    assert ref.e_at(100.0) == pytest.approx(2.0 + 3 * ROW_DT) and not ref.moving(100.0)
    q, dq = ref.sample(100.0)
    assert np.allclose(q, 0.12) and not dq.any()
    with pytest.raises(ValueError):
        RetimedReference(np.zeros(7), rows, [1.0, 1.0, 2.0], v, 0.0, 0.0)    # 行时刻不严格递增


def test_splice_drops_expired_rows_while_moving_none_while_holding_and_reports_all_expired():
    v = np.full(7, 1.0)
    rows = np.linspace(0.01, 0.08, 8)[:, None] * np.ones(7)
    ref = RetimedReference.first(np.zeros(7), rows, v, t0=0.0, e_obs=0.0)
    # 运动中: 观测在 e=0 拍, 推理 0.1 s 后到达, t_s = now + 0.02 -> e(t_s)=0.12 -> 前 3 行 (e<=0.1) 过期
    res = ref.splice(0.12, rows + 1.0, e_obs=0.0)
    assert not res.expired and res.dropped == 3 and res.e_cut == pytest.approx(0.12)
    assert np.allclose(res.reference.q[0], ref.sample(0.12)[0])             # 起点 = 旧参考在 t_s 的值
    assert np.allclose(res.reference.q[1:], rows[3:] + 1.0)
    assert res.reference.e[1] == pytest.approx(4 * ROW_DT)
    # 保持中 (旧参考已走完): e 冻结在 e_end; 在 e_end 拍的观测 -> 一行不丢 (= 阻塞执行, 推理多慢都一样)
    t_late = ref.t_end + 3.0
    res = ref.splice(t_late, rows, e_obs=ref.e_end)
    assert not res.expired and res.dropped == 0 and np.allclose(res.reference.q[0], rows[-1])
    # 观测在 e=0 拍, 到达时旧参考已执行完 (e 冻结在 e_end) -> 整块过期 -> 显式 expired, 没有新参考
    res = ref.splice(0.3, rows, e_obs=0.0)
    assert res.expired and res.reference is None and res.dropped == 8


def test_continuous_chunks_with_inference_delay_stay_within_limits():
    """8f #69 验收: chunk + 100-300 ms 模拟推理延迟逐段替换, 生成器从不 reset, 全程 v / a / j 不超限。"""
    rng = np.random.default_rng(2)
    tr = OnlineTracker(LIM, DT)
    q0 = np.zeros(7)
    tr.reset(q0)

    def chunk(q_from):   # 16 行: 平滑漂移 + 0.3 deg 抖动 + 偶尔折返
        drift = rng.normal(0, 0.02, 7)
        k = np.arange(1, 17)[:, None]
        return q_from + drift * k * np.sign(np.sin(k / 5.0 + rng.uniform(0, 3))) + rng.normal(0, 0.005, (16, 7))

    ref = RetimedReference.first(q0, chunk(q0), LIM.v, 0.0, 0.0)
    t, P, expired = 0.0, [q0], 0
    pending = []   # (到达时刻, rows, e_obs)
    next_obs = 0.0
    while t < 12.0:
        if t >= next_obs and not pending:          # 拍观测 -> 推理 -> 到达
            pending.append((t + rng.uniform(0.1, 0.3), chunk(tr.state[0]), ref.e_at(t)))
        if pending and t >= pending[0][0]:
            _, rows, e_obs = pending.pop(0)
            res = ref.splice(t + 0.02, rows, e_obs)
            expired += res.expired
            if res.reference is not None:
                ref = res.reference
            next_obs = t + 0.3
        rq, rv = ref.sample(t + DT)
        q, v, a = tr.step(rq, rv)
        t += DT
        P.append(q)
    rv_, ra_, rj_ = _fd_ratios(P, DT)
    assert rv_ <= TOL and ra_ <= TOL and rj_ <= TOL, (rv_, ra_, rj_)
    assert expired == 0


# ---------------------------------------------------------------- streaming 接入
def jt(q, g=None):
    return JointTarget(q=np.asarray(q, dtype=np.float64) * np.ones(7), gripper=g)


class Faults:
    def __init__(self):
        self.fails, self.oks = [], 0

    def ok(self):
        self.oks += 1

    def fail(self, detail=""):
        self.fails.append(detail)
        return len(self.fails)


def _smooth(clock, *, q0=None, stale_s=1.5, joint_limits=None, speed_percent=30, rate_hz=100.0):
    arm = FakeArm(q0=q0, clock=clock, tau=0.0)
    faults = Faults()
    b = StreamingJSBackend(arm=arm, gripper=None, gripper_force_n=5.0, write_faults=faults, clock=clock,
                           rate_hz=rate_hz, stale_s=stale_s, dt_control=CTRL_DT, max_speed_rad_s=SAFETY_MAX,
                           smoothing={"speed_percent": speed_percent, "accel": ACC, "jerk": JERK},
                           joint_limits=joint_limits)
    return b, arm, faults


def _prepare(b):
    """= start() 起线程前做的事 (读实测 q 作起点 + 读固件 max_spd 建生成器), 测试不起线程。"""
    b.seed_from_arm()
    b._start_smoothing()


def _sent(arm):
    return np.asarray([c[1] for c in arm.commands if c[0] == "move_js"])


def _drive(b, clock, targets, t0=0.0, after_s=0.0, rate_hz=100.0, before_push=None):
    """30 Hz 推目标 (精确时刻) + rate_hz 发送, 同一时刻先推后发; 返回结束时刻。
    before_push(k) 在第 k 次推目标前调 (模拟控制环 set_smoothing)。"""
    dt = 1.0 / rate_hz
    n = int(round((len(targets) * CTRL_DT + after_s) / dt))
    pushes = [(t0 + k * CTRL_DT, 0, k) for k in range(len(targets))]
    steps = [(t0 + i * dt, 1, i) for i in range(n)]
    for t, kind, k in sorted(pushes + steps):
        clock.sleep_until(t)
        if kind == 0:
            if before_push is not None:
                before_push(k)
            b.set_target(jt(targets[k]))
        else:
            b.step(t)
    return t0 + n * dt


def test_streaming_smoothing_reads_firmware_speed_and_caps_vaj():
    clock = FakeClock()
    b, arm, faults = _smooth(clock)
    _prepare(b)
    assert np.allclose(b.status()["smoothing"]["v"], [0.942] * 4 + [1.176] * 3)
    targets = [0.05 * (k + 1) for k in range(10)]          # 1.5 rad/s 的目标流 (> v 上限)
    _drive(b, clock, targets, after_s=0.9)
    P = np.vstack([np.zeros(7), _sent(arm)])
    rv, ra, rj = _fd_ratios(P, DT, b._tracker.limits)
    assert rv <= TOL and ra <= TOL and rj <= TOL, (rv, ra, rj)
    assert np.allclose(P[-1], 0.5, atol=1e-9)                 # 跟上并精确停在最后目标
    assert b.clamped == 0 and faults.fails == []


def test_streaming_smoothing_refuses_to_start_without_firmware_speed():
    clock = FakeClock()
    b, arm, _ = _smooth(clock)
    arm.max_spd = None
    with pytest.raises(HardwareError, match="max_spd"):
        b.start()
    assert b._thread is None and _sent(arm).size == 0


def test_streaming_hold_brakes_in_place_instead_of_chasing_lagging_target():
    clock = FakeClock()
    b, arm, faults = _smooth(clock)
    _prepare(b)
    targets = [0.1 * (k + 1) for k in range(10)]           # 3 rad/s: 生成器明显落后
    t = _drive(b, clock, targets)
    q_at_hold = _sent(arm)[-1].copy()
    assert np.max(1.0 - q_at_hold) > 0.3                     # 落后最后目标 > 0.3 rad
    b.set_smoothing(policy=True, hold=True)
    n0 = len(_sent(arm))
    for i in range(60):                                       # HOLD 期间控制环仍推冻结目标
        if i % 3 == 0:
            b.set_target(jt(1.0))
        b.step(t)
        t += DT
        clock.sleep_until(t)
    after = _sent(arm)[n0 - 1:]
    d = np.diff(after, axis=0)
    assert np.all(d >= -1e-12)                                # 不回退
    assert np.max(after[-1] - q_at_hold) < 0.06               # 刹车距离 (~v^2/2a + v a / j), 不是走到 1.0
    assert np.allclose(after[-1], after[-10])                 # 已停住
    # 恢复: 新段从停住的点起步, 无跳变
    q_stop = after[-1].copy()
    b.set_smoothing(policy=True, hold=False)
    b.set_target(jt(q_stop[0] + 0.05))
    b.step(t)
    assert np.max(np.abs(_sent(arm)[-1] - q_stop)) < 1e-3
    assert faults.fails == []


def test_streaming_stale_brakes_and_faults_once():
    clock = FakeClock()
    b, arm, faults = _smooth(clock, stale_s=0.1)
    _prepare(b)
    _drive(b, clock, [0.1 * (k + 1) for k in range(6)], after_s=0.5)
    P = _sent(arm)
    assert faults.fails == ["stale_target"] and b.stale_count == 1
    assert np.all(np.diff(P, axis=0) >= -1e-12)
    assert np.allclose(P[-1], P[-15]) and P[-1][0] < 0.6      # 停在途中, 没追最后目标 0.6
    rv, ra, rj = _fd_ratios(np.vstack([np.zeros(7), P]), DT, b._tracker.limits)
    assert rv <= TOL and ra <= TOL and rj <= TOL


def test_streaming_teleop_is_unsmoothed_and_switching_has_no_jump_or_velocity_step():
    clock = FakeClock()
    b, arm, faults = _smooth(clock)
    _prepare(b)
    vel = 0.5                                                  # rad/s, 低于 v 上限
    targets = [vel * CTRL_DT * (k + 1) for k in range(30)]
    # 前 10 拍遥操 (不平滑), 中间 10 拍策略 (平滑), 后 10 拍又遥操
    def mode(k):
        b.set_smoothing(policy=10 <= k < 20, hold=False)
    _drive(b, clock, targets, before_push=mode)
    P = np.vstack([np.zeros(7), _sent(arm)])                  # P[i + 1] = t = i * 10 ms 发出的命令
    # 遥操段 (t < 0.333 s) = 原线性插值, 匀速 0.5 rad/s, 不受生成器的 v 上限 / 滞后影响
    v = np.diff(P[:34], axis=0) / DT
    assert np.allclose(v[1:], vel, atol=1e-6)
    # 切入平滑 (t = 0.333 s) 前后加速度不超限: 用最近两次发送的差分速度起步; 当静止起步会是 0.5 / 0.01 = 50 rad/s^2
    a = np.diff(np.diff(P[3:68], axis=0), axis=0) / DT ** 2
    assert np.max(np.abs(a)) <= ACC * TOL, np.max(np.abs(a))
    # 切回遥操 (t = 0.667 s): 新段从最后实际发出的 q 起步, 无位置跳变 (之后是遥操自己的速度, 不平滑)
    k_off = 68
    assert np.max(np.abs(P[k_off + 1] - P[k_off])) <= b.max_step + 1e-12
    assert b.clamped == 0 and faults.fails == []
    assert b.status()["smoothing"]["active"] is False


def test_streaming_ruckig_failure_holds_last_sent_and_faults():
    clock = FakeClock()
    b, arm, faults = _smooth(clock)
    _prepare(b)
    t = _drive(b, clock, [0.02, 0.04, 0.06])
    last = _sent(arm)[-1].copy()

    class Broken:
        def update(self, inp, out):
            return Result.ErrorExecutionTimeCalculation

        def reset(self):
            pass

    b._tracker._otg = Broken()
    q = b.step(t)
    assert np.array_equal(q, last) and np.array_equal(_sent(arm)[-1], last)
    assert faults.fails and "ruckig" in faults.fails[-1] and b.ruckig_errors == 1


def test_streaming_smoothing_never_exceeds_joint_limits():
    clock = FakeClock()
    lim = np.tile([-5.0, 5.0], (7, 1))
    lim[0] = [-1.0, 0.3]                                       # 只有 j1 有近处的限位
    b, arm, faults = _smooth(clock, joint_limits=lim)
    _prepare(b)
    # 遥操以 1.5 rad/s 冲到 0.25, 此刻切给策略、目标 = 0.3: 从 1.5 rad/s 刹停要 ~0.075 rad > 剩余 0.05 -> 会越过
    targets = [0.05, 0.10, 0.15, 0.20, 0.25] + [0.3] * 10

    def mode(k):
        b.set_smoothing(policy=k >= 5)
    _drive(b, clock, targets, after_s=0.3, before_push=mode)
    P = np.vstack([np.zeros(7), _sent(arm)])
    assert P[:, 0].max() <= 0.3 + 1e-12
    assert b.limit_clamped > 0 and np.allclose(P[-1], 0.3)
    # 切入平滑之后, 没碰限位的关节加速度 / jerk 照常在限内 (只停被钳的 j1, 不连带急停其它关节)
    lim_o = b._tracker.limits
    rv, ra, rj = _fd_ratios(P[17:, 1:], DT, Limits(v=lim_o.v[1:], a=lim_o.a[1:], j=lim_o.j[1:]))
    assert ra <= TOL and rj <= TOL, (ra, rj)


def test_streaming_start_outside_limits_moves_inward_without_jump():
    """6 月起点 j2 在限位外 0.04 deg: 不硬拉回限位 (= 跳变), 只拦继续往外; 往限位内平滑走。"""
    clock = FakeClock()
    lim = np.tile([-1.0, 1.0], (7, 1))
    q0 = np.zeros(7)
    q0[1] = -1.0007
    b, arm, faults = _smooth(clock, q0=q0, joint_limits=lim)
    _prepare(b)
    _drive(b, clock, [np.where(np.arange(7) == 1, -0.9, 0.0)] * 15)
    P = np.vstack([q0, _sent(arm)])
    rv, ra, rj = _fd_ratios(P, DT, b._tracker.limits)
    assert rv <= TOL and ra <= TOL and rj <= TOL, (rv, ra, rj)
    assert P[:, 1].min() >= q0[1] - 1e-12 and np.allclose(P[-1, 1], -0.9)
    assert b.limit_clamped == 0


def test_smoothing_config_defaults_off_and_only_vla_streaming_profiles_enable_it():
    assert StreamingCfg().smoothing.enabled is False
    assert (SmoothingCfg().accel_rad_s2, SmoothingCfg().jerk_rad_s3) == (20.0, 800.0)
    with pytest.raises(ConfigError):
        SmoothingCfg(accel_rad_s2=0.0)
    with pytest.raises(ConfigError):
        SmoothingCfg(jerk_rad_s3=float("inf"))
    assert load_profile("collect_software_fast").control.streaming.smoothing.enabled is False  # 采集必须关
    assert load_profile("main").control.streaming.smoothing.enabled is False  # 11-21 czj: 推理默认也关 (= 采集)
    for name, extra in (("b3_streaming", []), ("bench_ref_dagger_fast", []),
                        ("bench_ref_streaming", ["control.streaming.rate_hz=100"])):
        assert load_profile(name, extra).control.streaming.smoothing.enabled is True, name


def test_assemble_loop_passes_smoothing_and_loop_reports_policy_and_hold():
    from realstack.apps.run import assemble_loop
    from realstack.hw.fake.arm import FakeGripper
    from realstack.hw.fake.camera import FakeCamera
    from realstack.policy.fake_client import FakePolicyClient

    clock = FakeClock()
    prof = load_profile("bench_ref", ["control.backend=streaming_js", "control.streaming.rate_hz=100",
                                      "control.streaming.smoothing.enabled=true"])
    arm, grip = FakeArm(clock=clock), FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams,
                         client=FakePolicyClient([np.zeros((8, 8), np.float32)], clock=clock),
                         clock=clock, probe=False)
    m = loop.parts.motion
    assert m._smooth_cfg == {"speed_percent": float(prof.hardware.speed_percent), "accel": 20.0, "jerk": 800.0}
    assert m._jl.shape == (7, 2)
    calls = []
    m.set_smoothing = lambda policy, hold=False: calls.append((policy, hold))
    loop._last_mode = loop.parts.safety_state.mode
    loop._tick(0, CTRL_DT, clock.now())
    assert calls == [(True, False)]


def test_streaming_tick_extra_reports_last_sent_command_and_counters():
    """11-16 上机: 每拍记"实际发出的平滑命令" (cmd_q/cmd_v) + 计数, 用来区分命令超速还是臂超速。"""
    clock = FakeClock()
    b, arm, faults = _smooth(clock)
    e0 = b.tick_extra()                                       # 没 seed 也能取 (NaN, 列逐拍对齐)
    assert np.isnan(e0["cmd_q"]).all() and np.isnan(e0["cmd_v"]).all() and e0["cmd_sent"] == 0
    _prepare(b)
    b.set_smoothing(policy=True, hold=False)
    _drive(b, clock, [0.05 * (k + 1) for k in range(10)], after_s=0.2)
    e = b.tick_extra()
    assert np.allclose(e["cmd_q"], _sent(arm)[-1], atol=0)    # = 最后一次成功发出的 q
    assert np.all(np.abs(e["cmd_v"]) <= np.asarray(b._tracker.limits.v) * (1 + 1e-9))
    assert e["cmd_sent"] == b.sent and e["cmd_smooth_active"] == 1
    assert {"cmd_stale_count", "cmd_clamped", "cmd_limit_clamped", "cmd_ruckig_errors",
            "cmd_sync_fallbacks"} <= set(e)
    e["cmd_q"][0] = 99.0                                       # 返回副本, 不会被调用方改坏内部状态
    assert b.tick_extra()["cmd_q"][0] != 99.0

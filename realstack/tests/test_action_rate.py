"""policy.action_hz 与 control.hz 解耦 (快速跟手 DAgger): 策略步时钟 / 步间插值 / 饥饿与故障计数 / 100 Hz 接管交还 /
录像闸门 / 导出重采样 / shaper 换算 / 默认不变。

对标: ros2_control JointTrajectoryController 的"点按时间给, 控制器按自身频率插值采样"的测试口径 (采样点 = 解析插值);
      本仓 test_collect_app.make_dagger_run 的假硬件 DAgger 回放。
差异: 全部 FakeClock + 假硬件 (FakeArm / FakeCamera / 假主臂 / 脚本化按键), 运控后端用 movej 替身 (streaming_js 的发送线程
      与本特性无关, 只校验 profile 取值); 时间轴解析值独立于实现计算 (np.interp 于网格时刻)。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from realstack.apps.run import assemble_loop, video_fps
from realstack.config.loader import load_profile, profile_snapshot
from realstack.core.clock import FakeClock, grid_due
from realstack.core.errors import ConfigError
from realstack.core.events import ListSink, LoopEvent
from realstack.core.types import ExecutedStep, JointTarget, Source, TargetSample
from realstack.eval.record import RunRecord
from realstack.flywheel.keyboard import KeyboardInterventionSource
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.policy.arbiter import Arbiter
from realstack.policy.fake_client import FakePolicyClient
from realstack.policy.rate import StepRateAdapter, StepTickSink
from realstack.policy.shapers_builtin import create_shaper
from realstack.policy.sources import STARVED, HoldSource, PolicySource
from realstack.safety.state import SafetyMode, SafetyState
from realstack.tests.test_collect_app import FakeLeader, ScriptKeys, TickDelayDispatcher, _cams, _runs

DEG = math.pi / 180.0
FAST = "bench_ref_dagger_fast"
MOVEJ = ["control.backend=movej"]  # 运控后端替身 (见模块 docstring)
LEADER_Q = np.r_[1.5, 0.5, 0, -0.5, 0, 0.5, 0] * DEG


# =========================================================================== 网格 / 适配器单元
def test_grid_due_100hz_loop_gives_30_steps_per_second_and_rebases_on_overrun():
    nxt, hits = None, []
    for k in range(100):
        due, nxt = grid_due(nxt, k * 0.01, 1 / 30)
        if due:
            hits.append(k)
    assert len(hits) == 30 and hits[:7] == [0, 4, 7, 10, 14, 17, 20]
    assert max(np.diff(hits)) == 4 and min(np.diff(hits)) == 3
    # 迟到 >= 1 周期: 立即到拍, 从 now 重起算 (不连发补拍)
    due, nxt = grid_due(1.0, 1.2, 1 / 30)
    assert due and nxt == pytest.approx(1.2 + 1 / 30)
    assert grid_due(nxt, 1.21, 1 / 30)[0] is False


class StepSource:
    """内层来源替身: 第 p 步目标 q = [p°, 0..], 夹爪 = p mm; script[p] 可给 STARVED / None; block[p] 秒 = 推理阻塞。"""

    name = Source.POLICY

    def __init__(self, clock, script=None, block=None):
        self.clock, self.script, self.block = clock, dict(script or {}), dict(block or {})
        self.calls: list[int] = []
        self.resets = 0
        self.last_infer_ms = 0.0
        self.executor = self.dispatcher = None

    def reset(self):
        self.resets += 1

    def next_target(self, tick, snap):
        self.calls.append(tick)
        if tick in self.block:
            self.clock.advance(self.block[tick])
        if tick in self.script:
            return self.script[tick]
        q = np.zeros(7)
        q[0] = tick * DEG
        return TargetSample(tick=tick, target=JointTarget(q=q, gripper=tick / 1000.0), source=Source.POLICY,
                            step=ExecutedStep(0, tick % 8, tick, np.zeros(8, np.float32)),
                            model_action=np.full(8, tick, np.float32))


def _drive(adapter, clock, n, dt=0.01, start=0):
    out = []
    for k in range(start, start + n):
        out.append((k, clock.now(), adapter.next_target(k, None), adapter.tick_extra(k)))
        clock.sleep_until(clock.now() + dt)
    return out


def test_adapter_100_ticks_is_30_policy_steps_with_consecutive_step_ticks():
    clock = FakeClock()
    inner = StepSource(clock)
    ad = StepRateAdapter(inner, 100, 30, clock)
    out = _drive(ad, clock, 100)
    assert inner.calls == list(range(30))  # 内层按策略步号调用, 只增不跳
    steps = [x[3]["policy_step"] for x in out]
    assert steps[:8] == [0, 0, 0, 0, 1, 1, 1, 2] and steps[-1] == 29
    assert ad.n_steps == 30 and ad.n_overruns == 0
    assert all(isinstance(x[2], TargetSample) and x[2].tick == x[0] for x in out)  # 样本按控制拍号


def test_adapter_linear_interpolation_matches_analytic_and_gripper_is_newest_step():
    clock = FakeClock()
    ad = StepRateAdapter(StepSource(clock), 100, 30, clock)
    out = _drive(ad, clock, 100)
    t = np.array([x[1] for x in out])
    q = np.array([x[2].target.q[0] for x in out]) / DEG
    # 第 p 步目标 T_p 在网格时刻 (p+1)/30 到达 (≤1 步延迟), 之间线性 (首步无起点 -> 恒 T_0)
    want = np.interp(t, (np.arange(30) + 1) / 30, np.arange(30, dtype=float))
    np.testing.assert_allclose(q, want, atol=1e-9)
    assert np.all(np.diff(q) >= -1e-12) and np.max(np.diff(q)) <= 0.3 + 1e-9  # 平滑: 每 10 ms 拍 ≤ 0.3 步
    grip = np.array([x[2].target.gripper for x in out]) * 1000
    steps = np.array([x[3]["policy_step"] for x in out])
    np.testing.assert_allclose(grip, steps)  # 夹爪不插值, = 当前 (最新) 步
    alpha = np.array([x[3]["policy_alpha"] for x in out])
    assert np.all((alpha >= 0) & (alpha <= 1))
    model = np.array([x[2].model_action[0] for x in out])
    np.testing.assert_array_equal(model, steps)  # model_action / step 沿用当前步


def test_adapter_overrun_does_not_skip_or_burst_steps():
    clock = FakeClock()
    inner = StepSource(clock, block={5: 0.2})  # 第 5 步同步推理阻塞 200 ms (= 6 个步周期)
    ad = StepRateAdapter(inner, 100, 30, clock)
    out = _drive(ad, clock, 60)
    assert inner.calls == list(range(len(inner.calls)))  # 不跳步
    assert ad.n_overruns == 1
    ticks_of = {}
    for k, _, _, ex in out:
        ticks_of.setdefault(int(ex["policy_step"]), k)
    gaps = np.diff([ticks_of[p] for p in sorted(ticks_of)])
    assert gaps.min() >= 3  # 阻塞之后也不连发补拍 (阻塞步仍有完整一个周期)
    q = np.array([x[2].target.q[0] for x in out]) / DEG
    assert np.max(np.diff(q)) <= 0.3 + 1e-9  # 阻塞后也平滑插值, 不跳一整步
    # 阻塞拍之后从 now 重起算: 第 6 步在阻塞结束后一个步周期到拍
    k5, k6 = ticks_of[5], ticks_of[6]
    assert out[k6 - out[0][0]][1] - out[k5 - out[0][0]][1] == pytest.approx(0.2 + 1 / 30, abs=0.011)


def test_adapter_starved_and_none_count_per_step_and_hold_between():
    clock = FakeClock()
    inner = StepSource(clock, script={3: STARVED, 4: None})
    ad = StepRateAdapter(inner, 100, 30, clock)
    out = _drive(ad, clock, 30)
    by_step = {}
    for k, _, s, ex in out:
        by_step.setdefault(int(ex["policy_step"]), []).append(s)
    assert by_step[3] == [STARVED] * len(by_step[3])  # 饥饿步: 整个步周期 STARVED
    assert by_step[4][0] is None and all(s is STARVED for s in by_step[4][1:])  # 故障只在步拍报一次
    s5 = by_step[5][0]
    assert isinstance(s5, TargetSample) and s5.target.q[0] == pytest.approx(5 * DEG)  # 无插值起点 -> 直接 T_5
    assert by_step[6][0].target.q[0] == pytest.approx(5 * DEG)  # 之后照常从 T_5 插值


def test_adapter_reset_and_gap_restart_step_clock_immediately():
    clock = FakeClock()
    inner = StepSource(clock)
    ad = StepRateAdapter(inner, 100, 30, clock)
    _drive(ad, clock, 5)  # 步 0 @0, 步 1 @4
    ad.reset()
    assert inner.resets == 1
    out = _drive(ad, clock, 1, start=5)
    assert inner.calls == [0, 1, 2] and out[0][3]["policy_step"] == 2  # reset 后首拍即步拍; 步号继续递增
    assert out[0][2].target.q[0] == pytest.approx(2 * DEG)  # 不从 reset 前的旧目标插值
    clock.advance(0.5)
    out = _drive(ad, clock, 1, start=40)  # 漏调 (HOLD / 接管期间不调用)
    assert inner.calls[-1] == 3 and out[0][2].target.q[0] == pytest.approx(3 * DEG)
    assert math.isnan(ad.tick_extra(41)["policy_step"])  # 本拍没调用 -> NaN


def test_step_tick_sink_rewrites_tick_to_control_tick_and_keeps_policy_step():
    base = ListSink()
    s = StepTickSink(base)
    s.tick = 17
    s.emit(LoopEvent(tick=5, t=1.0, kind="chunk", data={"request_tick": 4}))
    ev = base.events[0]
    assert (ev.tick, ev.kind, ev.data) == (17, "chunk", {"request_tick": 4, "policy_step": 5})


def test_adapter_rejects_action_hz_above_control_hz():
    with pytest.raises(ValueError):
        StepRateAdapter(StepSource(FakeClock()), 30, 100, FakeClock())


# =========================================================================== 仲裁器: 故障按策略步计
class _Snap:
    class arm:  # noqa: N801 (HoldSource._freeze 只读 snap.arm.value)
        class value:  # noqa: N801
            q = np.zeros(7)
            gripper = 0.04


def test_arbiter_fault_hold_after_counts_policy_steps_not_control_ticks():
    clock = FakeClock()
    state = SafetyState(ListSink(), clock)
    inner = StepSource(clock, script={p: None for p in range(100)})  # 每步都无目标
    ad = StepRateAdapter(inner, 100, 30, clock)
    arb = Arbiter({Source.POLICY: ad, Source.HOLD: HoldSource()}, Source.POLICY, state, hold_after=3, dt=0.01)
    first_hold = None
    for k in range(20):
        state.tick = k
        arb.select(k, _Snap())
        if state.mode is SafetyMode.HOLD and first_hold is None:
            first_hold = k
        clock.sleep_until(clock.now() + 0.01)
    assert first_hold == 7 and inner.calls == [0, 1, 2]  # 第 3 个策略步 (拍 0/4/7) 才进 HOLD, 同 30/30 的 ~100 ms


# =========================================================================== 装配 / 控制循环 (100 Hz)
def _ramp_chunk(rows=8):
    c = np.zeros((rows, 8), np.float32)
    c[:, 0] = 1.0 + 0.1 * np.arange(rows)  # j1 每步 +0.1° (deg, agilex_b8 线上单位)
    c[:, 7] = 40.0
    return c


def make_fast_run(root: Path, n_ticks: int = 100, keys: dict | None = None, overrides=(), dispatch_delay=None,
                  video=False, cam_frames=None, chunks=None):
    clock = FakeClock()
    prof = load_profile(FAST, [*MOVEJ, *overrides])
    arm, grip = FakeArm(clock=clock), FakeGripper(width0=0.04, clock=clock)
    cams = _cams(clock) if cam_frames is None else {
        n: FakeCamera(name=n, frames=cam_frames[n], clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    leader = FakeLeader(LEADER_Q, grip=0.043, clock=clock)
    kb = KeyboardInterventionSource(prof.intervention.keymap, reader=ScriptKeys(keys or {}), clock=clock)
    rec = RunRecord(Path(root), "fast", profile_snapshot(prof), video=video, fps=video_fps(prof), clock=clock,
                    extra_meta={"collect_mode": "policy"})
    client = FakePolicyClient(chunks if chunks is not None else [_ramp_chunk()], clock=clock)
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock, record=rec,
                         intervention=kb, probe=False, stale_after_s=float("inf"), leader=leader)
    if dispatch_delay is not None:
        loop.parts.arbiter.sources[Source.POLICY].dispatcher = TickDelayDispatcher(client, dispatch_delay)
    loop.run(max_steps=n_ticks)
    return rec.dir, loop, client


def _tel(run):
    with np.load(run / "telemetry.npz") as z:
        return {k: z[k] for k in z.files}


def _events(run):
    return [json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_fast_profile_values_and_diff_from_bench_ref_dagger():
    p = load_profile(FAST)
    assert (p.control.hz, p.control.backend, p.control.streaming.rate_hz, p.hardware.speed_percent,
            p.policy.action_hz) == (100, "streaming_js", 200, 30, 30)   # 11-19 czj: 速度一律 30%
    assert video_fps(p) == 30 and p.logging.video is True
    a, b = profile_snapshot(load_profile("bench_ref_dagger")), profile_snapshot(p)

    def flat(d, pre=""):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
        return out
    fa, fb = flat(a), flat(b)
    diff = {k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k)}
    assert diff == {"name", "control.hz", "control.backend", "control.streaming.rate_hz",
                    "policy.action_hz",
                    "control.streaming.smoothing.enabled"}  # 11-14 D43: VLA streaming profile 开 Ruckig 平滑


def test_action_hz_schema_default_none_equal_is_legacy_and_above_rejected():
    assert load_profile("bench_ref_dagger").policy.action_hz is None
    with pytest.raises(ConfigError):
        load_profile("bench_ref", ["policy.action_hz=60"])
    same = load_profile("bench_ref", ["policy.action_hz=30"])
    clock = FakeClock()
    cams = _cams(clock)
    for c in cams.values():
        c.open()
    loop = assemble_loop(same, arm=FakeArm(clock=clock), gripper=FakeGripper(clock=clock), cameras=cams,
                         client=FakePolicyClient([_ramp_chunk()], clock=clock), clock=clock, probe=False,
                         stale_after_s=float("inf"))
    assert type(loop.parts.arbiter.sources[Source.POLICY]) is PolicySource  # = control.hz: 不装适配器
    assert loop.video_period is None


def test_loop_100hz_policy_plays_30_steps_per_second_with_interpolated_targets(tmp_path):
    run, loop, client = make_fast_run(tmp_path, n_ticks=100)
    src = loop.parts.arbiter.sources[Source.POLICY]
    assert isinstance(src, StepRateAdapter) and isinstance(src.inner, PolicySource)
    assert [r.tick for r in client.requests] == [0, 8, 16, 24]  # 请求拍 = 策略步 (horizon 8), 30 步 4 块
    tel = _tel(run)
    assert len(tel["tick"]) == 100 and set(tel["source"].tolist()) == {"policy"}
    ps = tel["extra_policy_step"]
    assert ps[0] == 0 and ps[-1] == 29 and len(np.unique(ps)) == 30
    np.testing.assert_array_equal(tel["chunk_index"], ps % 8)
    # 关节目标 = 每步 j1 (1.0 + 0.1·(p mod 8))° 在网格时刻 (p+1)/30 的线性插值
    T = 1.0 + 0.1 * (np.arange(30) % 8)
    want = np.interp(tel["t"] - tel["t"][0], (np.arange(30) + 1) / 30, T)
    np.testing.assert_allclose(np.degrees(tel["target_q"][:, 0]), want, atol=1e-6)
    np.testing.assert_allclose(tel["target_grip"], 0.040)
    assert np.all(tel["loop_dt"][1:] == pytest.approx(0.01))
    ev = [e for e in _events(run) if e["kind"] == "safety_baseline"]
    assert ev  # 启动序列照常


def test_loop_100hz_policy_errors_go_hold_after_three_steps_and_events_on_control_ticks(tmp_path):
    def boom(req):
        raise RuntimeError("server down")
    run, loop, client = make_fast_run(tmp_path, n_ticks=20, chunks=boom)
    tel = _tel(run)
    first_hold = int(np.flatnonzero(tel["safety_mode"] == "HOLD")[0])
    assert first_hold == 7 and len(client.requests) == 3
    errs = [e for e in _events(run) if e["kind"] == "policy_error"]
    assert [(e["tick"], e["data"]["policy_step"]) for e in errs] == [(0, 0), (4, 1), (7, 2)]


def test_dagger_takeover_and_handback_at_100hz_blend_in_seconds(tmp_path):
    run, loop, _ = make_fast_run(tmp_path, n_ticks=600, keys={150: ["t"], 400: ["b"]})
    tel = _tel(run)
    # blend_s 0.5 s @ 100 Hz = 50 拍; 接管段逐 10 ms 拍转发主臂; sync 交还当拍出块 -> 无饥饿
    assert _runs(tel["source"].tolist()) == [("policy", 150), ("blend", 50), ("teleop", 200), ("blend", 50),
                                             ("policy", 150)]
    sw = [e for e in _events(run) if e["kind"] == "source_switch"]
    assert [(e["tick"], e["data"]["to"], e["data"]["blend_ticks"]) for e in sw] == [(150, "teleop", 50),
                                                                                    (400, "policy", 50)]
    np.testing.assert_allclose(tel["safe_q"][200:400], np.tile(LEADER_Q, (200, 1)), atol=1e-12)
    assert np.isnan(tel["extra_policy_step"][200:400]).all()  # 接管期间不调策略
    # 交还: 混合从最后下发的主臂姿态起步 (无跳变), 之后每 10 ms 拍的变化 <= 插值上限 (块间 0.7° 回跳 × 0.3)
    j1 = np.degrees(tel["safe_q"][399:451, 0])
    assert j1[0] == pytest.approx(1.5) and abs(j1[1] - j1[0]) < 0.05
    assert np.max(np.abs(np.diff(j1))) <= 0.7 * 0.3 + 1e-6
    ps = tel["extra_policy_step"][400:]
    assert np.all(np.diff(ps) >= 0) and np.max(np.diff(ps)) == 1
    # 时长: 交还后 200 拍 = 2 s = 60 个策略步 (不被 100 Hz 播快)
    assert ps[-1] - ps[0] + 1 == 60


def test_dagger_handback_starved_at_100hz_holds_then_blends_50_ticks(tmp_path):
    run, loop, _ = make_fast_run(tmp_path, n_ticks=500, keys={100: ["t"], 300: ["b"]}, dispatch_delay=3)
    tel = _tel(run)
    src = tel["source"].tolist()
    seg = _runs(src[300:])
    assert seg[0][0] == "starved" and seg[0][1] >= 4 * 3  # 分发延迟按 poll 计, poll 只在步拍上 (≥4 步 ≈ 13 拍)
    first_policy = 300 + src[300:].index("policy")
    assert src[300:first_policy].count("blend") == 50  # 混合按控制拍计 (= blend_s), 饥饿拍不推进权重
    assert set(src[300:first_policy]) == {"starved", "blend"}
    k = seg[0][1]
    np.testing.assert_allclose(tel["safe_q"][300:300 + k], np.tile(tel["safe_q"][299], (k, 1)), atol=1e-12)
    assert [e["kind"] for e in _events(run)].count("handback_waiting") == 1


def test_operator_hold_resume_at_100hz_restarts_step_clock(tmp_path):
    run, loop, client = make_fast_run(tmp_path, n_ticks=120, keys={30: ["h"], 60: ["g"]})
    tel = _tel(run)
    mode = tel["safety_mode"]
    assert set(mode[30:60]) == {"HOLD"} and set(mode[60:]) == {"RUNNING"}
    np.testing.assert_allclose(tel["safe_q"][30:60], np.tile(tel["safe_q"][29], (30, 1)), atol=1e-12)
    assert np.isnan(tel["extra_policy_step"][30:60]).all()
    assert int(tel["extra_policy_step"][60]) in [r.tick for r in client.requests]  # resume 当拍 = 步拍, 重新请求
    assert tel["chunk_index"][60] == 0


# =========================================================================== shaper 换算
def test_shapers_per_step_quantities_scaled_only_when_decoupled():
    sh = ["policy.shapers=[gripper_latch,hover_force_close,intervention_bias]"]
    old = {s.name: s for s in (create_shaper(n, load_profile("bench_ref", sh)) for n in
                               ("gripper_latch", "hover_force_close", "intervention_bias"))}
    new = {s.name: s for s in (create_shaper(n, load_profile(FAST, sh)) for n in
                               ("gripper_latch", "hover_force_close", "intervention_bias"))}
    assert old["gripper_latch"].trigger_frames == 3 and new["gripper_latch"].trigger_frames == 10
    assert old["gripper_latch"].hold_frames == 90 and new["gripper_latch"].hold_frames == 300  # 3 s
    h0, h1 = old["hover_force_close"], new["hover_force_close"]
    assert h0.still_rad == pytest.approx(2 * DEG) and h1.still_rad == pytest.approx(0.6 * DEG)
    assert h0.descend_ramp_rad == pytest.approx(1.5 * DEG) and h1.descend_ramp_rad == pytest.approx(0.45 * DEG)
    assert (h0.blocked_ticks, h1.blocked_ticks) == (15, 50)
    assert (h0.trigger_frames, h1.trigger_frames) == (60, 200)  # 2 s
    b0, b1 = old["intervention_bias"], new["intervention_bias"]
    assert b0.ramp_rad == pytest.approx(3 * DEG) and b1.ramp_rad == pytest.approx(0.9 * DEG)
    # 同一角速度: 偏置 5° 到位用时 30 Hz 2 拍 (67 ms) / 100 Hz 6 拍 (60 ms)
    assert math.ceil(5 / 3) / 30 == pytest.approx(math.ceil(5 / 0.9) / 100, abs=0.01)


# =========================================================================== 录像闸门 + 导出重采样
def test_video_recorded_on_action_hz_grid_and_default_every_tick(tmp_path):
    run, _, _ = make_fast_run(tmp_path / "a", n_ticks=100, video=True)
    tel, vt = _tel(run), np.load(run / "video_ticks.npy")
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["n_video_frames"] == len(vt) == 30
    nxt, want = None, []
    for i, t in enumerate(tel["t"].tolist()):
        due, nxt = grid_due(nxt, t, 1 / 30)
        if due:
            want.append(int(tel["tick"][i]))
    assert vt.tolist() == want


def test_resample_rows_on_every_tick_video_picks_grid_ticks():
    from realstack.flywheel.export import resample_rows
    t = np.arange(300) * 0.01
    rows = resample_rows(t, np.arange(300), 30.0)
    assert len(rows) == 90 and rows[:4].tolist() == [0, 4, 7, 10]
    fot = np.arange(300)
    fot[4] = -1  # 网格拍缺帧 -> 取下一个带帧的拍 (5), 网格不因此漂移
    assert resample_rows(t, fot, 30.0)[:4].tolist() == [0, 5, 7, 10]
    t2 = t.copy()
    t2[50:] += 0.3  # 卡顿 300 ms: 不补拍, 从卡顿后首拍重起算
    r2 = resample_rows(t2, np.arange(300), 30.0)
    d = np.diff(t2[r2])
    assert np.all(d >= 0.03 - 1e-9) and np.sum(d > 0.1) == 1  # 卡顿处一个长间隔, 之后不连发


@pytest.fixture(scope="module")
def fast_video_run(tmp_path_factory):
    from realstack.tests.test_export import _frames
    run, _, _ = make_fast_run(tmp_path_factory.mktemp("fast"), n_ticks=600, keys={150: ["t"], 400: ["b"]},
                              video=True, cam_frames=_frames())
    return run


def test_export_resamples_to_action_hz_teleop_commanded(fast_video_run, tmp_path):
    pytest.importorskip("lerobot")
    import pandas as pd

    from realstack.flywheel.export import export_runs
    from realstack.tests.test_export import TASK, _lerobot_parquet
    run = fast_video_run
    tel, vt = _tel(run), np.load(run / "video_ticks.npy")
    out = tmp_path / "ds"
    man = json.loads(export_runs([run], out, "lerobot16", "commanded_t", "teleop", TASK,
                                 cam_h=48, cam_w=64).read_text(encoding="utf-8"))
    assert man["params"]["fps"] == 30
    rs = man["inputs"][0]["video"]["resample"]
    assert (rs["control_hz"], rs["action_hz"], rs["n_ticks_raw"], rs["n_rows"]) == (100, 30, 600, len(vt))
    side = pd.read_parquet(out / "realstack_sidecar.parquet")
    ticks = side["tick"].to_numpy()
    teleop_frame_ticks = [t for t in vt.tolist() if tel["source"][t] == "teleop"]
    assert ticks.tolist() == teleop_frame_ticks  # 帧 = 接管段内录了帧的拍 (30 fps 网格)
    assert len(ticks) == 60 and np.all(np.diff(tel["t"][ticks]) == pytest.approx(1 / 30, abs=0.0101))
    act = np.stack(_lerobot_parquet(out)["action"].to_numpy())
    np.testing.assert_allclose(act[:, :7], np.degrees(tel["safe_q"][ticks]), atol=1e-4)
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["fps"] == 30


def test_export_resampled_follower_t1_label_is_next_row_and_images_match_tick(fast_video_run, tmp_path):
    pytest.importorskip("lerobot")
    import cv2
    import pandas as pd

    from realstack.flywheel.export import export_runs
    from realstack.tests.test_export import TASK, _decode_img, _expected_code, _lerobot_parquet
    run = fast_video_run
    tel, vt = _tel(run), np.load(run / "video_ticks.npy")
    out = tmp_path / "ds_all"
    export_runs([run], out, "lerobot16", "follower_t1", "all", TASK, cam_h=48, cam_w=64)
    side = pd.read_parquet(out / "realstack_sidecar.parquet")
    ticks = side["tick"].to_numpy()
    assert ticks.tolist() == vt.tolist()[:-1]  # 整条 run 的每个录帧拍, 末行无下一行 -> 丢
    act = np.stack(_lerobot_parquet(out)["action"].to_numpy())
    np.testing.assert_allclose(act[:, :7], np.degrees(tel["state_q"][vt[1:]]), atol=1e-4)  # 下一个 30 fps 行
    raw = tmp_path / "raw"
    export_runs([run], raw, "agilex_raw8", "commanded_t", "teleop", TASK, cam_h=48, cam_w=64)
    jpgs = sorted((raw / "episode_0" / "camera" / "color" / "cam_high").glob("*.jpg"), key=lambda f: float(f.stem))
    teleop_frame_ticks = [t for t in vt.tolist() if tel["source"][t] == "teleop"]
    assert [_decode_img(cv2.imread(str(f))) for f in jpgs] == [_expected_code(tel, t) for t in teleop_frame_ticks]


def test_export_default_run_is_not_resampled(tmp_path):
    from realstack.flywheel.export import load_run_input
    from realstack.tests.test_collect_app import make_dagger_run
    run, _, _ = make_dagger_run(tmp_path, n_ticks=40, video=True)
    ri = load_run_input(run, "commanded_t")
    assert ri.fps == 30 and "resample" not in ri.video and ri.n_ticks == 40
    tel = _tel(run)
    assert not [k for k in tel if k.startswith("extra_policy")]


def test_align_hint_printed_once_per_second_only_in_hold(tmp_path, capsys):
    """2026-11-11: HOLD 中每秒打印主从对齐提示 (DAgger 接管前看着数摆主臂); RUNNING / 接管后不打。"""
    run, loop, _ = make_fast_run(tmp_path, n_ticks=500, keys={30: ["h"], 260: ["g"], 300: ["t"]},
                                 overrides=["teleop.align_tol_deg=360"])
    out = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[对齐 主-从]")]
    assert 2 <= len(out) <= 4, out            # HOLD 2.3 s @ 1 Hz
    assert "j1" in out[0] and "j7" in out[0] and "夹爪" in out[0]
    tel = _tel(run)
    assert "teleop" in set(tel["source"].tolist())   # 提示不影响后续接管

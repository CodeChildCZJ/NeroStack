"""融合执行器 (BlendExecutor) 测试: 延迟对齐 (丢过期步) + 交接处线性加权 + 夹爪不混合 + 不外推。

对标: LeRobot async_inference 的动作队列聚合 (按 timestep 跳过已执行步, 重叠部分 aggregate_fn 加权);
      VLA-RAIL 的延迟补偿索引。
差异: 测试在执行器层用一个与 PolicySource 同序的小驱动 (收块 -> 请求 -> 预取 -> 取步) 精确控制到达拍,
      再在循环层 (回放 ref npz / 线程分发) 验证不进 FAULT。
"""
from __future__ import annotations

import numpy as np
import pytest

from realstack.apps.replay import build_replay_loop, legacy_parity_overrides
from realstack.apps.run import assemble_loop, build_dispatcher, build_executor
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.core.errors import PolicyError
from realstack.core.types import ActionChunk, Source
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.hw.replay.legacy_npz import load_legacy_traj
from realstack.policy.dispatch import SyncDispatcher, ThreadDispatcher
from realstack.policy.executors.blend import BlendExecutor
from realstack.policy.executors.prefetch import PrefetchExecutor
from realstack.policy.executors.timeline import align_chunk
from realstack.policy.fake_client import FakePolicyClient
from realstack.tests.test_dispatch_prefetch import DT, ScriptedClient, SettlingClock, SpyThreadDispatcher, _Logger
from realstack.tests.test_parity_e2e import REF_TRAJS_PASSING_LEGACY, legacy_expected

G = 7  # 模型空间夹爪维


def _chunk(cid, actions, request_tick, arrive_tick):
    """PolicySource 的约定: start_tick = 到达拍 (执行器在 submit 里按 request_tick 重新对齐)。"""
    return ActionChunk(chunk_id=cid, actions=np.asarray(actions, np.float32), request_tick=request_tick,
                       start_tick=arrive_tick, t_request=request_tick * DT, t_response=arrive_tick * DT)


def _const(v, H, D=8):
    return np.full((H, D), v, np.float32)


def _lat(table, default=50):
    return lambda c: table.get(c, default)


def _drive(ex, n_ticks, make, latency, serve_prefetch=True):
    """与 PolicySource.next_target 同序: ① 到期块 submit ② wants_request ③ wants_prefetch ④ step_for。

    make(cid, request_tick) -> (H, D) 动作; latency(cid) -> 拍数 (0 = 同拍到达, 在 step_for 之前)。
    单请求在途 (= 线程分发器)。返回 (每拍 ExecutedStep|None, 请求 tick 列表)。"""
    inflight = None  # (cid, request_tick, due_tick)
    cid, out, reqs = 0, [], []

    def deliver(t):
        nonlocal inflight
        if inflight is not None and inflight[2] <= t:
            c, r, _ = inflight
            ex.submit(_chunk(c, make(c, r), r, t))
            inflight = None

    for t in range(n_ticks):
        deliver(t)
        want = ex.wants_request(t) or (serve_prefetch and getattr(ex, "wants_prefetch", lambda _t: False)(t))
        if inflight is None and want:
            inflight = (cid, t, t + latency(cid))
            reqs.append(t)
            cid += 1
            deliver(t)
        out.append(ex.step_for(t))
    return out, reqs


# ---------------------------------------------------------------- 对齐 helper (Task 5 RTC 复用)
def test_align_chunk_start_is_request_tick_and_stale_count():
    c = _chunk(0, _const(0.0, 8), request_tick=10, arrive_tick=13)
    a, stale = align_chunk(c, request_tick=10, now_tick=13)
    assert (a.start_tick, stale) == (10, 3) and a.request_tick == 10 and a.chunk_id == 0
    np.testing.assert_array_equal(a.actions, c.actions)
    # held_ticks: 期间有 2 拍没执行任何步 (饥饿 HOLD) -> 只算 1 步过期, 起点后移 2 拍
    a2, stale2 = align_chunk(c, request_tick=10, now_tick=13, held_ticks=2)
    assert (a2.start_tick, stale2) == (12, 1)
    assert align_chunk(c, 10, 13, held_ticks=99)[1] == 0
    # Task 5: 未来锚点不再报错 = 一步都不过期, 块从锚点开始
    a3, stale3 = align_chunk(c, request_tick=14, now_tick=13)
    assert (a3.start_tick, stale3) == (14, 0)
    with pytest.raises(PolicyError):
        align_chunk(c, 10, 13, held_ticks=-1)


# ---------------------------------------------------------------- 权重精确值
def test_blend_const0_to_const1_exact_linear_weights():
    H, n = 8, 4
    ex = BlendExecutor(H, lead=6, blend_steps=n)
    vals = {0: 0.0, 1: 1.0}
    out, reqs = _drive(ex, 13, lambda c, r: _const(vals.get(c, 1.0), H), _lat({0: 0, 1: 3}))
    # 预取在 index 1 那拍 (i+1 >= H-lead) 发出, 延迟 3 拍 -> tick 4 到达, 从 index 3 开始用
    assert reqs[:2] == [0, 1]
    assert [s.index for s in out[:4]] == [0, 1, 2, 3] and all(s.chunk_id == 0 for s in out[:4])
    assert (out[4].chunk_id, out[4].index) == (1, 3)
    joints = np.array([s.action[0] for s in out[:9]])
    want = np.array([0, 0, 0, 0, 1 / 5, 2 / 5, 3 / 5, 4 / 5, 1.0], np.float32)
    np.testing.assert_allclose(joints, want, rtol=0, atol=1e-6)
    for s in out[:9]:
        assert np.all(s.action[:G] == s.action[0])  # 所有关节维同一权重
    # 夹爪默认直接取新块 (二指夹爪开/合两态, 不产生"半开")
    np.testing.assert_array_equal([s.action[G] for s in out[:9]], [0, 0, 0, 0, 1, 1, 1, 1, 1])


def test_blend_only_while_old_chunk_still_has_steps():
    """旧块在融合窗口里用完 -> 之后直接用新块 (不外推旧块)。"""
    H, n = 8, 4
    ex = BlendExecutor(H, lead=6, blend_steps=n)
    out, _ = _drive(ex, 12, lambda c, r: _const(float(c), H), _lat({0: 0, 1: 5}))
    assert (out[6].chunk_id, out[6].index) == (1, 5)  # tick 1 请求, tick 6 到达
    # tick 6,7 旧块 index 6,7 还在 -> 混合; tick 8 (窗口第 3 拍) 旧块已用完 -> 直接 1
    np.testing.assert_allclose([s.action[0] for s in out[6:9]], [0.2, 0.4, 1.0], atol=1e-6)
    assert out[9] is None  # 块 1 (请求于 tick 1) 在 tick 9 用完, 块 2 未到: 不外推


def test_overlapping_handoffs_blend_recursively_continuous():
    """新块在上一个交接窗口内到达: 旧侧 = 执行器本来要输出的值 (含进行中的融合), 不跳变。"""
    H, n = 10, 4
    ex = BlendExecutor(H, lead=6, blend_steps=n)
    out, reqs = _drive(ex, 13, lambda c, r: _const(float(c), H), _lat({0: 0, 1: 3, 2: 2}))
    # 块 1 在 tick 3 (index 3+1 >= H-lead) 请求, tick 6 到达 (index 3) 时又满足预取条件 -> 立刻请求块 2, tick 8 到达
    assert reqs[:3] == [0, 3, 6]
    got = [s.action[0] for s in out[6:13]]
    want = [0.2, 0.4, 0.2 * 2 + 0.8 * 0.6, 0.4 * 2 + 0.6 * 0.8, 0.6 * 2 + 0.4 * 1, 0.8 * 2 + 0.2 * 1, 2.0]
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert max(np.diff([s.action[0] for s in out[:13]])) <= 0.5  # 无跳变 (硬切会一步跳 1)


def test_blend_gripper_true_blends_gripper_dim():
    H = 8
    ex = BlendExecutor(H, lead=6, blend_steps=4, blend_gripper=True)
    out, _ = _drive(ex, 9, lambda c, r: _const(float(c), H), _lat({0: 0, 1: 3}))
    np.testing.assert_allclose([s.action[G] for s in out[4:9]], [0.2, 0.4, 0.6, 0.8, 1.0], atol=1e-6)


# ---------------------------------------------------------------- 过期步丢弃
def test_stale_steps_discarded_new_chunk_starts_at_latency_index():
    H = 8
    ex = BlendExecutor(H, lead=6, blend_steps=0)
    ramp = lambda c, r: (np.arange(H * 8, dtype=np.float32).reshape(H, 8) + 100 * c)  # noqa: E731
    out, _ = _drive(ex, 6, ramp, _lat({0: 0, 1: 3}))
    s = out[4]
    assert (s.chunk_id, s.index, s.tick) == (1, 3, 4)
    np.testing.assert_array_equal(s.action, ramp(1, 1)[3])
    np.testing.assert_array_equal(out[5].action, ramp(1, 1)[4])


def test_starved_ticks_are_not_counted_stale():
    """旧块用完后等了几拍 (饥饿 HOLD, 一步没执行): 只丢掉旧块真正执行过的那几步 (= LeRobot 按已执行 timestep 跳过)。"""
    H = 8
    ex = BlendExecutor(H, lead=6, blend_steps=0)
    ex.submit(_chunk(0, _const(0.0, H), 0, 0))
    for t in range(8):
        assert ex.step_for(t).chunk_id == 0
    assert ex.step_for(8) is None and ex.wants_request(8)  # 用完, 新块未到 -> None (源判饥饿/故障), 不外推
    ex.submit(_chunk(1, np.arange(H * 8, dtype=np.float32).reshape(H, 8), request_tick=1, arrive_tick=12))
    s = ex.step_for(12)
    assert (s.chunk_id, s.index) == (1, 7)  # 过期 = tick 1..7 旧块执行过的 7 步, 不是 12-1=11 (那就整块作废了)


def test_cold_start_chunk_used_from_index0_even_after_long_jit():
    ex = BlendExecutor(8, lead=6, blend_steps=4)
    assert ex.wants_request(0) and not ex.wants_prefetch(0)
    ex.submit(_chunk(0, _const(3.0, 8), request_tick=0, arrive_tick=630))  # 首推 21 s JIT, 期间臂一直 HOLD
    s = ex.step_for(630)
    assert (s.index, float(s.action[0])) == (0, 3.0)


def test_chunk_stale_by_whole_horizon_gives_none_and_requests_again():
    H = 8
    ex = BlendExecutor(H, lead=7, blend_steps=4)
    ex.submit(_chunk(0, _const(0.0, H), 0, 0))
    assert ex.step_for(0) is not None and ex.wants_prefetch(0)  # lead=H-1: index 0 就预取
    ex.submit(_chunk(1, _const(1.0, H), request_tick=0, arrive_tick=1))  # 1 拍延迟 -> index 1
    assert ex.step_for(1).index == 1
    # 请求于块 1 的起点 tick 0, 块 1 一直执行到 tick 7 用完: 块 2 的 H 步全部过期
    ex.submit(_chunk(2, _const(2.0, H), request_tick=0, arrive_tick=10))
    assert ex.step_for(10) is None and ex.wants_request(10)


def test_short_chunk_rejected_and_reset_clears():
    ex = BlendExecutor(8)
    with pytest.raises(PolicyError):
        ex.submit(_chunk(0, _const(0.0, 7), 0, 0))
    ex.submit(_chunk(0, _const(0.0, 8), 0, 0))
    assert ex.step_for(0) is not None
    ex.reset()
    assert ex.step_for(1) is None and ex.wants_request(1)


def test_params_validated_and_lead_clamped_like_prefetch():
    assert BlendExecutor(8, lead=0).lead == 1 and BlendExecutor(8, lead=20).lead == 7
    for bad in (dict(horizon=1), dict(horizon=8, blend_steps=-1)):
        with pytest.raises(PolicyError):
            BlendExecutor(**bad)


# ---------------------------------------------------------------- blend_steps=0 = 对齐 + 硬切
def _aligned_hard_cut_reference(H, n_ticks, make, latency):
    """独立参照: 最新到达块按 (请求拍 + 饥饿拍) 对齐取步, 无混合。"""
    inflight, cur, cid, out = None, None, 0, []  # cur = (cid, actions, start)
    for t in range(n_ticks):
        def deliver():
            nonlocal inflight, cur
            if inflight is not None and inflight[2] <= t:
                c, r, _ = inflight
                exhaust = r if cur is None else cur[2] + H
                held = t - min(t, max(exhaust, r))
                cur, inflight = (c, make(c, r), r + held), None
        deliver()
        i = None if cur is None else t - cur[2]
        if inflight is None and (cur is None or i >= H or i + 1 >= H - min(max(6, 1), H - 1)):
            inflight = (cid, t, t + latency(cid))
            cid += 1
            deliver()
        i = None if cur is None else t - cur[2]
        out.append(None if cur is None or not 0 <= i < H else (cur[0], i, cur[1][i]))
    return out


@pytest.mark.parametrize("seed", range(5))
def test_blend_steps_zero_equals_aligned_hard_cut(seed):
    H = 8
    rng = np.random.default_rng(seed)
    lats = rng.integers(0, 12, size=200).tolist()  # 含 0 / 当前块内 / 超出块尾 (饥饿) / 整块过期
    make = lambda c, r: (rng_tab[c]).astype(np.float32)  # noqa: E731
    rng_tab = [rng.normal(size=(H, 8)) for _ in range(200)]
    got, _ = _drive(BlendExecutor(H, lead=6, blend_steps=0), 150, make, lambda c: lats[c])
    ref = _aligned_hard_cut_reference(H, 150, make, lambda c: lats[c])
    assert [None if s is None else (s.chunk_id, s.index) for s in got] == [None if r is None else r[:2] for r in ref]
    for s, r in zip(got, ref):
        if s is not None:
            np.testing.assert_array_equal(s.action, r[2].astype(np.float32))


def test_zero_latency_blend0_equals_prefetch_when_handoff_is_at_chunk_end():
    """零延迟且只在块用完时请求 (无提前预取): 对齐无过期步、无融合 -> 与 PrefetchExecutor 逐拍完全相同。"""
    H = 8
    make = lambda c, r: np.arange(H * 8, dtype=np.float32).reshape(H, 8) + 100 * c  # noqa: E731
    a, ra = _drive(BlendExecutor(H, lead=6, blend_steps=0), 40, make, lambda c: 0, serve_prefetch=False)
    b, rb = _drive(PrefetchExecutor(H, lead=6), 40, make, lambda c: 0, serve_prefetch=False)
    assert ra == rb == list(range(0, 40, H))
    assert [(s.chunk_id, s.index, s.tick) for s in a] == [(s.chunk_id, s.index, s.tick) for s in b]
    np.testing.assert_array_equal(np.stack([s.action for s in a]), np.stack([s.action for s in b]))


def test_zero_latency_prefetch_executes_stale_steps_blend_does_not():
    """有提前预取时两者按设计不同: 世界一致的假模型 (块 = f[r:r+H]) 下, 对齐执行器每拍恰好输出 f[t];
    PrefetchExecutor 把提前 lead+1 拍请求的块从 index 0 起用 -> 输出 f[t-(lead+1)] (过期步)。"""
    H, lead = 8, 3
    f = np.arange(200 * 8, dtype=np.float32).reshape(200, 8)
    make = lambda c, r: f[r:r + H]  # noqa: E731
    a, _ = _drive(BlendExecutor(H, lead=lead, blend_steps=0), 40, make, lambda c: 0)
    b, _ = _drive(PrefetchExecutor(H, lead=lead), 40, make, lambda c: 0)
    np.testing.assert_array_equal(np.stack([s.action for s in a]), f[:40])
    lag = [s.tick - int(s.action[0]) // 8 for s in b]
    assert set(lag[H:]) == {lead + 1} and set(lag[:H]) == {0}
    # blend_steps>0 时世界一致 -> 混合的是同一值, 输出仍 = f[t] (延迟对齐正确的强检查)
    c, _ = _drive(BlendExecutor(H, lead=lead, blend_steps=4), 40, make, lambda k: k % 4)
    np.testing.assert_allclose(np.stack([s.action for s in c]), f[:40], atol=1e-3)


# ---------------------------------------------------------------- 循环级
def _consistent_world_client(tr, H):
    raw = np.asarray(tr.raw_deg_mm, np.float32)
    pad = np.vstack([raw, np.repeat(raw[-1:], H, 0)])
    return FakePolicyClient(lambda req: pad[req.tick:req.tick + H])


@pytest.mark.skipif(not REF_TRAJS_PASSING_LEGACY, reason="no qualifying 08-13 traj npz (set REALSTACK_TRAJ_DIR)")
@pytest.mark.parametrize("npz", REF_TRAJS_PASSING_LEGACY[:6], ids=[p.stem for p in REF_TRAJS_PASSING_LEGACY[:6]])
def test_replay_ref_npz_with_blend_executor_no_fault(npz, tmp_path):
    """回放 ref npz, 执行器 = blend (预取每次晚 1 拍到达 -> 每块都走对齐 + 融合): 全程 RUNNING 不进 FAULT;
    假模型世界一致 (块 = raw[r:r+H]) -> 对齐正确时下发与旧 SafetyFilter 对 raw 的输出逐帧一致。"""
    tr = load_legacy_traj(npz)
    prof = load_profile("bench_ref", ["policy.executor=blend", *legacy_parity_overrides()])  # 与旧 SafetyFilter 比
    H = prof.control.horizon
    client = _consistent_world_client(tr, H)
    loop = build_replay_loop(tr, client, profile=prof, root=tmp_path)
    src = loop.parts.arbiter.sources[Source.POLICY]
    assert isinstance(src.executor, BlendExecutor)
    src.dispatcher.close()
    src.dispatcher = SyncDispatcher(client)  # 确定性: 冷启动同拍, 预取下一拍到达 (= 1 拍延迟)
    status = loop.run(max_steps=len(tr.t) - 1)
    assert status == "ok"
    assert loop.parts.safety_state.mode.value == "RUNNING"
    tel = np.load(loop.record.dir / "telemetry.npz")
    assert set(tel["source"].tolist()) == {"policy"}
    assert set(tel["safety_mode"].tolist()) == {"RUNNING"}
    assert len(client.requests) > len(tr.t) // H  # 确实在不断预取 + 交接
    sent = np.array([c[1] for c in loop.parts.hub.arm.commands if c[0] == "move_j"])
    want = legacy_expected(tr)[: len(sent), :7]
    np.testing.assert_allclose(np.rad2deg(sent), want, atol=1e-3)


def test_loop_blend_on_thread_dispatcher_no_fault():
    """真线程分发 + 假时间脚本延迟: 冷启动饥饿后全程 policy, 无 fault / policy_error / safety_mode。"""
    clock = SettlingClock()
    prof = load_profile("bench_ref", ["policy.executor=blend"])
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    chunk = np.zeros((8, 8), np.float32)
    chunk[:, 7] = 40.0
    rec = _Logger()
    client = ScriptedClient([chunk], [0.5] + [k * DT for k in (2, 3, 1, 4, 2, 5, 2, 3)] * 10, clock)
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock, record=rec,
                         probe=False)
    src = loop.parts.arbiter.sources[Source.POLICY]
    assert isinstance(src.executor, BlendExecutor)
    src.dispatcher.close()
    src.dispatcher = SpyThreadDispatcher(client, clock, timeout_s=2.0)
    client.t0 = clock.now()
    clock.disp, clock.client = src.dispatcher, client
    try:
        assert loop.run(max_steps=80) == "ok"
    finally:
        client.abort()
        src.close()
    n0 = int(round(0.5 / DT))
    assert [r.source for r in rec.ticks[:n0]] == ["starved"] * n0
    assert set(r.source for r in rec.ticks[n0:]) <= {"policy", "starved"}
    assert not [e for e in rec.events if e.kind in ("fault", "policy_error", "safety_mode")]
    assert len(client.requests) >= 10
    assert len([c for c in arm.commands if c[0] == "move_j"]) == 80


# ---------------------------------------------------------------- 配置 / 组装 (默认关)
def test_run_builds_blend_executor_via_set_and_profiles_stay_sync():
    p = load_profile("bench_ref", ["policy.executor=blend", "policy.executor_params.blend_steps=2",
                                   "policy.executor_params.blend_lead=5",
                                   "policy.executor_params.blend_gripper=true"])
    ex = build_executor(p)
    assert isinstance(ex, BlendExecutor)
    assert (ex.horizon, ex.lead, ex.blend_steps, ex.blend_gripper) == (8, 5, 2, True)
    d = build_dispatcher(p, FakePolicyClient([_const(0.0, 8)]), FakeClock())
    try:
        assert isinstance(d, ThreadDispatcher)
    finally:
        d.close()
    q = load_profile("bench_ref", ["policy.executor=blend"])
    assert (build_executor(q).blend_steps, build_executor(q).blend_gripper) == (4, False)
    for name in ("ref", "bench_ref", "bench_pi05", "bench_pi0", "bench_oft", "bench_n15", "bench_n17",
                 "bench_smolvla", "bench_act"):
        assert load_profile(name).policy.executor == "sync", name


def test_blend_uses_own_lead_default_p2r4():
    """P2-R4: blend 不复用 prefetch_lead (6), 用 blend_lead (默认 3)。"""
    from realstack.config.schema import ExecutorCfg
    ep = ExecutorCfg()
    assert ep.blend_lead == 3 and ep.prefetch_lead == 6
    import inspect
    import realstack.apps.run as run
    assert "lead=ep.blend_lead" in inspect.getsource(run)

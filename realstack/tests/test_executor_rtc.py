"""RTC 执行器桩 (RtcExecutor) 测试: 请求带承诺前缀 + 延迟估计 + 新块前缀一致性校验 + 契约声明检查。

对标: Black et al. 2025 "Real-Time Execution of Action Chunking Flow Policies" (RTC): 推理期间要执行的 d 步冻结为
      前缀, 新块前 d 步由 server inpainting 复现前缀, 从 index d 接着执行。
差异: 真正的 inpainting 在 server (Plan 外); 这里用回声假 server (FakePolicyClient(callable): 返回 前缀 + 新动作)
      验证客户端协议与时间轴; 不回声的坏 server 验证 rtc_prefix_mismatch 路径 (Review Focus 5)。执行器层用与
      PolicySource 同序的小驱动 (按拍脚本延迟, 确定性); 再在来源层 / 循环层用真线程分发 + FakeClock 脚本延迟。
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from realstack.apps.run import assemble_loop, build_dispatcher, build_executor
from realstack.config.loader import PROFILE_DIR, load_profile
from realstack.core.clock import FakeClock
from realstack.core.errors import ContractError, PolicyError
from realstack.core.events import ListSink
from realstack.core.types import ActionChunk, InferRequest, Source
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.perception.contracts.agilex_b8 import AgilexB8Contract
from realstack.perception.contracts.base import contract_registry
from realstack.policy.dispatch import ThreadDispatcher
from realstack.policy.executors.rtc import RTC_CONDITIONING, RtcExecutor
from realstack.policy.executors.timeline import align_chunk
from realstack.policy.fake_client import FakePolicyClient
from realstack.policy.sources import PolicySource
from realstack.tests.test_dispatch_prefetch import (DT, ScriptedClient, SettlingClock, SpyThreadDispatcher, StubContract,
                                                    _Logger, _settle)

H, D = 8, 8
STEP = 0.01  # 回声 server 新动作每步增量 (连续性判据)
BAD = 999.0  # 坏 server 前缀区的标记值 (绝不能被发出)


# ---------------------------------------------------------------- 假 server
def _echo_fn(step=STEP):
    """回声 server: 返回 committed_prefix + 从前缀末值起每步 +step 的新动作 (冷启动从 0 起)。"""
    def fn(req: InferRequest) -> np.ndarray:
        p = np.asarray(req.conditioning["committed_prefix"], np.float32).reshape(-1, D)
        base = p[-1] if len(p) else np.zeros(D, np.float32)
        new = base[None, :] + step * np.arange(1, H - len(p) + 1, dtype=np.float32)[:, None]
        return np.concatenate([p, new]).astype(np.float32)
    return fn


def _bad_fn(req: InferRequest) -> np.ndarray:
    """坏 server: 忽略前缀; 前缀区全填 BAD, 其后是 100 + 递增。"""
    k = int(req.conditioning["delay_steps"])
    out = np.full((H, D), 100.0, np.float32) + STEP * np.arange(H, dtype=np.float32)[:, None]
    out[:k] = BAD
    return out


def _drive(ex, n_ticks, client, latency):
    """与 PolicySource.next_target 同序: ① 到期块 submit ② wants_request ③ wants_prefetch ④ step_for。

    请求时取 ex.conditioning_for(t) 放进 InferRequest (= PolicySource._submit); client.infer 立即算出结果,
    latency(i) 拍后交付 (单请求在途)。返回 (每拍 ExecutedStep|None, [(req, arrive_tick)])。"""
    inflight = None  # (cid, req, out, due)
    cid, out, reqs = 0, [], []

    def deliver(t):
        nonlocal inflight
        if inflight is not None and inflight[3] <= t:
            c, req, actions, _ = inflight
            ex.submit(ActionChunk(chunk_id=c, actions=actions, request_tick=req.tick, start_tick=t,
                                  t_request=req.tick * DT, t_response=t * DT))
            reqs.append((req, t))
            inflight = None

    for t in range(n_ticks):
        deliver(t)
        if inflight is None and (ex.wants_request(t) or ex.wants_prefetch(t)):
            req = InferRequest(obs={}, tick=t, conditioning=ex.conditioning_for(t))
            ex.on_submitted(req)  # = PolicySource: 提交成功后才记承诺
            inflight = (cid, req, client.infer(req), t + latency(cid))
            cid += 1
            deliver(t)
        out.append(ex.step_for(t))
    return out, reqs


def _actions_by_tick(out):
    return {s.tick: s.action for s in out if s is not None}


# ---------------------------------------------------------------- timeline.align_chunk: anchor_tick 改名 + 未来锚点
def test_align_chunk_anchor_tick_rename_backward_compatible_and_future_anchor():
    c = ActionChunk(chunk_id=0, actions=np.zeros((H, D), np.float32), request_tick=10, start_tick=13,
                    t_request=0.0, t_response=0.1)
    assert align_chunk(c, anchor_tick=10, now_tick=13)[1] == 3
    assert align_chunk(c, 10, 13)[1] == 3                      # 位置参数不变
    a, s = align_chunk(c, request_tick=10, now_tick=13)        # 旧关键字名仍可用
    assert (a.start_tick, s) == (10, 3)
    with pytest.raises(PolicyError):                           # 新旧名同时给且不一致
        align_chunk(c, anchor_tick=9, now_tick=13, request_tick=10)
    # 未来锚点: 块从 anchor 才开始, 一步都不过期
    a, s = align_chunk(c, anchor_tick=20, now_tick=13)
    assert (a.start_tick, s) == (20, 0)
    a, s = align_chunk(c, anchor_tick=20, now_tick=13, held_ticks=5)
    assert (a.start_tick, s) == (20, 0)


# ---------------------------------------------------------------- 请求内容
def test_conditioning_keys_shape_and_prefix_is_next_d_steps_of_current_chunk():
    ex = RtcExecutor(H, lead=4, delay_steps=3)
    chunk = np.arange(H * D, dtype=np.float32).reshape(H, D)
    assert ex.wants_request(0)
    cond0 = ex.conditioning_for(0)  # 冷启动: 没有当前块 -> 空前缀, delay_steps=0
    assert set(cond0) == set(RTC_CONDITIONING)
    assert cond0["committed_prefix"].shape[0] == 0 and cond0["delay_steps"] == 0
    assert cond0["execution_horizon"] == H
    ex.submit(ActionChunk(0, chunk, 0, 0, 0.0, 0.0))
    # i+1 >= H - lead = 4 -> 第一次在 index 3 触发
    assert [ex.wants_prefetch(t) for t in range(8)] == [False, False, False, True, True, True, True, True]
    cond = ex.conditioning_for(3)
    p = cond["committed_prefix"]
    assert p.dtype == np.float32 and p.shape == (3, D)
    np.testing.assert_array_equal(p, chunk[3:6])  # 请求拍 (含本拍) 起推理期间要执行的 d 步
    assert cond["delay_steps"] == 3 and cond["execution_horizon"] == H
    p[:] = -1  # 返回的是拷贝, 改它不影响执行器
    assert ex.step_for(3).action[0] == chunk[3, 0]


def test_commit_recorded_only_after_successful_submit():
    """conditioning_for 无副作用: 没有 on_submitted (提交失败) 的请求不记承诺, 其后到达的块不做前缀校验。"""
    ex = RtcExecutor(H, lead=4, delay_steps=3)
    sink = ListSink()
    ex.sink = sink
    ex.submit(ActionChunk(0, np.zeros((H, D), np.float32), 0, 0, 0.0, 0.0))
    ex.conditioning_for(3)  # 提交失败: 不调 on_submitted
    ex.submit(ActionChunk(1, np.full((H, D), BAD, np.float32), 3, 6, 0.1, 0.2))
    assert not sink.events
    ex.on_submitted(InferRequest(obs={}, tick=6, conditioning=ex.conditioning_for(6)))
    ex.submit(ActionChunk(2, np.full((H, D), 5.0, np.float32), 6, 8, 0.2, 0.3))
    assert [e.kind for e in sink.events] == ["rtc_prefix_mismatch"]


class _FailOnceContract:
    name = "fail_once"
    supported_conditioning = frozenset(RTC_CONDITIONING)

    def __init__(self):
        self.calls = 0

    def encode(self, snap, prompt, conditioning):
        self.calls += 1
        if self.calls == 2:
            raise ContractError("encode boom")
        return {"tick": snap.tick}

    def decode(self, actions):
        return StubContract().decode(actions)


def test_policy_source_encode_failure_does_not_record_commit():
    from types import SimpleNamespace
    from realstack.policy.dispatch import SyncDispatcher
    clock = FakeClock()
    sink = ListSink()
    ex = RtcExecutor(H, lead=6, delay_steps=2, sink=sink, min_delay_steps=0)
    client = FakePolicyClient(lambda req: np.zeros((H, D), np.float32))
    src = PolicySource(client, _FailOnceContract(), ex, "p", clock, sink, dispatcher=SyncDispatcher(client, clock))
    src.next_target(0, SimpleNamespace(tick=0))  # 冷启动成功
    called = []
    orig = ex.on_submitted
    ex.on_submitted = lambda req: (called.append(req.tick), orig(req))
    src.next_target(1, SimpleNamespace(tick=1))  # 预取: encode 失败
    assert called == [] and ex._commit is None
    assert [e.data["stage"] for e in sink.events if e.kind == "policy_error"] == ["infer"]


def test_prefix_truncated_when_current_chunk_runs_out_before_d():
    """d=4 但块只剩 3 步: 前缀只含真正会执行的 3 步, delay_steps=3 (之后臂停着, 不推进步号)。"""
    ex = RtcExecutor(H, lead=2, delay_steps=4)
    chunk = np.arange(H * D, dtype=np.float32).reshape(H, D)
    ex.submit(ActionChunk(0, chunk, 0, 0, 0.0, 0.0))
    assert not ex.wants_prefetch(4) and ex.wants_prefetch(5)
    cond = ex.conditioning_for(5)
    np.testing.assert_array_equal(cond["committed_prefix"], chunk[5:8])
    assert cond["delay_steps"] == 3


# ---------------------------------------------------------------- 回声 server: 连续 + 前缀 = 推理期间实际执行
@pytest.mark.parametrize("delay_steps", [None, 3])
@pytest.mark.parametrize("lat", [(2, 3, 1, 4, 2, 5, 3, 3), (3,) * 8, (1, 1, 2, 1)])
def test_echo_server_continuous_and_prefix_equals_executed(delay_steps, lat):
    ex = RtcExecutor(H, lead=4, delay_steps=delay_steps)
    sink = ListSink()
    ex.sink = sink
    client = FakePolicyClient(_echo_fn())
    out, reqs = _drive(ex, 80, client, lambda c: 0 if c == 0 else lat[c % len(lat)])
    acts = _actions_by_tick(out)
    assert len(reqs) >= 15
    ticks = sorted(acts)
    assert ticks == list(range(ticks[0], ticks[0] + len(ticks)))  # 冷启动后无空拍 (lead 足够, 不饥饿)
    seq = np.array([acts[t] for t in ticks])
    # 连续无跳变: 每拍增量恰好 STEP (前缀是旧块原样, 新动作从前缀末值接着走)
    np.testing.assert_allclose(np.diff(seq, axis=0), STEP, atol=1e-5)
    # 前缀恰好等于推理期间实际执行的动作 (每个非冷启动请求)
    for req, arrive in reqs[1:]:
        p = req.conditioning["committed_prefix"]
        executed = np.array([acts[t] for t in range(req.tick, arrive)])
        m = min(len(p), len(executed))
        assert m == min(req.conditioning["delay_steps"], arrive - req.tick)
        np.testing.assert_array_equal(executed[:m], p[:m])
    assert not [e for e in sink.events if e.kind == "rtc_prefix_mismatch"]


def test_echo_server_on_time_arrival_resumes_at_index_d():
    """到达拍 = 请求拍 + d: 新块锚在请求拍, 前 d 步 (= 前缀) 已过期, 从 index d 开始。"""
    ex = RtcExecutor(H, lead=4, delay_steps=3)
    out, reqs = _drive(ex, 30, FakePolicyClient(_echo_fn()), lambda c: 0 if c == 0 else 3)
    for req, arrive in reqs[1:]:
        assert arrive - req.tick == 3 and req.conditioning["delay_steps"] == 3
        s = out[arrive]
        assert s is not None and s.index == 3


def test_echo_server_with_starvation_counts_only_executed_steps():
    """d 估计 4 但块只剩 3 步 (前缀 3 行); 5 拍后到达: 中间 2 拍饥饿, 新块从 index 3 (= 前缀长度) 接着走。"""
    ex = RtcExecutor(H, lead=2, delay_steps=4)
    out, reqs = _drive(ex, 40, FakePolicyClient(_echo_fn()), lambda c: 0 if c == 0 else 5)
    req, arrive = reqs[1]
    assert (req.tick, arrive, req.conditioning["delay_steps"]) == (5, 10, 3)
    assert out[8] is None and out[9] is None  # 饥饿
    assert out[10].index == 3
    seq = np.array([s.action for s in out if s is not None])
    np.testing.assert_allclose(np.diff(seq, axis=0), STEP, atol=1e-5)  # 跳过饥饿拍后动作仍连续


# ---------------------------------------------------------------- 坏 server: 报 mismatch, 不一致步不发出
def test_bad_server_emits_mismatch_once_per_chunk_and_never_emits_inconsistent_steps():
    ex = RtcExecutor(H, lead=4, delay_steps=3)
    sink = ListSink()
    ex.sink = sink
    client = FakePolicyClient(lambda req: _echo_fn()(req) if req.tick == 0 else _bad_fn(req))
    out, reqs = _drive(ex, 40, client, lambda c: 0 if c == 0 else (3, 2, 4)[c % 3])
    ev = [e for e in sink.events if e.kind == "rtc_prefix_mismatch"]
    # 每个非冷启动块恰好一次 (到达时本已执行过 >= 1 步前缀)
    assert len(ev) == len(reqs) - 1
    assert [e.data["chunk_id"] for e in ev] == list(range(1, len(reqs)))
    for e, (req, arrive) in zip(ev, reqs[1:]):
        assert e.data["d"] == req.conditioning["delay_steps"] == 3
        assert e.data["max_err"] > 1.0 and e.tick == arrive
        assert e.data["request_tick"] == req.tick
        assert e.data["checked"] == min(3, arrive - req.tick)
    emitted = np.array([s.action for s in out if s is not None])
    assert not np.any(emitted == BAD)  # 不一致的前缀步一步都没发出
    # 按"丢过期步"继续: 每块从 index = 已执行步数 开始
    for req, arrive in reqs[1:]:
        assert out[arrive].index == arrive - req.tick


def test_bad_server_early_arrival_still_executes_committed_prefix():
    """坏 server 1 拍就回 (d=3): 到达时只执行过 1 步前缀 -> 校验 1 行 (checked=1) 并报 mismatch; 承诺区里还没执行
    的 2 步照旧执行承诺值 (承诺 = 一定执行), 新块的 BAD 一步都不发; 承诺区之后才切到新块。"""
    ex = RtcExecutor(H, lead=4, delay_steps=3)
    sink = ListSink()
    ex.sink = sink
    client = FakePolicyClient(lambda req: _echo_fn()(req) if req.tick == 0 else _bad_fn(req))
    out, reqs = _drive(ex, 12, client, lambda c: 0 if c == 0 else 1)
    ev = [e for e in sink.events if e.kind == "rtc_prefix_mismatch"]
    assert ev and ev[0].data["checked"] == 1
    req, arrive = reqs[1]
    p = req.conditioning["committed_prefix"]
    np.testing.assert_array_equal(np.array([out[t].action for t in range(req.tick, req.tick + 3)]), p)
    assert out[arrive].chunk_id == 1 and out[arrive].index == 1  # 时间轴按新块 (锚在请求拍), 数值取承诺值
    assert not np.any(np.array([s.action for s in out if s is not None]) == BAD)


def test_echo_early_arrival_executes_inpainted_prefix_then_new():
    ex = RtcExecutor(H, lead=4, delay_steps=3)
    out, reqs = _drive(ex, 12, FakePolicyClient(_echo_fn()), lambda c: 0 if c == 0 else 1)
    req, arrive = reqs[1]
    assert arrive - req.tick == 1 and out[arrive].index == 1
    np.testing.assert_array_equal(np.array([out[t].action for t in range(req.tick, req.tick + 3)]),
                                  req.conditioning["committed_prefix"])


def test_within_atol_no_mismatch():
    ex = RtcExecutor(H, lead=4, delay_steps=3, prefix_atol=1e-3)
    sink = ListSink()
    ex.sink = sink

    def noisy(req):
        a = _echo_fn()(req)
        k = int(req.conditioning["delay_steps"])
        a[:k] += 5e-4
        return a

    _drive(ex, 40, FakePolicyClient(noisy), lambda c: 0 if c == 0 else 3)
    assert not [e for e in sink.events if e.kind == "rtc_prefix_mismatch"]
    ex2 = RtcExecutor(H, lead=4, delay_steps=3, prefix_atol=1e-4)
    ex2.sink = sink
    _drive(ex2, 40, FakePolicyClient(noisy), lambda c: 0 if c == 0 else 3)
    assert [e for e in sink.events if e.kind == "rtc_prefix_mismatch"]


# ---------------------------------------------------------------- 延迟估计 (控制拍数)
def _feed(ex, delays, start=0, tick_s=None):
    """按顺序喂若干块: 第 j 块请求拍 t, 到达拍 t+delays[j]; 墙钟按 tick_s(tick) 给的抖动拍长累积 (只进遥测, 不影响估计)。"""
    tick_s = tick_s or (lambda _t: DT)

    def clock_at(tick):
        return sum(tick_s(u) for u in range(tick))

    t = start
    for j, dl in enumerate(delays):
        ex.submit(ActionChunk(j, np.zeros((H, D), np.float32), request_tick=t, start_tick=t + dl,
                              t_request=clock_at(t), t_response=clock_at(t + dl)))
        t += dl


def test_delay_estimate_first_uses_lead_then_median_of_last_5_tick_delays():
    ex = RtcExecutor(H, lead=3)
    assert ex.estimate_delay() == 3  # 未实测: 用 lead
    _feed(ex, [630])  # 冷启动块 (JIT 21 s) 不计入
    assert ex.estimate_delay() == 3
    _feed(ex, [2], start=700)
    assert ex.estimate_delay() == 2
    _feed(ex, [4, 1, 2, 3, 3, 4], start=800)
    # 最近 5 次: 1 2 3 3 4 -> 中位 3
    assert ex.estimate_delay() == 3
    ey = RtcExecutor(H, lead=3)
    _feed(ey, [0, 1, 2])  # 偶数个: 中位 1.5 -> 向上取整 2
    assert ey.estimate_delay() == 2


def test_delay_estimate_uses_ticks_not_rtt_over_nominal_dt_under_jitter():
    """实测控制环: 拍长中位 33.6 ms 但每 8 拍一次 ~250 ms 停顿 (均值 ~58 ms)。每块都 3 拍到达 -> d = 3;
    旧的 ceil(往返/名义 dt) 会估成 >= 6。"""
    def jitter(u):
        return 0.250 if u % 8 == 7 else 0.0336

    ex = RtcExecutor(H, lead=3)
    _feed(ex, [0] + [3] * 6, tick_s=jitter)
    assert ex.estimate_delay() == 3
    # 对照: 同一组块按往返/名义 dt 估计会严重偏大 (证明测试里确实有抖动)
    t, ests = 0, []
    for _ in range(6):
        rtt = sum(jitter(u) for u in range(t, t + 3))
        ests.append(math.ceil(rtt / DT))
        t += 3
    assert max(ests) >= 6


def test_delay_clamped_to_half_horizon_emits_once_and_warns(capsys):
    sink = ListSink()
    ex = RtcExecutor(H, lead=6, sink=sink)
    ex.submit(ActionChunk(0, np.zeros((H, D), np.float32), 0, 0, 0.0, 0.0))
    assert ex.estimate_delay() == H // 2  # 未实测前 lead=6 回落值: 静默截到 H//2
    ex.conditioning_for(2)
    assert not sink.events
    _feed(ex, [6, 6, 6], start=10)
    assert ex.estimate_delay() == H // 2
    c1 = ex.conditioning_for(30)
    ex.conditioning_for(31)
    ev = [e for e in sink.events if e.kind == "rtc_delay_clamped"]
    assert len(ev) == 1 and ev[0].data["raw"] == 6 and ev[0].data["d"] == H // 2 and ev[0].tick == 30
    assert "H//2" in capsys.readouterr().out
    assert c1["delay_steps"] <= H // 2
    ez = RtcExecutor(H, delay_steps=7, sink=sink)  # 配置值超上限同样截断告警
    assert ez.estimate_delay() == H // 2
    ez.conditioning_for(0)
    assert [e.data["source"] for e in sink.events if e.kind == "rtc_delay_clamped"] == ["measured", "configured"]


def test_delay_lower_bound_one_by_default():
    ex = RtcExecutor(H, lead=3)
    _feed(ex, [0, 0, 0, 0])  # 同拍到达 (同步分发器才可能)
    assert ex.estimate_delay() == 1
    assert RtcExecutor(H, delay_steps=0).estimate_delay() == 1
    assert RtcExecutor(H, delay_steps=0, min_delay_steps=0).estimate_delay() == 0


def test_delay_configured_overrides_and_reset_keeps_history():
    ex = RtcExecutor(H, lead=4, delay_steps=2)
    _feed(ex, [0, 4, 4, 4])
    assert ex.estimate_delay() == 2
    ey = RtcExecutor(H, lead=4)
    _feed(ey, [0, 3, 3])
    ey.reset()
    assert ey.estimate_delay() == 3  # 延迟属于 server, reset (HOLD 恢复) 不清历史
    assert ey.wants_request(0) and ey.step_for(0) is None


# ---------------------------------------------------------------- 延迟低估: rtc_late
def test_late_arrival_emits_rtc_late_with_jump_once_per_chunk():
    """d=2 但 4 拍才到 (stale 4 > k 2): emit 一次 rtc_late{stale, k, jump}; jump = |new[stale] - 最后执行的旧行|。"""
    sink = ListSink()
    ex = RtcExecutor(H, lead=6, delay_steps=2, sink=sink)
    old = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, D), np.float32)  # 第 i 行全是 i
    ex.submit(ActionChunk(0, old, 0, 0, 0.0, 0.0))
    req = InferRequest(obs={}, tick=1, conditioning=ex.conditioning_for(1))
    ex.on_submitted(req)
    assert req.conditioning["delay_steps"] == 2
    new = np.full((H, D), 50.0, np.float32)
    new[:2] = old[1:3]  # 回声前缀
    ex.submit(ActionChunk(1, new, request_tick=1, start_tick=5, t_request=0.0, t_response=0.1))
    ev = [e for e in sink.events if e.kind == "rtc_late"]
    assert len(ev) == 1 and ev[0].tick == 5
    # 旧块执行到 tick 4 = index 4 (值 4); 新块 index 4 = 50
    assert (ev[0].data["stale"], ev[0].data["k"]) == (4, 2)
    assert ev[0].data["jump"] == pytest.approx(46.0)
    assert not [e for e in sink.events if e.kind == "rtc_prefix_mismatch"]
    assert ex.step_for(5).index == 4


def test_on_time_or_early_arrival_no_rtc_late():
    sink = ListSink()
    ex = RtcExecutor(H, lead=4, delay_steps=3, sink=sink)
    _drive(ex, 40, FakePolicyClient(_echo_fn()), lambda c: 0 if c == 0 else (3, 1, 2)[c % 3])
    assert not [e for e in sink.events if e.kind in ("rtc_late", "rtc_prefix_mismatch")]
    ex2 = RtcExecutor(H, lead=4, delay_steps=2, sink=sink)
    _drive(ex2, 40, FakePolicyClient(_echo_fn()), lambda c: 0 if c == 0 else 4)
    late = [e for e in sink.events if e.kind == "rtc_late"]
    assert late and all(e.data["stale"] == 4 and e.data["k"] == 2 for e in late)
    assert all(e.data["jump"] == pytest.approx(STEP, abs=1e-5) for e in late)  # 线性世界: 只有自然一步


def test_constructor_validation():
    with pytest.raises(PolicyError):
        RtcExecutor(1)
    with pytest.raises(PolicyError):
        RtcExecutor(H, delay_steps=-1)
    assert RtcExecutor(H, lead=99).lead == H - 1
    assert RtcExecutor(H).max_delay_steps == H // 2
    ex = RtcExecutor(H)
    with pytest.raises(PolicyError):
        ex.submit(ActionChunk(0, np.zeros((H - 1, D), np.float32), 0, 0, 0.0, 0.0))


# ---------------------------------------------------------------- 契约声明
class RtcStubContract(StubContract):
    supported_conditioning = frozenset(RTC_CONDITIONING)


def test_policy_source_rejects_contract_without_rtc_conditioning():
    clock = FakeClock()
    with pytest.raises(ContractError, match="committed_prefix"):
        PolicySource(FakePolicyClient([np.zeros((H, D))]), StubContract(), RtcExecutor(H), "p", clock,
                     ListSink())
    partial = type("P", (StubContract,), {"supported_conditioning": frozenset({"committed_prefix"})})()
    with pytest.raises(ContractError):
        PolicySource(FakePolicyClient([np.zeros((H, D))]), partial, RtcExecutor(H), "p", clock, ListSink())
    PolicySource(FakePolicyClient([np.zeros((H, D))]), RtcStubContract(), RtcExecutor(H), "p", clock,
                 ListSink())


def test_agilex_b8_supported_conditioning_from_config_default_empty():
    assert AgilexB8Contract().supported_conditioning == frozenset()
    assert contract_registry.create("agilex_b8").supported_conditioning == frozenset()
    c = contract_registry.create("agilex_b8", supported_conditioning=list(RTC_CONDITIONING))
    assert c.supported_conditioning == frozenset(RTC_CONDITIONING)
    assert AgilexB8Contract.supported_conditioning == frozenset()  # 类属性不被实例配置污染


RTC_DEFAULT_PROFILES = {"main"}


def test_all_profiles_default_no_conditioning_and_sync():
    names = sorted(p.stem for p in PROFILE_DIR.glob("*.yaml"))
    assert len(names) >= 9
    # 2a T8: bench_ref_streaming / bench_ref_mit 故意缺上机标定值, 加载即 ConfigError -> 补占位值再查
    untuned = {"bench_ref_streaming": ["control.streaming.rate_hz=100"],
               "bench_ref_mit": ["control.mit.rate_hz=100", "control.mit.kp=[5,5,5,5,5,5,5]",
                                 "control.mit.kd=[0.5,0.5,0.5,0.5,0.5,0.5,0.5]"]}
    for n in names:
        p = load_profile(n, untuned.get(n, ()))
        if n in RTC_DEFAULT_PROFILES:   # 11-20 晚 czj: main (原 b3_dagger) 默认 rtc h30 (g100_h30_rtc server)
            assert p.policy.executor == "rtc" and set(p.policy.allowed_conditioning) == set(RTC_CONDITIONING)
            continue
        assert p.policy.allowed_conditioning == []
        assert contract_registry.create(p.policy.contract).supported_conditioning == frozenset()


def _loop_parts(clock):
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    return arm, grip, cams


def test_assemble_rtc_without_allowed_conditioning_raises_contract_error():
    clock = FakeClock()
    arm, grip, cams = _loop_parts(clock)
    prof = load_profile("bench_ref", ["policy.executor=rtc"])
    with pytest.raises(ContractError, match="committed_prefix"):
        assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=FakePolicyClient([np.zeros((H, D))]),
                      clock=clock, probe=False)


def test_contract_that_cannot_declare_conditioning_raises_contract_error():
    """openpi_a32 未开放 supported_conditioning 配置: 配了 allowed_conditioning -> 启动 ContractError (不静默忽略)。"""
    from realstack.apps.run import build_contract
    p = load_profile("bench_ref", ["policy.contract=openpi_a32", "policy.allowed_conditioning=[committed_prefix]"])
    with pytest.raises(ContractError, match="openpi_a32"):
        build_contract(p)
    assert build_contract(load_profile("bench_ref")).supported_conditioning == frozenset()


def test_run_builds_rtc_executor_via_set():
    allowed = "policy.allowed_conditioning=[committed_prefix,delay_steps,execution_horizon]"
    p = load_profile("bench_ref", ["policy.executor=rtc", allowed, "policy.executor_params.rtc_delay_steps=2",
                                   "policy.executor_params.rtc_lead=5", "policy.executor_params.rtc_prefix_atol=0.01"])
    sink = ListSink()
    ex = build_executor(p, sink=sink)
    assert isinstance(ex, RtcExecutor)
    assert (ex.horizon, ex.lead, ex.delay_steps, ex.prefix_atol, ex.sink) == (8, 5, 2, 0.01, sink)
    d = build_dispatcher(p, FakePolicyClient([np.zeros((H, D))]), FakeClock())
    try:
        assert isinstance(d, ThreadDispatcher)
    finally:
        d.close()
    q = load_profile("bench_ref", ["policy.executor=rtc"])
    e = q.policy.executor_params
    assert (e.rtc_delay_steps, e.rtc_lead, e.rtc_prefix_atol) == (None, 6, 1e-3)


# ---------------------------------------------------------------- 来源层 / 循环层: 真线程分发 + FakeClock 脚本延迟
class EchoScripted(ScriptedClient):
    """按假时间放行 (同 ScriptedClient), 输出由回调按请求算 (= FakePolicyClient(callable))。"""

    def __init__(self, fn, latencies, clock, t0=0.0):
        super().__init__([None], latencies, clock, t0)
        self._inner = FakePolicyClient(fn)

    def infer(self, req):
        super().infer(req)  # 记录 + 等到期 (输出 None -> 下面替换)
        return self._inner.infer(req)


def test_policy_source_thread_dispatcher_sends_conditioning_and_detects_mismatch():
    clock = FakeClock()
    sink = ListSink()
    ex = RtcExecutor(H, lead=4, delay_steps=3, sink=sink)
    fn = lambda req: _echo_fn()(req) if req.tick == 0 else _bad_fn(req)  # noqa: E731
    client = EchoScripted(fn, [0.0] + [3 * DT] * 20, clock)
    disp = SpyThreadDispatcher(client, clock, timeout_s=2.0)
    src = PolicySource(client, RtcStubContract(), ex, "p", clock, sink, dispatcher=disp, first_timeout_s=30.0)
    from types import SimpleNamespace
    sent = []
    try:
        for t in range(30):
            _settle(disp, client, clock)
            r = src.next_target(t, SimpleNamespace(tick=t))
            if hasattr(r, "step") and r.step is not None:
                sent.append(r.model_action)
            clock.advance(DT)
    finally:
        client.abort()
        src.close()
    assert len(disp.submitted) >= 4
    for req in disp.submitted[1:]:
        assert set(req.conditioning) == set(RTC_CONDITIONING)
        assert req.conditioning["delay_steps"] == 3
    assert disp.submitted[0].conditioning["delay_steps"] == 0
    assert [e for e in sink.events if e.kind == "rtc_prefix_mismatch"]
    assert not np.any(np.array(sent) == BAD)
    assert not [e for e in sink.events if e.kind == "policy_error"]


def test_loop_rtc_echo_on_thread_dispatcher_no_fault_and_continuous():
    clock = SettlingClock()
    allowed = "policy.allowed_conditioning=[committed_prefix,delay_steps,execution_horizon]"
    prof = load_profile("bench_ref", ["policy.executor=rtc", allowed])
    arm, grip, cams = _loop_parts(clock)
    rec = _Logger()

    def fn(req):  # deg/mm 模型空间: 关节缓慢递增, 夹爪固定 40mm
        a = _echo_fn(step=0.05)(req)
        a[:, 7] = 40.0
        return a

    client = EchoScripted(fn, [0.5] + [k * DT for k in (2, 3, 1, 4, 2, 3)] * 20, clock)
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock, record=rec,
                         probe=False)
    src = loop.parts.arbiter.sources[Source.POLICY]
    assert isinstance(src.executor, RtcExecutor)
    assert src.contract.supported_conditioning == frozenset(RTC_CONDITIONING)
    src.dispatcher.close()
    src.dispatcher = SpyThreadDispatcher(client, clock, timeout_s=2.0)
    client.t0 = clock.now()
    clock.disp, clock.client = src.dispatcher, client
    try:
        assert loop.run(max_steps=80) == "ok"
    finally:
        client.abort()
        src.close()
    assert not [e for e in rec.events if e.kind in ("fault", "policy_error", "safety_mode", "rtc_prefix_mismatch")]
    assert len(client.requests) >= 10
    assert all(set(r.conditioning) == set(RTC_CONDITIONING) for r in client.requests)
    pol = [r for r in rec.ticks if r.source == "policy"]
    assert len(pol) > 40
    assert len([c for c in arm.commands if c[0] == "move_j"]) == 80


def test_cap_rtc_delay_from_server_metadata():
    """11-20: 训练期 RTC 模型只认前 rtc_training_max_delay 步前缀 -> 客户端承诺前缀截到同值; 旧 server (无该键) 不动。"""
    from realstack.apps.run import _cap_rtc_delay
    from realstack.policy.executors.rtc import RtcExecutor
    ex = RtcExecutor(horizon=30)
    assert ex.max_delay_steps == 15
    _cap_rtc_delay(ex, {"metadata": {"rtc_training_max_delay": 12}})
    assert ex.max_delay_steps == 12
    ex2 = RtcExecutor(horizon=30)
    _cap_rtc_delay(ex2, {"metadata": {}})
    _cap_rtc_delay(ex2, None)
    assert ex2.max_delay_steps == 15

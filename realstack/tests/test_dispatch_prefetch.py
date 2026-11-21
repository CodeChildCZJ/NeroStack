"""请求分发器 (Sync / Thread) + 预取执行器 (= 旧 AsyncPrefetchBroker, 整段硬切) 测试。

对标: realstack/tests/legacy_ref/async_prefetch_broker.py (冻结旧 broker, 逐拍对齐)。
差异: 新版用 FakeClock + 按假时间放行的脚本客户端驱动真 worker 线程 (结果到达时刻确定); 旧 broker 冷启动与边界
      同步阻塞等推理 (墙钟停住), 新版不阻塞: 等块的拍是饥饿拍 (STARVED, HOLD 冻结目标, 不计故障, ruling P2-R3)。
      所以新版起步晚 max(1, ceil(首推延迟/dt)) 拍 (本文件对齐用例首推延迟 0 -> 1 拍), 之后每次迟到 N 拍的预取
      再整体后移 N 拍 (对齐用例延迟 < lead, 不迟到); 动作序列逐块一致, 只是拍号平移。
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from openpi_client.base_policy import BasePolicy

from realstack.apps.run import assemble_loop
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock, MonotonicClock
from realstack.core.errors import PolicyError
from realstack.core.events import ListSink
from realstack.core.types import ActionChunk, ArmState, InferRequest, JointTarget, Source
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.policy.arbiter import Arbiter
from realstack.policy.dispatch import InferTimeout, SyncDispatcher, ThreadDispatcher, WorkerStuck
from realstack.policy.executors.prefetch import PrefetchExecutor
from realstack.policy.executors.sync import SyncExecutor
from realstack.policy.fake_client import FakePolicyClient
from realstack.policy.sources import STARVED, HoldSource, PolicySource
from realstack.safety.state import SafetyMode, SafetyState
from realstack.tests.legacy_ref.async_prefetch_broker import AsyncPrefetchBroker

DT = 1.0 / 30.0


# ---------------------------------------------------------------- 测试替身
def _chunks(n, rows=10):
    return [np.arange(k * 1000, k * 1000 + rows * 8, dtype=np.float32).reshape(rows, 8) / 1000.0 for k in range(n)]


class ListPolicy(BasePolicy):
    def __init__(self, chunks):
        self._chunks, self.obs = list(chunks), []

    def infer(self, obs):
        self.obs.append(obs)
        return {"actions": self._chunks[len(self.obs) - 1]}


class StubContract:
    """encode 只带 tick; decode 取前 7 维当关节 (rad), 夹爪 = 第 8 维。"""

    def encode(self, snap, prompt, conditioning):
        return {"tick": snap.tick}

    def decode(self, actions):
        return [JointTarget(q=np.asarray(a[:7], np.float64), gripper=float(a[7])) for a in np.asarray(actions)]


def _snap(tick):
    return SimpleNamespace(tick=tick, arm=SimpleNamespace(value=ArmState(q=np.zeros(7), gripper=0.0, status={})))


class ScriptedClient:
    """按假时间放行: 第 i 个请求在假时刻 `t0 + req.tick*DT + latencies[i]` 之后才返回 (worker 线程里自旋等 FakeClock)。

    outputs[i] 为异常实例时抛出。`abort()` 让所有阻塞立刻返回 (测试收尾)。"""

    def __init__(self, outputs, latencies, clock, t0=0.0):
        self.outputs, self.lat, self.clock, self.t0 = list(outputs), list(latencies), clock, t0
        self.requests: list[InferRequest] = []
        self.threads: list[int] = []
        self._abort = threading.Event()

    def due(self, i, req):
        lat = self.lat[i] if i < len(self.lat) else 0.0
        return self.t0 + req.tick * DT + lat

    def infer(self, req):
        i = len(self.requests)
        self.requests.append(req)
        self.threads.append(threading.get_ident())
        due = self.due(i, req)
        while self.clock.now() < due - 1e-9 and not self._abort.is_set():
            time.sleep(0.0005)
        out = self.outputs[min(i, len(self.outputs) - 1)]
        if isinstance(out, BaseException):
            raise out
        return np.asarray(out, np.float32)

    def metadata(self):
        return {}

    def abort(self):
        self._abort.set()


class SpyThreadDispatcher(ThreadDispatcher):
    """记录提交顺序 (主线程侧), 供测试按假时间决定何时等 worker 交付。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.submitted: list[InferRequest] = []

    def submit(self, req, timeout_s=None):
        super().submit(req, timeout_s=timeout_s)
        self.submitted.append(req)


class ThreadSink(ListSink):
    def __init__(self):
        super().__init__()
        self.threads: list[int] = []

    def emit(self, ev):
        self.threads.append(threading.get_ident())
        super().emit(ev)


def _settle(disp: SpyThreadDispatcher, client: ScriptedClient, clock: FakeClock):
    """若在途请求按脚本已到期, 等 worker 真正交付 (让 poll 结果确定)。"""
    if disp.dead and disp.dropped:  # 失效后卡住请求的迟到回复已被丢弃: 再无可等
        return
    if disp.busy and disp.submitted:
        i = len(disp.submitted) - 1
        if client.due(i, disp.submitted[i]) <= clock.now() + 1e-9:
            assert disp.wait(5.0), "worker 未在 5 s 内交付"


def _make_source(client, clock, H, lead, sink=None, timeout_s=2.0, first_timeout_s=30.0):
    disp = SpyThreadDispatcher(client, clock, timeout_s=timeout_s)
    src = PolicySource(client, StubContract(), PrefetchExecutor(H, lead), "p", clock, sink or ListSink(),
                       dispatcher=disp, first_timeout_s=first_timeout_s)
    return src, disp


def _events(sink, kind, stage=None):
    return [e for e in sink.events if e.kind == kind and (stage is None or e.data.get("stage") == stage)]


# ---------------------------------------------------------------- 与旧 broker 逐拍一致
@pytest.mark.parametrize("H,lead", [(8, 6), (10, 6), (8, 3)])
def test_prefetch_matches_legacy_broker_action_sequence(H, lead):
    n_ticks = 4 * H + 3
    chunks = _chunks(8)
    legacy_policy = ListPolicy(chunks)
    broker = AsyncPrefetchBroker(policy=legacy_policy, action_horizon=H, prefetch_lead=lead)
    out_old = [broker.infer({"tick": k})["actions"] for k in range(n_ticks)]
    broker.reset()  # 等最后一发后台预取真正调用 policy.infer (否则 shutdown 会取消它, obs 记录有竞态)
    broker.shutdown()

    clock = FakeClock()
    # 冷启动 0 延迟 (仍饥饿 1 拍: 循环不阻塞); 预取延迟 0 .. (lead+1) 拍 (< 边界), 全部在边界前到达
    lat = [0.0, 0.0, lead * DT, (lead + 1) * DT, 2 * DT, 0.5 * DT, lead * DT, 0.0]
    client = ScriptedClient(chunks, lat, clock)
    sink = ListSink()
    src, disp = _make_source(client, clock, H, lead, sink=sink)
    out_new, req_index = [], []
    try:
        for k in range(n_ticks + 1):
            clock.sleep_until(k * DT)
            _settle(disp, client, clock)
            n_before = len(disp.submitted)
            s = src.next_target(k, _snap(k))
            if k == 0:
                assert s is STARVED  # 冷启动那一拍: 等块
                continue
            assert s is not None and s is not STARVED, f"tick {k} 无目标"
            out_new.append(np.asarray(s.model_action))
            if len(disp.submitted) > n_before:
                req_index.append(s.step.index)
            assert src.last_infer_ms == 0.0  # 线程分发: 循环从不阻塞
    finally:
        client.abort()
        disp.close()
    np.testing.assert_array_equal(np.stack(out_new), np.stack(out_old))
    # 请求时刻与旧 broker 相同 (整体晚 1 拍起步; 旧版 obs 来自哪一拍 = 新版请求的 tick)
    assert [r.tick for r in disp.submitted] == [0] + [o["tick"] + 1 for o in legacy_policy.obs[1:]]
    # 每块内在执行完第 H-lead 步 (index == H-lead-1, 即旧 broker 的 _cur == H-lead) 那一拍提交
    assert req_index and all(i == H - lead - 1 for i in req_index)
    # 无故障; 只有冷启动那一次 chunk_starved; 每块一条 "chunk" 事件带往返
    assert not _events(sink, "policy_error")
    st = _events(sink, "chunk_starved")
    assert [(e.data["chunk_id"], e.data["ticks"]) for e in st] == [(0, 1)]
    ch = _events(sink, "chunk")
    assert [e.data["chunk_id"] for e in ch] == list(range(len(ch))) and all(e.data["rtt_ms"] >= 0 for e in ch)


def test_prefetch_lead_clamped_like_legacy():
    assert PrefetchExecutor(8, 0).lead == 1
    assert PrefetchExecutor(8, 20).lead == 7


def test_prefetch_executor_unit_hard_cut_and_once_per_chunk():
    H, lead = 8, 3
    ex = PrefetchExecutor(H, lead)
    assert ex.wants_request(0) and not ex.wants_prefetch(0)
    a, b = _chunks(2)
    ex.submit(ActionChunk(0, a, 0, 0, 0.0, 0.0))
    assert not ex.wants_request(0)
    assert [ex.wants_prefetch(t) for t in range(H)] == [t >= H - lead - 1 for t in range(H)]
    ex.submit(ActionChunk(1, b, 4, 5, 0.0, 0.0))  # 第 5 拍到达: 排队, 不打断当前块
    assert not ex.wants_prefetch(6)  # 已有排队块: 本块不再触发
    assert [ex.step_for(t).chunk_id for t in range(H)] == [0] * H
    st = ex.step_for(H)  # 当前块用完的那一拍才切换, 新块从 0 开始
    assert (st.chunk_id, st.index) == (1, 0)
    np.testing.assert_array_equal(st.action, b[0])
    assert ex.step_for(2 * H - 1).index == H - 1
    assert ex.step_for(2 * H) is None and ex.wants_request(2 * H)
    with pytest.raises(PolicyError):
        ex.submit(ActionChunk(2, a[:H - 1], 0, 0, 0.0, 0.0))
    ex.reset()
    assert ex.wants_request(0) and ex.step_for(0) is None


def test_sync_executor_has_no_prefetch():
    assert not getattr(SyncExecutor(8), "wants_prefetch", lambda t: False)(0)


# ---------------------------------------------------------------- 默认行为不变
def test_sync_dispatcher_keeps_plan1_parity(tmp_path):
    from realstack.tests import test_parity_e2e as e2e
    if not e2e.REF_TRAJS_PASSING_LEGACY:
        pytest.skip("no qualifying 08-13 traj npz (set REALSTACK_TRAJ_DIR)")
    e2e.test_replayed_ref_run_reproduces_recorded_commands(e2e.REF_TRAJS_PASSING_LEGACY[0], tmp_path)


def test_default_policy_source_uses_sync_dispatcher_same_tick():
    """不传 dispatcher = SyncDispatcher: 请求那一拍就出结果 (= Plan 1), 请求 tick = 0, H, 2H...; 不加新事件。"""
    H, clock = 8, FakeClock()
    client = FakePolicyClient(_chunks(4))
    sink = ListSink()
    src = PolicySource(client, StubContract(), SyncExecutor(H), "p", clock, sink)
    assert isinstance(src.dispatcher, SyncDispatcher)
    outs = [src.next_target(k, _snap(k)) for k in range(3 * H)]
    assert all(o is not None and o is not STARVED for o in outs)
    assert [r.tick for r in client.requests] == [0, H, 2 * H]
    assert [o.step.chunk_id for o in outs] == [k // H for k in range(3 * H)]
    assert sink.events == []


def test_sync_dispatcher_error_surfaces_as_infer_policy_error():
    sink = ListSink()
    client = FakePolicyClient(lambda req: (_ for _ in ()).throw(ConnectionError("boom")))
    src = PolicySource(client, StubContract(), SyncExecutor(8), "p", FakeClock(), sink)
    assert src.next_target(0, _snap(0)) is None
    assert src.next_target(1, _snap(1)) is None  # 下一拍照常重试 (= Plan 1)
    ev = _events(sink, "policy_error")
    assert [e.data["stage"] for e in ev] == ["infer", "infer"]
    assert "ConnectionError" in ev[0].data["error"]  # 原始异常 repr (与 Plan 1 相同)
    assert len(client.requests) == 2


# ---------------------------------------------------------------- P2-R3: 饥饿 vs 故障
def _run_arbiter(H, lead, client, clock, n_ticks, hold_after, timeout_s=2.0, first_timeout_s=30.0):
    sink = ThreadSink()
    state = SafetyState(sink, clock)
    src, disp = _make_source(client, clock, H, lead, sink=sink, timeout_s=timeout_s, first_timeout_s=first_timeout_s)
    arb = Arbiter({Source.POLICY: src, Source.HOLD: HoldSource()}, Source.POLICY, state, hold_after=hold_after)
    samples, starved = [], []
    try:
        for k in range(n_ticks):
            clock.sleep_until(k * DT)
            _settle(disp, client, clock)
            state.tick = k
            s = arb.select(k, _snap(k))
            arb.note_sent(s.target)
            samples.append(s)
            starved.append(arb.starved_tick == k)
    finally:
        client.abort()
        disp.close()
    return SimpleNamespace(samples=samples, starved=starved, sink=sink, state=state, disp=disp, arb=arb, src=src)


def _source_faults(sink):
    return [e for e in sink.events if e.kind == "fault" and e.data.get("name") == "source"]


def test_late_prefetch_10_ticks_is_starved_not_fault_and_resumes():
    H, lead = 8, 3
    clock = FakeClock()
    c0, c1 = _chunks(2)
    # 冷启动块在 tick 1 到 (tick 1..8 执行), 预取在 tick 5 (index 4) 发出; 让它在 tick 19 到 -> tick 9..18 饥饿 10 拍
    client = ScriptedClient([c0, c1, c1], [0.0, (19 - 5) * DT, 0.0], clock)
    r = _run_arbiter(H, lead, client, clock, 30, hold_after=3)
    assert [x.tick for x in r.disp.submitted[:2]] == [0, 5]
    assert [k for k in range(30) if r.starved[k]] == [0] + list(range(9, 19))
    for k in range(9, 19):  # 饥饿拍 = HOLD 冻结目标 (最后下发的策略目标)
        assert r.samples[k].source is Source.HOLD
        np.testing.assert_array_equal(r.samples[k].target.q, r.samples[8].target.q)
    assert not _source_faults(r.sink) and not _events(r.sink, "policy_error")
    assert r.state.mode is SafetyMode.RUNNING
    s19 = r.samples[19]
    assert s19.source is Source.POLICY and (s19.step.chunk_id, s19.step.index) == (1, 0)
    np.testing.assert_array_equal(s19.model_action, c1[0])
    late = [e for e in _events(r.sink, "chunk_starved") if e.data["chunk_id"] == 1]
    assert len(late) == 1 and late[0].data["ticks"] == 10 and late[0].data["max_consecutive"] == 10
    assert late[0].tick == 19
    assert len(_events(r.sink, "chunk_starved")) == 2  # 冷启动 (chunk 0, 1 拍) + 这一次
    assert set(r.sink.threads) == {threading.get_ident()}


def test_cold_start_25s_fake_time_is_all_starved_no_fault():
    H, lead = 8, 3
    clock = FakeClock()
    c0, c1, c2 = _chunks(3)
    client = ScriptedClient([c0, c1, c2], [25.0, 0.0, 0.0], clock)
    n_first = int(round(25.0 / DT))  # tick 750 到达
    r = _run_arbiter(H, lead, client, clock, n_first + 3 * H, hold_after=3)
    assert all(r.starved[:n_first]) and not any(r.starved[n_first:])
    assert not _source_faults(r.sink) and not _events(r.sink, "policy_error")
    assert r.state.mode is SafetyMode.RUNNING
    assert all(s.source is Source.POLICY for s in r.samples[n_first:])
    assert r.samples[n_first].step.chunk_id == 0
    st = _events(r.sink, "chunk_starved")
    assert len(st) == 1 and st[0].data["ticks"] == n_first


def test_cold_start_beyond_first_timeout_is_fault():
    clock = FakeClock()
    client = ScriptedClient(_chunks(2), [40.0, 0.0], clock)
    r = _run_arbiter(8, 3, client, clock, int(31.0 / DT), hold_after=3)
    assert [e.data["stage"] for e in _events(r.sink, "policy_error")] == ["timeout"]
    assert r.state.mode is SafetyMode.HOLD


def test_steady_state_timeout_faults_then_hold():
    """稳态预取卡住: 超时前是饥饿拍 (无故障), 超时后在途已失效 -> source 故障 -> 默认 hold_after=3 进安全 HOLD。"""
    H, lead = 8, 3
    clock = FakeClock()
    client = ScriptedClient(_chunks(3), [0.0, 3.0, 0.0], clock)
    r = _run_arbiter(H, lead, client, clock, int(2.5 / DT), hold_after=3)
    req1 = r.disp.submitted[1].tick
    t_out = next(k for k in range(10 ** 4) if k * DT - req1 * DT >= 2.0)
    errs = _events(r.sink, "policy_error")
    assert [e.data["stage"] for e in errs] == ["timeout"] and errs[0].tick == t_out
    assert all(r.starved[H + 1:t_out]) and not any(r.starved[t_out:])
    f = _source_faults(r.sink)
    assert f and min(e.tick for e in f) == t_out
    assert r.state.mode is SafetyMode.HOLD
    modes = [e for e in r.sink.events if e.kind == "safety_mode"]
    assert modes and modes[-1].tick == t_out + 2  # 第 3 次连续 fail


def test_timeout_late_result_dropped_then_recovers_policy():
    H, lead = 8, 3
    clock = FakeClock()
    c0, c1, c2 = _chunks(3)
    client = ScriptedClient([c0, c1, c2], [0.0, 3.0, 0.0], clock)  # 第 2 次请求 (预取) 阻塞 3 s
    n_ticks = int(3.6 / DT)
    r = _run_arbiter(H, lead, client, clock, n_ticks, hold_after=10 ** 6)
    src = [s.source for s in r.samples]
    first_hold = next(k for k in range(1, n_ticks) if src[k] is Source.HOLD)
    assert first_hold == H + 1  # 冷启动晚 1 拍, 块执行 tick 1..H
    frozen = r.samples[H].target.q
    for s in r.samples[H + 1:]:
        if s.source is Source.HOLD:
            np.testing.assert_array_equal(s.target.q, frozen)
    assert [e.data["stage"] for e in _events(r.sink, "policy_error")] == ["timeout"]
    assert r.disp.dropped == 1
    resumed = [k for k in range(first_hold, n_ticks) if src[k] is Source.POLICY]
    assert resumed, "新块到达后应恢复 POLICY"
    k0 = resumed[0]
    assert r.samples[k0].step.index == 0
    np.testing.assert_array_equal(r.samples[k0].model_action, c2[0])
    late = {tuple(x) for x in c1}
    assert not any(s.model_action is not None and tuple(s.model_action) in late for s in r.samples)
    assert set(r.sink.threads) == {threading.get_ident()}


def test_thread_dispatcher_exception_is_policy_error():
    clock = FakeClock()
    a, b = _chunks(2)
    client = ScriptedClient([a, ValueError("server exploded")], [0.0, 0.0], clock)
    disp = ThreadDispatcher(client, clock)
    try:
        disp.submit(InferRequest(obs={}, tick=0))
        assert disp.wait(5.0)
        req, out = disp.poll()
        np.testing.assert_array_equal(out, a)
        disp.submit(InferRequest(obs={}, tick=0))
        assert disp.wait(5.0)
        with pytest.raises(PolicyError) as ei:
            disp.poll()
        assert isinstance(ei.value.__cause__, ValueError)
        assert not isinstance(ei.value, InferTimeout)
        assert not disp.busy
    finally:
        disp.close()


def test_prefetch_exception_emits_infer_error_backs_off_one_tick_and_retries():
    H, lead = 8, 3
    clock = FakeClock()
    c0, c2 = _chunks(2)
    client = ScriptedClient([c0, RuntimeError("x"), c2], [0.0, 0.0, 0.0], clock)
    r = _run_arbiter(H, lead, client, clock, 2 * H + 1, hold_after=3)
    errs = _events(r.sink, "policy_error")
    assert [e.data["stage"] for e in errs] == ["infer"] and errs[0].tick == 6
    # 冷启动 0; 预取 5 (失败, tick 6 取回); 退避: 不在 tick 6 重发, tick 7 重发
    assert [x.tick for x in r.disp.submitted][:3] == [0, 5, 7]
    assert all(s.source is Source.POLICY for s in r.samples[1:])  # 重试仍在边界前到达, 无 HOLD
    np.testing.assert_array_equal(r.samples[H + 1].model_action, c2[0])
    assert set(r.sink.threads) == {threading.get_ident()}
    assert set(client.threads) != {threading.get_ident()}  # infer 确实在 worker 线程


def test_late_result_after_timeout_is_dropped():
    clock = FakeClock()
    a, b = _chunks(2)
    client = ScriptedClient([a, b], [3.0, 0.0], clock)
    disp = ThreadDispatcher(client, clock, timeout_s=2.0)
    try:
        ra = InferRequest(obs={}, tick=0)
        disp.submit(ra)
        assert disp.poll() is None and disp.busy and disp.in_flight
        clock.sleep_until(2.0)
        with pytest.raises(InferTimeout):
            disp.poll()
        assert disp.poll() is None
        assert disp.busy and not disp.in_flight  # worker 仍卡在旧请求: 不允许并发第二个
        with pytest.raises(PolicyError):
            disp.submit(InferRequest(obs={}, tick=60))
        clock.sleep_until(3.0)
        assert disp.wait(5.0)
        assert disp.poll() is None  # 迟到结果按 request id 丢弃
        assert disp.dropped == 1 and not disp.busy
        rb = InferRequest(obs={}, tick=90)
        disp.submit(rb)
        assert disp.wait(5.0)
        req, out = disp.poll()
        assert req is rb
        np.testing.assert_array_equal(out, b)
    finally:
        client.abort()
        disp.close()


def test_per_request_timeout_overrides_default():
    clock = FakeClock()
    client = ScriptedClient(_chunks(1), [100.0], clock)
    disp = ThreadDispatcher(client, clock, timeout_s=2.0)
    try:
        disp.submit(InferRequest(obs={}, tick=0), timeout_s=30.0)
        clock.sleep_until(29.9)
        assert disp.poll() is None and disp.in_flight
        clock.sleep_until(30.0)
        with pytest.raises(InferTimeout):
            disp.poll()
    finally:
        client.abort()
        disp.close()


def test_stuck_worker_marks_dispatcher_dead():
    clock = FakeClock()
    a, b = _chunks(2)
    client = ScriptedClient([a, b], [1000.0, 0.0], clock)  # 第 1 个请求卡住
    disp = ThreadDispatcher(client, clock, timeout_s=2.0)
    try:
        disp.submit(InferRequest(obs={}, tick=0))
        clock.sleep_until(2.0)
        with pytest.raises(InferTimeout):
            disp.poll()
        clock.sleep_until(3.99)
        assert disp.poll() is None and disp.busy and not disp.dead
        clock.sleep_until(4.0)
        with pytest.raises(WorkerStuck):
            disp.poll()
        assert disp.dead and disp.busy and not disp.in_flight
        assert disp.poll() is None  # 只报一次
        for t in (5.0, 60.0):
            clock.sleep_until(t)
            with pytest.raises(PolicyError):
                disp.submit(InferRequest(obs={}, tick=int(t * 30)))
        client.abort()  # 卡住的请求终于返回: 迟到回复丢弃, 永不交付
        assert disp.wait(5.0)
        assert disp.poll() is None and disp.dropped == 1
        assert len(client.requests) == 1  # 失效后没有任何请求再发到连接上
    finally:
        client.abort()
        disp.close()


def test_stuck_worker_source_goes_hold_and_never_executes_late_reply():
    H, lead = 8, 3
    clock = FakeClock()
    c0, c1, c2 = _chunks(3)
    client = ScriptedClient([c0, c1, c2], [0.0, 4.5, 0.0], clock)  # 预取卡 4.5 s (> 2×2 s), 之后才返回
    n_ticks = int(6.0 / DT)
    # 默认 hold_after=3 会在超时后 3 拍进安全 HOLD (之后不再 poll); 100 拍 > 2 s, 让卡死检测在 RUNNING 中发生
    r = _run_arbiter(H, lead, client, clock, n_ticks, hold_after=100)
    errs = _events(r.sink, "policy_error")
    assert [e.data["stage"] for e in errs] == ["timeout", "worker_stuck"]
    assert errs[1].data["action"] == "dispatcher_dead_restart_run"
    req1 = r.disp.submitted[1].tick
    assert errs[1].tick == next(k for k in range(10 ** 4) if k * DT - req1 * DT >= 4.0)
    assert r.disp.dead and len(r.disp.submitted) == 2 and len(client.requests) == 2
    assert r.state.mode is SafetyMode.HOLD
    # 卡住请求在 4.5 s 返回 (见 _settle) 之后也从未执行: c1 / c2 都不出现, POLICY 只出现在第一块
    assert r.disp.dropped == 1
    seen = {tuple(s.model_action) for s in r.samples if s.model_action is not None}
    assert not seen & {tuple(x) for x in c1} and not seen & {tuple(x) for x in c2}
    assert all(s.source is Source.HOLD for s in r.samples[H + 1:])
    assert set(r.sink.threads) == {threading.get_ident()}


def test_reset_drops_inflight_result():
    """resume -> arbiter.reset -> PolicySource.reset: 在途旧请求的结果 (旧 obs) 不得进入新执行器。"""
    H, lead = 8, 3
    clock = FakeClock()
    c0, c1, c2 = _chunks(3)
    client = ScriptedClient([c0, c1, c2], [0.0, 0.0, 0.0], clock)
    src, disp = _make_source(client, clock, H, lead)
    try:
        for k in range(H - lead + 1):  # 冷启动饥饿 1 拍; 最后一拍提交了预取
            clock.sleep_until(k * DT)
            _settle(disp, client, clock)
            src.next_target(k, _snap(k))
        assert len(disp.submitted) == 2
        src.reset()
        k = H
        clock.sleep_until(k * DT)
        _settle(disp, client, clock)
        assert src.next_target(k, _snap(k)) is STARVED  # 旧预取 (c1) 丢弃, 重新请求 (冷启动 = 饥饿)
        k += 1
        clock.sleep_until(k * DT)
        _settle(disp, client, clock)
        s = src.next_target(k, _snap(k))
        np.testing.assert_array_equal(s.model_action, c2[0])
    finally:
        client.abort()
        disp.close()


def test_close_joins_worker_with_bounded_timeout():
    """真线程/真时钟用例 (宽松): 卡死的 worker 不会让 close 无限等。"""
    gate = threading.Event()

    class Stuck:
        def infer(self, req):
            gate.wait(10.0)
            return np.zeros((8, 8), np.float32)

    disp = ThreadDispatcher(Stuck(), MonotonicClock(), timeout_s=2.0, join_timeout_s=0.2)
    disp.submit(InferRequest(obs={}, tick=0))
    t0 = time.perf_counter()
    disp.close()
    assert time.perf_counter() - t0 < 2.0
    gate.set()


def test_real_thread_smoke_prefetch_no_fault():
    """宽松烟测: 真时钟 + 10 ms 推理, 30 Hz 跑 3 块; 只允许开头的冷启动饥饿, 之后全程有目标。"""
    H, lead, clock = 8, 6, MonotonicClock()
    client = FakePolicyClient(_chunks(6), latency_s=0.01, clock=clock)
    disp = ThreadDispatcher(client, clock)
    src = PolicySource(client, StubContract(), PrefetchExecutor(H, lead), "p", clock, ListSink(), dispatcher=disp)
    try:
        t0 = clock.now()
        outs = []
        for k in range(4 * H):
            clock.sleep_until(t0 + k * DT)
            outs.append(src.next_target(k, _snap(k)))
    finally:
        disp.close()
    assert None not in outs
    first = next(i for i, o in enumerate(outs) if o is not STARVED)
    assert first <= 3 and all(o is not STARVED for o in outs[first:first + 3 * H])


# ---------------------------------------------------------------- 循环级: 记录打标
class SettlingClock(FakeClock):
    """循环 sleep_until 之后, 若在途请求按脚本已到期就等 worker 交付 (循环级确定性)。"""
    disp = None
    client = None

    def sleep_until(self, t):
        super().sleep_until(t)
        if self.disp is not None:
            _settle(self.disp, self.client, self)


class _Logger:
    def __init__(self):
        self.events, self.ticks = [], []

    def emit(self, ev):
        self.events.append(ev)

    def add_frame(self, high, wrist):
        pass

    def log_tick(self, rec):
        self.ticks.append(rec)

    def close(self, status, error=None, extra=None):
        pass


def test_loop_records_starved_ticks_and_no_fault_on_cold_start():
    clock = SettlingClock()
    prof = load_profile("bench_ref", ["policy.executor=prefetch"])
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = {n: FakeCamera(name=n, clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    chunk = np.zeros((8, 8), np.float32)
    chunk[:, 7] = 40.0
    rec = _Logger()
    client = ScriptedClient([chunk], [0.5, 0.0], clock)
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock, record=rec,
                         probe=False)
    src = loop.parts.arbiter.sources[Source.POLICY]
    src.dispatcher.close()
    src.dispatcher = SpyThreadDispatcher(client, clock, timeout_s=2.0)
    client.t0 = clock.now()
    clock.disp, clock.client = src.dispatcher, client
    try:
        assert loop.run(max_steps=40) == "ok"
    finally:
        client.abort()
        src.close()
    n0 = int(round(0.5 / DT))
    assert [r.source for r in rec.ticks[:n0]] == ["starved"] * n0
    assert set(r.source for r in rec.ticks[n0:]) == {"policy"}
    assert all(r.infer_ms == 0.0 for r in rec.ticks)
    assert not [e for e in rec.events if e.kind in ("fault", "policy_error", "safety_mode")]
    assert [e.data["ticks"] for e in rec.events if e.kind == "chunk_starved"] == [n0]
    # 饥饿拍也下发 (冻结目标) -> 看门狗一直被喂
    assert len([c for c in arm.commands if c[0] == "move_j"]) == 40


# ---------------------------------------------------------------- 配置 / 组装
def test_executor_cfg_defaults_and_profiles_unchanged():
    p = load_profile("ref")
    assert p.policy.executor == "sync"
    e = p.policy.executor_params
    assert (e.prefetch_lead, e.blend_steps, e.rtc_delay_steps) == (6, 4, None)
    assert (e.infer_timeout_s, e.first_infer_timeout_s) == (2.0, 30.0)


def test_run_builds_prefetch_executor_and_thread_dispatcher():
    from realstack.apps.run import build_dispatcher, build_executor
    p = load_profile("bench_ref", ["policy.executor=prefetch", "policy.executor_params.prefetch_lead=4"])
    ex = build_executor(p)
    assert isinstance(ex, PrefetchExecutor) and (ex.horizon, ex.lead) == (8, 4)
    d = build_dispatcher(p, FakePolicyClient(_chunks(1)), FakeClock())
    try:
        assert isinstance(d, ThreadDispatcher)
    finally:
        d.close()
    q = load_profile("bench_ref")
    assert isinstance(build_executor(q), SyncExecutor)
    assert isinstance(build_dispatcher(q, FakePolicyClient(_chunks(1)), FakeClock()), SyncDispatcher)

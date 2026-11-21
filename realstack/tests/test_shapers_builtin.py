"""内置动作修饰器 (latch / 悬停闭爪+下扎 / 干预偏置) vs 冻结旧代码逐帧对齐 (Plan 2a Task 1)。

对标: tests/test_parity_safety.py 的逐帧对齐写法; 差异: 修饰器在安全链之前, 新侧 = shapers -> SafetyChain.default。
"""
import math

import numpy as np
import pytest

from realstack.apps.replay import build_replay_loop
from realstack.apps.replay import legacy_parity_overrides
from realstack.config.loader import load_profile as _load_profile


def load_profile(name, overrides=()):
    """本文件是"与旧代码逐帧等价"测试: 旧 SafetyFilter 用 SDK 出厂限位表 (joint_limits.yaml), 生产 profile 自 2026-11-10
    起用厂家规格 (joint_limits_spec.yaml) -> 这里固定回旧表。"""
    return _load_profile(name, [*legacy_parity_overrides(), *overrides])
from realstack.core.events import InterventionEvent, ListSink
from realstack.core.types import ArmState, JointTarget, Source, Stamped, TargetSample
from realstack.hw.replay.legacy_npz import load_legacy_traj
from realstack.perception.hub import SensorSnapshot
from realstack.policy.fake_client import FakePolicyClient
from realstack.policy.shapers import shaper_registry
from realstack.policy.shapers_builtin import (GripperLatch, HoverForceClose, InterventionBias, create_shaper)
from realstack.safety.chain import SafetyChain
from realstack.tests.conftest import traj_dir
from realstack.tests.helpers import target_from_deg_mm, to_deg_mm
from realstack.tests.legacy_ref.intervention_b import LegacyInterventionB
from realstack.tests.legacy_ref.safety import SafetyFilter as LegacySafetyFilter

REAL_TRAJS = sorted(traj_dir().glob("traj_20260813_*.npz"))
_BIAS_COLS = [("j2_bias", 1), ("j4_bias", 3), ("j7_bias", 6)]
H = 8
HOME = np.array([0.8790, -100.4850, 2.0060, 125.9090, 0.4300, -4.1660, 95.9130, 0.4530])
# 旧 KEYMAP -> 新干预动作名
KEY_ACTION = {"j": "bias:j7:-", "k": "bias:j7:+", "u": "bias:j4:-", "i": "bias:j4:+",
              "n": "bias:j2:-", "m": "bias:j2:+", "c": "force_close", "o": "force_open", "r": "reset_bias"}


# ---------------------------------------------------------------- helpers
def _snap(tick, state_deg_mm):
    s = np.asarray(state_deg_mm, dtype=np.float64)
    arm = ArmState(q=np.deg2rad(s[:7]), gripper=float(s[7]) * 1e-3, status={})
    return SensorSnapshot(tick=tick, t=tick / 30.0, arm=Stamped(arm, tick / 30.0, tick / 30.0, tick),
                          images={}, stale={})


def _sample(tick, raw_deg_mm, source=Source.POLICY):
    return TargetSample(tick=tick, target=target_from_deg_mm(raw_deg_mm), source=source, step=None,
                        model_action=None)


class Pipe:
    """新侧: shapers -> SafetyChain.default -> on_sent (= 控制循环 ④⑤⑥ 步, 每拍都下发)。"""

    def __init__(self, shapers, chain, baseline_deg_mm):
        self.shapers, self.chain = shapers, chain
        chain.reset(target_from_deg_mm(baseline_deg_mm))
        for sh in shapers:
            sh.reset()

    def intervene(self, ev, tick):
        for sh in self.shapers:
            if hasattr(sh, "on_intervention"):
                sh.on_intervention(ev, tick)

    def step(self, tick, raw_deg_mm, state_deg_mm):
        snap = _snap(tick, state_deg_mm)
        s = _sample(tick, raw_deg_mm)
        for sh in self.shapers:
            s = sh.apply(s, snap)
        safe = self.chain.apply(s.target, measured=snap.arm.value, dt_measured=1 / 30).target
        for sh in self.shapers:
            if hasattr(sh, "on_sent"):
                sh.on_sent(safe)
        return to_deg_mm(safe)


def chain_with_shapers(profile, names, sink=None):
    return [create_shaper(n, profile, sink) for n in names], SafetyChain.default(profile)


def _work(tr):
    work = tr.raw_deg_mm.astype(np.float64).copy()
    for col, idx in _BIAS_COLS:
        b = getattr(tr, col)
        if b is not None:
            work[:, idx] += np.asarray(b, dtype=np.float64)
    return work


def _chunks(raw):
    cs = [raw[i:i + H] for i in range(0, len(raw), H)]
    return [np.vstack([c, np.repeat(c[-1:], H - len(c), 0)]) for c in cs]


# ---------------------------------------------------------------- latch
@pytest.mark.skipif(not REAL_TRAJS, reason="no 08-13 traj npz (set REALSTACK_TRAJ_DIR)")
@pytest.mark.parametrize("npz", REAL_TRAJS, ids=[p.stem for p in REAL_TRAJS])
def test_latch_matches_legacy_filter_with_latch(npz):
    tr = load_legacy_traj(npz)
    state = tr.state_deg_mm.astype(np.float64)
    legacy = LegacySafetyFilter(control_hz=30.0, use_latch=True)
    legacy.reset_baseline(state[0])
    shapers, chain = chain_with_shapers(load_profile("bench_ref"), ["gripper_latch"])
    pipe = Pipe(shapers, chain, state[0])
    work = _work(tr)
    for k in range(len(tr)):
        want = legacy.filter(work[k], state_gripper_mm=state[k, 7])
        got = pipe.step(k, work[k], state[k])
        np.testing.assert_allclose(got, want, atol=1e-4, err_msg=f"{npz.name} frame {k}")


def test_latch_out_of_range_gripper_frames():
    """raw 夹爪 -5mm / 130mm / 14.9mm 混合 (越界值先截断再比阈值), 与旧代码逐帧一致, 并确实触发过 latch。"""
    grips = ([40, -5, 130, -5, -5, -5] + [60] * 20 + [14.9] * 3 + [130] * 100 + [-5] * 4 + [70] * 5
             + [14.9, 14.9, 130, 14.9, 14.9, 14.9] + [100] * 10)
    states = [40.0] * len(grips)
    states[60] = 5.0  # 一次实测 < 8mm -> 提前释放
    legacy = LegacySafetyFilter(control_hz=30.0, use_latch=True)
    legacy.reset_baseline(HOME)
    sink = ListSink()
    shapers, chain = chain_with_shapers(load_profile("bench_ref"), ["gripper_latch"], sink)
    pipe = Pipe(shapers, chain, HOME)
    outs = []
    for k, (g, sg) in enumerate(zip(grips, states)):
        raw = HOME.copy(); raw[7] = g
        st = HOME.copy(); st[7] = sg
        want = legacy.filter(raw, state_gripper_mm=sg)
        got = pipe.step(k, raw, st)
        np.testing.assert_allclose(got, want, atol=1e-4, err_msg=f"frame {k} raw {g}")
        outs.append(got[7])
    assert any(o == 0.0 and g == 130 for o, g in zip(outs, grips))  # latch 在 raw=130 时仍保持 0mm
    assert any(e.kind == "shaper" and e.data["name"] == "gripper_latch" for e in sink.events)


# ---------------------------------------------------------------- hover / descend
def _hover_seq(n_move=20, n_still=63 + 80, grip=40.0):
    """先运动 (j1 每拍 +3°, 不静止), 再静止张爪 40mm (加 <2° 抖动)。"""
    rows = []
    for k in range(n_move):
        r = HOME.copy(); r[0] += 3.0 * k; r[7] = grip; rows.append(r)
    base = rows[-1].copy()
    rng = np.random.default_rng(0)
    for k in range(n_still):
        r = base.copy(); r[:7] += rng.uniform(-0.5, 0.5, 7); r[7] = grip; rows.append(r)
    return np.array(rows)


def _run_hover(descend_deg_mm=None, raws=None):
    raws = _hover_seq() if raws is None else raws
    legacy = LegacySafetyFilter(control_hz=30.0, use_latch=False, force_close_on_hover=True,
                                descend_target=None if descend_deg_mm is None else np.array(descend_deg_mm))
    legacy.reset_baseline(HOME)
    params = {} if descend_deg_mm is None else {"descend_target": [float(x) for x in descend_deg_mm]}
    prof = load_profile("bench_ref", [f"policy.shaper_params.hover_force_close={params}"])
    sink = ListSink()
    shapers, chain = chain_with_shapers(prof, ["hover_force_close"], sink)
    pipe = Pipe(shapers, chain, HOME)
    got, want = [], []
    prev_state = HOME.copy()
    for k, raw in enumerate(raws):
        w = legacy.filter(raw, state_gripper_mm=prev_state[7])
        g = pipe.step(k, raw, prev_state)
        np.testing.assert_allclose(g, w, atol=1e-4, err_msg=f"frame {k}")
        got.append(g); want.append(w)
        prev_state = np.asarray(w, dtype=np.float64)  # 臂"到位": 下一拍实测 = 本拍下发
    return np.array(got), sink


def test_hover_force_close_matches_legacy_synthetic():
    got, sink = _run_hover()
    closed = np.flatnonzero(got[:, 7] == 0.0)
    assert len(closed) > 0, "悬停 2 s 后应强制闭爪"
    assert closed[0] >= 20 + 59  # 静止 60 帧才触发
    assert np.all(got[closed[0]:, 7] == 0.0)  # 永久 hold
    assert any(e.kind == "shaper" and e.data["name"] == "hover_force_close" for e in sink.events)


def test_descend_matches_legacy_synthetic():
    # 目标须在关节限位内: 旧代码下扎段在限位之后写入, 会越过限位 (j7 > 90°); 新栈下扎目标仍过安全链, 见下一个测试
    tgt = HOME.copy(); tgt[1] += 8.0; tgt[3] = 110.0; tgt[6] = 85.0; tgt[7] = 15.0
    raws = _hover_seq(n_still=63 + 150)
    got, _ = _run_hover(descend_deg_mm=tgt, raws=raws)
    steps = np.abs(np.diff(got[:, :7], axis=0))
    trig = 20 + 60
    assert steps[trig:].max() <= 1.5 + 1e-6  # 下扎 ramp <= 1.5°/拍
    np.testing.assert_allclose(got[-1, :7], tgt[:7], atol=1e-4)  # 到位
    assert got[-1, 7] == pytest.approx(15.0, abs=1e-4)          # 闭到 target[7]
    assert got[trig + 1:trig + 5, 7].min() >= 45.0 - 1e-6       # 下扎中保持张爪


def test_descend_target_beyond_limits_raises_config_error():
    """旧代码下扎可越过关节限位 (j7 目标 100.9° 时下发 91.5°); 新栈构造时直接拒绝, 报出关节/值/限位。"""
    from realstack.core.errors import ConfigError
    tgt = HOME.copy(); tgt[1] = -95.0; tgt[3] = 110.0; tgt[6] = 100.9; tgt[7] = 15.0
    prof = load_profile("bench_ref", [f"policy.shaper_params.hover_force_close={{descend_target: {[float(x) for x in tgt]}}}"])
    with pytest.raises(ConfigError, match=r"j7=100\.900.*\[-90\.000, 90\.000\]"):
        create_shaper("hover_force_close", prof, None)


def test_descend_blocked_backstop_closes_at_reached_pose():
    """目标在限位内但下发目标不前进 (模拟被安全链截住): 15 拍后上报 descend_blocked 并在当前位姿闭爪。"""
    tgt = HOME.copy(); tgt[1] = -95.0; tgt[3] = 110.0; tgt[6] = 85.0; tgt[7] = 15.0
    prof = load_profile("bench_ref")
    sink = ListSink()
    from realstack.config.calib import load_joint_limits
    sh = HoverForceClose(control_hz=30.0, descend_target=[float(x) for x in tgt],
                         joint_limits_rad=load_joint_limits(prof.safety.joint_limits_file), sink=sink)
    sh.reset()
    stuck = HOME.copy(); stuck[3] = 120.0; stuck[6] = 89.0; stuck[7] = 40.0
    stuck_t = target_from_deg_mm(stuck)
    sh.on_sent(stuck_t)
    outs = []
    for k in range(60 + 40):
        out = sh.apply(_sample(k, stuck), _snap(k, stuck))
        outs.append(to_deg_mm(out.target))
        sh.on_sent(stuck_t)  # 下发目标永远不前进
    assert sh.active and sh.descend_done
    blocked = [e for e in sink.events if e.data["what"] == "descend_blocked"]
    assert len(blocked) == 1
    k_b = blocked[0].tick
    assert k_b == 60 + 15  # 触发拍 59, 第 60 拍起下扎, 再 15 拍不前进
    np.testing.assert_allclose(outs[-1][:7], stuck[:7], atol=1e-9)  # 在当前位姿保持
    assert outs[-1][7] == pytest.approx(15.0)                       # 闭爪
    assert all(o[7] >= 45.0 - 1e-9 for o in outs[60:k_b])            # 受阻前仍张爪下扎


def test_hover_on_resume_cancels_descend():
    tgt = HOME.copy(); tgt[3] = 110.0; tgt[6] = 85.0; tgt[7] = 15.0
    sh = HoverForceClose(control_hz=30.0, descend_target=[float(x) for x in tgt])
    sh.reset()
    still = HOME.copy(); still[7] = 40.0
    for k in range(65):
        sh.apply(_sample(k, still), _snap(k, still))
    assert sh.active
    sh.on_resume(65)
    assert not sh.active and not sh.descend_done and sh._count == 0
    s = _sample(66, still)
    assert sh.apply(s, _snap(66, still)) is s


# ---------------------------------------------------------------- intervention bias
KEY_SCRIPT = {5: "k", 6: "k", 12: "u", 20: "c", 30: "r", 31: "i", 33: "o", 40: "n", 41: "m", 42: "m",
              50: "j", 51: "j", 52: "j", 70: "r"}


def test_intervention_bias_matches_legacy_b():
    rng = np.random.default_rng(1)
    raws = np.array([HOME + np.r_[rng.uniform(-1, 1, 7), 40.0 + 20 * rng.uniform(-1, 1)] for _ in range(90)])
    lf = LegacySafetyFilter(control_hz=30.0, use_latch=False)
    lf.reset_baseline(HOME)
    leg = LegacyInterventionB()
    shapers, chain = chain_with_shapers(load_profile("bench_ref"), ["intervention_bias"])
    pipe = Pipe(shapers, chain, HOME)
    st = HOME.copy()
    saw_ramp = False
    for k, raw in enumerate(raws):
        if k in KEY_SCRIPT:
            key = KEY_SCRIPT[k]
            leg.press(key)
            pipe.intervene(InterventionEvent(t=k / 30, key=key, action=KEY_ACTION[key]), k)
        want, bias_app, _ = leg.apply(raw, st[7], lf)
        got = pipe.step(k, raw, st)
        np.testing.assert_allclose(got, want, atol=1e-4, err_msg=f"frame {k}")
        saw_ramp |= abs(bias_app["j7"]) == 3.0 or abs(bias_app["j4"]) == 3.0
        st = np.asarray(want, dtype=np.float64)
    assert saw_ramp


_REF = [p for p in REAL_TRAJS if p.stem.endswith("_ref")]


@pytest.mark.skipif(not _REF, reason="no 08-13 ref traj npz (set REALSTACK_TRAJ_DIR)")
def test_intervention_bias_through_control_loop(tmp_path):
    """走整条 ControlLoop (run.assemble_loop 按名字建 shaper; loop 第②步分发干预事件)。"""
    tr = load_legacy_traj(_REF[0])
    n = min(len(tr), 120)
    state = tr.state_deg_mm.astype(np.float64)
    lf = LegacySafetyFilter(control_hz=30.0, use_latch=False)
    lf.reset_baseline(state[0])
    leg = LegacyInterventionB()
    want = []
    for k in range(n - 1):
        if k in KEY_SCRIPT:
            leg.press(KEY_SCRIPT[k])
        want.append(leg.apply(tr.raw_deg_mm[k], state[k, 7], lf)[0])
    want = np.array(want)

    class Scripted:
        def __init__(self):
            self.k = 0

        def poll(self):
            key = KEY_SCRIPT.get(self.k)
            self.k += 1
            return [] if key is None else [InterventionEvent(t=0.0, key=key, action=KEY_ACTION[key])]

    prof = load_profile("bench_ref", ["policy.shapers=[intervention_bias]"])
    loop = build_replay_loop(tr, FakePolicyClient(_chunks(tr.raw_deg_mm)), profile=prof, root=tmp_path,
                             intervention=Scripted())
    assert [type(s) for s in loop.parts.shapers] == [InterventionBias]
    assert loop.run(max_steps=n - 1) == "ok"
    sent = np.array([c[1] for c in loop.parts.hub.arm.commands if c[0] == "move_j"])
    grip = np.array([c[1] for c in loop.parts.hub.gripper.commands if c[0] == "write"][1:]) * 1000.0
    np.testing.assert_allclose(np.rad2deg(sent), want[:, :7], atol=1e-3)
    np.testing.assert_allclose(grip, want[:, 7], atol=1e-3)


# ---------------------------------------------------------------- loop hooks / config / defaults
def test_loop_calls_on_sent_and_on_intervention(tmp_path):
    from realstack.tests.test_loop import ScriptedIntervention, _chunk, _make

    class Probe:
        def __init__(self):
            self.sent, self.evs, self.resets = [], [], 0

        def reset(self):
            self.resets += 1

        def apply(self, sample, snap):
            return sample

        def on_sent(self, t):
            self.sent.append(t)

        def on_intervention(self, ev, tick):
            self.evs.append((ev.action, tick))

    loop, arm, _, _ = _make([_chunk()] * 4, intervention=ScriptedIntervention({2: ["bias:j7:+"]}))
    probe = Probe()
    loop.parts.shapers.append(probe)
    loop.run(max_steps=10)
    moves = [c[1] for c in arm.commands if c[0] == "move_j"]
    assert len(probe.sent) == len(moves) == 10
    np.testing.assert_allclose(np.asarray(probe.sent[-1].q), moves[-1])
    assert probe.evs == [("bias:j7:+", 2)]


def test_hold_source_passes_through_untouched():
    prof = load_profile("bench_ref")
    snap = _snap(0, HOME)
    for name in ("gripper_latch", "hover_force_close", "intervention_bias"):
        sh = create_shaper(name, prof, None)
        sh.reset()
        if name == "intervention_bias":
            sh.on_intervention(InterventionEvent(0.0, "c", "force_close"))
            sh.on_intervention(InterventionEvent(0.0, "k", "bias:j7:+"))
        raw = HOME.copy(); raw[7] = 5.0
        for k in range(5):
            s = _sample(k, raw, source=Source.HOLD)
            assert sh.apply(s, snap) is s


def test_shaper_params_config_and_registry():
    tgt = [0, -90, 0, 100, 0, 0, 90, 15]
    prof = load_profile("bench_ref", [f"policy.shaper_params.hover_force_close.descend_target={tgt}",
                                      "policy.shaper_params.latch.hold_s=1.0"])
    hv = create_shaper("hover_force_close", prof, None)
    assert isinstance(hv.descend_target, JointTarget)
    np.testing.assert_allclose(hv.descend_target.q, np.deg2rad(tgt[:7]))
    assert hv.descend_target.gripper == pytest.approx(0.015)
    la = create_shaper("gripper_latch", prof, None)
    assert isinstance(la, GripperLatch) and la.hold_frames == 30
    assert isinstance(shaper_registry.create("hover_force_close", control_hz=30.0), HoverForceClose)
    for name in ("ref", "bench_ref", "bench_pi05", "bench_act"):
        p = load_profile(name)
        assert p.policy.shapers == [] and p.policy.shaper_params.latch == {}
    with pytest.raises(Exception):
        load_profile("bench_ref", ["policy.shaper_params.latchh={}"])


def test_shapers_default_off_keeps_parity(tmp_path):
    if not _REF:
        pytest.skip("no 08-13 ref traj npz")
    tr = load_legacy_traj(_REF[0])
    loop = build_replay_loop(tr, FakePolicyClient(_chunks(tr.raw_deg_mm)), profile=load_profile("bench_ref"),
                             root=tmp_path)
    assert loop.parts.shapers == []
    assert loop.run(max_steps=len(tr) - 1) == "ok"
    sent = np.array([c[1] for c in loop.parts.hub.arm.commands if c[0] == "move_j"])
    state = tr.state_deg_mm.astype(np.float64)
    lf = LegacySafetyFilter(control_hz=30.0, use_latch=False)
    lf.reset_baseline(state[0])
    want = np.stack([lf.filter(tr.raw_deg_mm[k], state_gripper_mm=state[k, 7]) for k in range(len(sent))])
    np.testing.assert_allclose(np.rad2deg(sent), want[:, :7], atol=1e-3)


def test_radian_defaults():
    hv = HoverForceClose(control_hz=30.0)
    assert hv.still_rad == pytest.approx(math.radians(2.0)) and hv.trigger_frames == 60
    ib = InterventionBias()
    assert ib.step_rad == pytest.approx(math.radians(5.0)) and ib.ramp_rad == pytest.approx(math.radians(3.0))


# ---------------------------------------------------------------- HOLD -> resume (ruling P2-R2)
def test_resume_keeps_intervention_intent_and_ramps_continuously():
    from realstack.tests.test_loop import ScriptedIntervention, _chunk, _make
    script = {1: ["bias:j7:+"], 2: ["bias:j7:+"], 3: ["hold"], 5: ["force_close"], 8: ["resume"]}
    loop, arm, _, rec = _make([_chunk(deg=0.0)] * 6, intervention=ScriptedIntervention(script))
    ib = InterventionBias(step_rad=math.radians(4.5), sink=rec)  # 两次按键 -> 目标 9°
    loop.parts.shapers.append(ib)
    loop.run(max_steps=14)
    j7 = np.rad2deg(np.array([c[1] for c in arm.commands if c[0] == "move_j"])[:, 6])
    assert np.abs(np.diff(j7)).max() <= 3.0 + 1e-6  # 恢复不跳变
    assert j7[-1] == pytest.approx(9.0, abs=1e-6)
    # HOLD 前已叠到 6°, 恢复后从 6° 继续 ramp (不归零)
    assert ib.bias_tgt["j7"] == pytest.approx(math.radians(9.0))
    assert ib.force_grip == 0.0  # HOLD 期间按的 force_close 恢复后仍有效
    writes = [c[1] for c in loop.parts.hub.gripper.commands if c[0] == "write"]
    assert writes[-1] == 0.0
    ev = [e for e in rec.events if e.kind == "shaper" and e.data["what"] == "resume"]
    assert len(ev) == 1 and ev[0].tick == 8 and ev[0].data["force_grip"] == 0.0
    assert ev[0].data["bias_app"]["j7"] == pytest.approx(math.radians(6.0))
    bt = [e for e in rec.events if e.kind == "shaper" and e.data["what"] == "bias_target"]
    assert [e.tick for e in bt] == [1, 2]  # 事件带当拍 tick


def test_latch_on_resume_resets_counters():
    prof = load_profile("bench_ref")
    la = create_shaper("gripper_latch", prof, None)
    la.reset()
    low = HOME.copy(); low[7] = 5.0
    st = HOME.copy(); st[7] = 40.0
    for k in range(2):
        la.apply(_sample(k, low), _snap(k, st))
    la.on_resume(2)
    assert la._below == 0
    out = la.apply(_sample(3, low), _snap(3, st))  # 只算 1 拍, 不触发
    assert la._remaining == 0 and out.target.gripper == pytest.approx(0.005)
    for k in range(4, 6):
        la.apply(_sample(k, low), _snap(k, st))
    assert la._remaining > 0
    la.on_resume(6)
    assert la._remaining == 0

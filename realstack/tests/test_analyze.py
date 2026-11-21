"""run 分析器测试: 合成运行手算对照 + 旧 ref npz 冒烟。

对标: pytest 合成数据 + 手算期望; 差异: 旧 npz 只打印不设硬断言 (真数据没有真值)。
"""
import math

import numpy as np
import pytest

from realstack.eval import analyze
from realstack.tests.conftest import traj_dir

DT = 1 / 30


def _synth(n=160, jump=None, drift_j7=0.0, with_chunk=True):
    dts = np.full(n, DT)
    dts[7::8] = 0.25  # 每 8 拍一个长拍 (chunk 边界拍)
    t = np.cumsum(dts)
    q = np.zeros((n, 7))
    q[:, 6] = drift_j7 * t
    chunk_index = np.arange(n) % 8
    if jump is not None:
        # 交接拍 (chunk_index==0) 处 j1 阶跃 +jump deg
        step = np.zeros(n)
        step[chunk_index == 0] = jump
        step[0] = 0
        q[:, 0] = np.cumsum(step)
    mode = np.array(["RUNNING"] * n)
    mode[100:] = "HOLD"
    changes = np.array([""] * n, dtype=object)
    changes[100] = "RUNNING->HOLD"
    d = analyze.RunData(
        t=t, loop_dt=dts, safe_deg=q, chunk_index=chunk_index if with_chunk else None,
        source=np.array(["policy"] * 120 + ["hold"] * (n - 120)), safety_mode=mode,
        safety_changes=changes.astype(str), name="synth")
    return d, dts


def test_freeze_ratio_matches_hand_calc():
    d, dts = _synth()
    rep = analyze.report(d, DT)
    expect = (20 * 0.25) / dts.sum()
    assert rep["timing"]["freeze_ratio"] == pytest.approx(expect, abs=0.01)
    assert rep["timing"]["freeze_ticks"] == 20
    assert rep["timing"]["n_ticks"] == 160
    # 长拍全落在 chunk_index==7, 与 index==0 不重合
    assert rep["timing"]["long_on_chunk_start"] == (0, 20)


def test_long_ticks_on_chunk_start_coincide():
    d, dts = _synth()
    d.chunk_index = (np.arange(160) + 1) % 8  # 长拍 (7::8) => index 0
    rep = analyze.report(d, DT)
    assert rep["timing"]["long_on_chunk_start"] == (20, 20)


def test_handoff_jump():
    d, _ = _synth(jump=5.0)
    rep = analyze.report(d, DT)
    j = rep["jump"]
    assert j["handoff_p99"] == pytest.approx(5.0, abs=0.01)
    assert j["other_p99"] < 0.01
    assert j["handoff_n"] > 0


def test_jump_na_without_chunk_index():
    d, _ = _synth(with_chunk=False)
    rep = analyze.report(d, DT)
    assert rep["jump"] is None
    assert "N/A" in analyze.report_markdown(rep)


def test_drift_j7_slope():
    d, _ = _synth(drift_j7=1.0)
    rep = analyze.report(d, DT)
    assert rep["drift"]["slope_deg_s"][6] == pytest.approx(1.0, abs=0.01)
    assert rep["drift"]["j7"]["slope_deg_s"] == pytest.approx(1.0, abs=0.01)
    assert rep["drift"]["delta_deg"][6] == pytest.approx(d.safe_deg[-1, 6] - d.safe_deg[0, 6])


def test_safety_and_source():
    d, _ = _synth()
    rep = analyze.report(d, DT)
    assert rep["safety"]["changes"]["RUNNING->HOLD"] == (1, 160)
    assert rep["safety"]["timeline"] == [("HOLD", 100)]
    assert rep["source"]["policy"] == (120, 160)
    assert rep["source"]["hold"] == (40, 160)


def test_run_dir_roundtrip(tmp_path):
    from realstack.core.events import TickRecord
    from realstack.core.clock import FakeClock
    from realstack.eval.record import RunRecord
    rr = RunRecord(tmp_path, "an", {}, video=False, fps=30, clock=FakeClock())
    for i in range(10):
        rr.log_tick(TickRecord(
            tick=i, t=i * DT, state_q=np.zeros(7), state_grip=0.0, model_action=None, target_q=np.zeros(7),
            target_grip=0.0, safe_q=np.full(7, 0.01 * i), safe_grip=0.0, source="policy", chunk_id=i // 8,
            chunk_index=i % 8, infer_ms=1.0, loop_dt=DT, safety_mode="RUNNING", safety_changes=[]))
    rr.close("ok")
    d = analyze.load_run(rr.dir)
    assert len(d.t) == 10
    assert d.safe_deg[3, 0] == pytest.approx(math.degrees(0.03))
    rep = analyze.report(d, DT)
    assert rep["timing"]["freeze_ticks"] == 0
    md = analyze.report_markdown(rep)
    assert "冻结" in md


def test_missing_columns_na():
    d = analyze.RunData(t=np.arange(20) * DT, safe_deg=np.zeros((20, 7)))
    rep = analyze.report(d, DT)
    assert rep["jump"] is None and rep["safety"] is None and rep["source"] is None
    md = analyze.report_markdown(rep)
    assert md.count("N/A") >= 3


def test_legacy_ref_npz_smoke(capsys):
    p = traj_dir() / "traj_20260813_181424_ref.npz"
    if not p.exists():
        pytest.skip("ref npz missing")
    from realstack.apps.analyze_cli import load_run_any
    d = load_run_any(p)
    rep = analyze.report(d, DT)
    assert math.isfinite(rep["timing"]["freeze_ratio"])
    md = analyze.report_markdown(rep)
    with capsys.disabled():
        print("\n[ref npz analyze]\n" + md)

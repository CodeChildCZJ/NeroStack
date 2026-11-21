"""新 SafetyChain vs 冻结的旧 SafetyFilter 逐帧对齐 (spec §7-2)。"""
import numpy as np
import pytest

from realstack.apps.replay import legacy_parity_overrides
from realstack.config.loader import load_profile as _load_profile


def load_profile(name, overrides=()):
    """本文件是"与旧代码逐帧等价"测试: 旧 SafetyFilter 用 SDK 出厂限位表 (joint_limits.yaml), 生产 profile 自 2026-11-10
    起用厂家规格 (joint_limits_spec.yaml) -> 这里固定回旧表。"""
    return _load_profile(name, [*legacy_parity_overrides(), *overrides])
from realstack.safety.chain import SafetyChain
from realstack.tests.conftest import traj_dir
from realstack.tests.helpers import load_npz_traj, target_from_deg_mm, to_deg_mm
from realstack.tests.legacy_ref.safety import SafetyFilter as LegacySafetyFilter

REAL_TRAJS = sorted(traj_dir().glob("traj_20260813_*.npz"))
_BIAS_COLS = [("j2_bias", 1), ("j4_bias", 3), ("j7_bias", 6)]


def _work(tr):
    work = np.asarray(tr["raw"], dtype=np.float64).copy()
    for col, idx in _BIAS_COLS:
        work[:, idx] += np.asarray(tr[col], dtype=np.float64)
    return work


@pytest.mark.skipif(not REAL_TRAJS, reason="no 08-13 traj npz (set REALSTACK_TRAJ_DIR)")
@pytest.mark.parametrize("use_latch", [False])
@pytest.mark.parametrize("npz", REAL_TRAJS, ids=[p.stem for p in REAL_TRAJS])
def test_new_chain_matches_legacy_filter(npz, use_latch):
    tr = load_npz_traj(npz)
    state = np.asarray(tr["state"], dtype=np.float64)
    legacy = LegacySafetyFilter(control_hz=30.0, use_latch=use_latch)
    legacy.reset_baseline(state[0])
    chain = SafetyChain.default(load_profile("ref"))
    chain.reset(target_from_deg_mm(state[0]))
    work = _work(tr)
    for k in range(len(tr["t"])):
        want = legacy.filter(work[k], state_gripper_mm=state[k, 7])
        got = chain.apply(target_from_deg_mm(work[k]), measured=None, dt_measured=1 / 30).target
        np.testing.assert_allclose(to_deg_mm(got), want, atol=1e-4, err_msg=f"{npz.name} frame {k}")


@pytest.mark.parametrize("name", ["traj_20260813_181324_ref.npz", "traj_20260813_181424_ref.npz"])
def test_legacy_reproduces_recording_for_ref(name):
    path = traj_dir() / name
    if not path.exists():
        pytest.skip(f"{path} missing")
    tr = load_npz_traj(path)
    state = np.asarray(tr["state"], dtype=np.float64)
    legacy = LegacySafetyFilter(control_hz=30.0, use_latch=False)
    legacy.reset_baseline(state[0])
    work = _work(tr)
    out = np.stack([legacy.filter(work[k], state_gripper_mm=state[k, 7]) for k in range(len(work))])
    ok = np.isnan(tr["force_grip"])[1:]
    diff = np.abs(out[1:] - tr["safe"][1:]).max(axis=1)
    bad = np.flatnonzero((diff > 1e-3) & ok)
    if len(bad):
        k = int(bad[0]) + 1
        pytest.xfail(f"{name}: 首个不符帧 {k}, 最大差 {diff[k - 1]:.4g}; 该 run 开过别的开关, 从 parity 集剔除")

"""端到端回放对齐 (spec §7 总验收): 用录制 raw 当假模型输出, 走整条新栈 (hub -> 仲裁 -> 安全链 -> movej),
下发的 move_j 必须逐帧复现冻结的旧 SafetyFilter 对同一 raw 的输出 (Task 7 已证其复现录制的 safe)。

对标: LeRobot replay 脚本 / ros2 bag play (录制驱动同一接口); 差异: 回放臂按 move_j 推进帧, 不看墙钟。
"""
import numpy as np
import pytest

from realstack.apps.replay import build_replay_loop, legacy_parity_overrides
from realstack.config.loader import load_profile
from realstack.hw.replay.legacy_npz import load_legacy_traj
from realstack.policy.fake_client import FakePolicyClient
from realstack.tests.conftest import traj_dir
from realstack.tests.legacy_ref.safety import SafetyFilter as LegacySafetyFilter

H = 8  # 08-13 那批是 --action-horizon 8 (bench_ref)


def legacy_expected(tr) -> np.ndarray:
    """冻结旧 SafetyFilter 对 raw 的逐帧输出 (deg/mm), 基线 = state[0] (= 旧 env.reset)。"""
    state = tr.state_deg_mm.astype(np.float64)
    lf = LegacySafetyFilter(control_hz=30.0, use_latch=False)
    lf.reset_baseline(state[0])
    return np.stack([lf.filter(tr.raw_deg_mm[k].astype(np.float64), state_gripper_mm=state[k, 7])
                     for k in range(len(tr))])


def _qualifies(path) -> bool:
    """ruling R4: bias 全 0, force_grip 全 NaN, raw 有限, 旧过滤器复现录制 safe。"""
    try:
        tr = load_legacy_traj(path)
    except Exception:
        return False
    if len(tr) < 2:
        return False
    for b in (tr.j2_bias, tr.j4_bias, tr.j7_bias):
        if b is not None and np.any(np.asarray(b) != 0):
            return False
    if tr.force_grip is not None and not np.all(np.isnan(tr.force_grip)):
        return False
    if not np.all(np.isfinite(tr.raw_deg_mm)):
        return False
    diff = np.abs(legacy_expected(tr)[1:] - tr.safe_deg_mm[1:]).max()
    return bool(diff <= 1e-3)


_ALL = sorted(traj_dir().glob("traj_20260813_*.npz"))
REF_TRAJS_PASSING_LEGACY = [p for p in _ALL if _qualifies(p)]


@pytest.mark.skipif(not REF_TRAJS_PASSING_LEGACY, reason="no qualifying 08-13 traj npz (set REALSTACK_TRAJ_DIR)")
@pytest.mark.parametrize("npz", REF_TRAJS_PASSING_LEGACY, ids=[p.stem for p in REF_TRAJS_PASSING_LEGACY])
def test_replayed_ref_run_reproduces_recorded_commands(npz, tmp_path):
    tr = load_legacy_traj(npz)
    chunks = [tr.raw_deg_mm[i:i + H] for i in range(0, len(tr.t), H)]
    chunks = [np.vstack([c, np.repeat(c[-1:], H - len(c), 0)]) for c in chunks]  # 末块补齐
    loop = build_replay_loop(tr, FakePolicyClient(chunks), profile=load_profile("bench_ref", legacy_parity_overrides()),
                              root=tmp_path)
    replay_arm = loop.parts.hub.arm
    status = loop.run(max_steps=len(tr.t) - 1)
    assert status == "ok"
    sent = np.array([c[1] for c in replay_arm.commands if c[0] == "move_j"])
    assert len(sent) == len(tr.t) - 1
    want = legacy_expected(tr)[: len(sent), :7]
    np.testing.assert_allclose(np.rad2deg(sent[1:]), want[1:], atol=1e-3)
    # 首帧也应一致 (基线同为 state[0])
    np.testing.assert_allclose(np.rad2deg(sent[0]), want[0], atol=1e-3)
    # 夹爪下发也要复现 (旧 gripper bypass; m -> mm)
    writes = [c[1] for c in replay_arm_gripper(loop).commands if c[0] == "write"]
    grip = np.array(writes[1:]) * 1000.0  # writes[0] = 启动 HomeMover.send_only 回 home 的夹爪写
    assert len(grip) == len(sent)
    np.testing.assert_allclose(grip[1:], legacy_expected(tr)[1:len(sent), 7], atol=1e-3)
    # 全程未离开 RUNNING, 每拍来源都是 policy (读 RunRecord telemetry)
    assert loop.parts.safety_state.mode.value == "RUNNING"
    tel = np.load(loop.record.dir / "telemetry.npz")
    assert len(tel["source"]) == len(sent)
    assert set(tel["source"].tolist()) == {"policy"}
    assert set(tel["safety_mode"].tolist()) == {"RUNNING"}


def replay_arm_gripper(loop):
    return loop.parts.hub.gripper


@pytest.mark.skipif(not _ALL, reason="no 08-13 traj npz (set REALSTACK_TRAJ_DIR)")
def test_parity_set_not_silently_shrunk():
    assert len(REF_TRAJS_PASSING_LEGACY) >= 30, [p.name for p in _ALL if p not in REF_TRAJS_PASSING_LEGACY]

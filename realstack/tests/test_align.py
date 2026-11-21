"""每拍多流时间戳 + align-check 测试 (FakeCamera + FakeClock 跑完整控制循环 -> RunRecord -> align.check)。

对标: ROS message_filters ApproximateTime 的"报告各流时间差"; 差异: 离线读 telemetry.npz 统计, 不在线配对。
"""
from dataclasses import replace

import numpy as np
import pytest

from realstack.apps.run import assemble_loop
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.core.events import TickRecord
from realstack.eval import align
from realstack.eval.legacy_export import to_legacy_traj
from realstack.eval.record import RunRecord
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.perception.hub import SensorHub
from realstack.policy.fake_client import FakePolicyClient

H = 8
SLOW = 0.050


class SlowCamera(FakeCamera):
    """t_capture 比真实读出时刻早 SLOW 秒 (= 管线慢 50 ms)。"""

    def read(self):
        s = super().read()
        return replace(s, t_capture=s.t_capture - SLOW)


def _chunk():
    c = np.zeros((H, 8), np.float32)
    c[:, 7] = 40.0
    return c


def _run(tmp_path, n=40, wrist_cls=SlowCamera, latency=None, stall_wrist_at=None, tag="al"):
    clock = FakeClock(100.0)
    prof = load_profile("bench_ref")
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = {"high": FakeCamera(name="high", clock=clock), "wrist": wrist_cls(name="wrist", clock=clock)}
    for c in cams.values():
        c.open()
    rr = RunRecord(tmp_path, tag, {}, video=False, fps=30.0, clock=clock)
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=FakePolicyClient([_chunk()], clock=clock),
                         clock=clock, record=rr, probe=False)
    if latency is not None:
        loop.parts.hub.camera_latency_s = dict(latency)
    if stall_wrist_at is not None:
        orig = loop._tick

        def tick(k, dt, t0):
            if k == stall_wrist_at:
                cams["wrist"].stall()
            orig(k, dt, t0)

        loop._tick = tick
    assert loop.run(max_steps=n) == "ok"
    return rr.dir


def test_npz_has_stamp_and_seq_columns(tmp_path):
    d = np.load(_run(tmp_path) / "telemetry.npz")
    for k in ("stamp_arm", "stamp_cam_high", "stamp_cam_wrist", "seq_cam_high", "seq_cam_wrist"):
        assert k in d.files
    assert d["seq_cam_high"].dtype == np.int64
    np.testing.assert_allclose(d["stamp_cam_high"] - d["stamp_cam_wrist"], SLOW, atol=1e-9)
    assert np.all(np.diff(d["seq_cam_high"]) == 1)


def test_check_reports_high_wrist_offset_about_50ms(tmp_path):
    rep = align.check(_run(tmp_path))
    assert rep["available"] is True
    assert rep["pairs"]["cam_high-cam_wrist"]["median_ms"] == pytest.approx(50.0, abs=0.5)
    assert rep["streams"]["cam_wrist"]["median_ms"] - rep["streams"]["cam_high"]["median_ms"] == pytest.approx(
        50.0, abs=0.5)
    for k in ("median_ms", "p90_ms", "p99_ms", "max_ms"):
        assert k in rep["streams"]["arm"]
    assert rep["stale"]["cam_high"]["k"] == 0
    assert rep["stale"]["cam_high"]["n"] == 39


def test_calibrated_latency_is_used_as_stamp(tmp_path):
    rep = align.check(_run(tmp_path, latency={"high": SLOW}))  # high 也减 50 ms -> 两路对齐
    assert rep["pairs"]["cam_high-cam_wrist"]["median_ms"] == pytest.approx(0.0, abs=0.5)


def test_stale_rate_from_repeated_seq(tmp_path):
    rep = align.check(_run(tmp_path, n=40, wrist_cls=FakeCamera, stall_wrist_at=30))
    st = rep["stale"]["cam_wrist"]
    assert (st["k"], st["n"]) == (10, 39)  # tick30 起 wrist 冻帧 -> tick30..39 seq 与上一拍相同
    assert st["rate"] == pytest.approx(10 / 39)
    assert rep["stale"]["cam_high"]["k"] == 0
    assert rep["frame_interval"]["cam_high"]["median_ms"] == pytest.approx(1000 / 30, abs=0.5)


def test_old_run_without_stamps_is_unavailable(tmp_path):
    rr = RunRecord(tmp_path, "old", {}, video=False, fps=30.0, clock=FakeClock())
    for i in range(5):
        rr.log_tick(TickRecord(
            tick=i, t=i / 30, state_q=np.zeros(7), state_grip=0.0, model_action=None, target_q=np.zeros(7),
            target_grip=0.0, safe_q=np.zeros(7), safe_grip=0.0, source="policy", chunk_id=0, chunk_index=i,
            infer_ms=1.0, loop_dt=1 / 30, safety_mode="RUNNING", safety_changes=[]))
    rr.close("ok")
    assert "stamp_arm" not in np.load(rr.dir / "telemetry.npz").files
    assert align.check(rr.dir)["available"] is False


def test_missing_stamp_filled_nan_and_seq_minus_one(tmp_path):
    rr = RunRecord(tmp_path, "mix", {}, video=False, fps=30.0, clock=FakeClock())
    for i in range(4):
        r = TickRecord(
            tick=i, t=i / 30, state_q=np.zeros(7), state_grip=0.0, model_action=None, target_q=np.zeros(7),
            target_grip=0.0, safe_q=np.zeros(7), safe_grip=0.0, source="policy", chunk_id=0, chunk_index=i,
            infer_ms=1.0, loop_dt=1 / 30, safety_mode="RUNNING", safety_changes=[])
        if i >= 2:
            r.stamps = {"arm": i / 30, "cam_high": i / 30}
            r.seqs = {"cam_high": i}
        rr.log_tick(r)
    rr.close("ok")
    d = np.load(rr.dir / "telemetry.npz")
    assert np.isnan(d["stamp_arm"][:2]).all() and d["stamp_arm"][3] == pytest.approx(0.1)
    assert list(d["seq_cam_high"]) == [-1, -1, 2, 3]
    rep = align.check(rr.dir)
    assert rep["available"] is True and rep["stale"]["cam_high"]["n"] == 1


def test_empty_run_unavailable(tmp_path):
    rr = RunRecord(tmp_path, "e", {}, video=False, fps=30.0, clock=FakeClock())
    rr.close("ok")
    assert align.check(rr.dir)["available"] is False


def test_legacy_export_ignores_new_columns(tmp_path):
    run = _run(tmp_path / "a")
    d = dict(np.load(run / "telemetry.npz"))
    plain = {k: v for k, v in d.items() if not k.startswith(("stamp_", "seq_"))}
    assert len(plain) < len(d)
    run2 = tmp_path / "b" / run.name
    run2.mkdir(parents=True)
    (run2 / "meta.json").write_bytes((run / "meta.json").read_bytes())
    np.savez(run2 / "telemetry.npz", **plain)
    a, b = np.load(to_legacy_traj(run)), np.load(to_legacy_traj(run2))
    assert a.files == b.files
    for k in a.files:
        assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes()


def test_hub_stamps_helper_reuses_arm_t_capture_on_read_failure():
    from realstack.perception.hub import snapshot_stamps
    from realstack.safety.faults import FaultCounter
    from realstack.safety.state import SafetyState
    from realstack.core.events import ListSink
    clock = FakeClock(5.0)
    st = SafetyState(ListSink(), clock)
    arm = FakeArm(clock=clock)
    cam = FakeCamera(name="high", clock=clock)
    cam.open()
    hub = SensorHub(arm, FakeGripper(width0=0.04, clock=clock), {"high": cam}, clock,
                    arm_faults=FaultCounter("arm", 3, st), cam_faults={"high": FaultCounter("cam_high", 3, st)})
    s0 = hub.snapshot(0)
    clock.advance(0.1)
    arm.fail_reads = 1
    s1 = hub.snapshot(1)
    stamps, seqs = snapshot_stamps(s1)
    assert stamps["arm"] == pytest.approx(s0.arm.t_capture)   # 沿用上一值 -> 采集时刻也沿用
    assert stamps["cam_high"] == pytest.approx(5.1)
    assert seqs == {"cam_high": 2}


def test_cli_align_check(tmp_path, capsys):
    from realstack.apps.cli import main
    run = _run(tmp_path)
    assert main(["align-check", str(run)]) == 0
    out = capsys.readouterr().out
    assert "cam_high-cam_wrist" in out and "50.0" in out
    assert main(["align-check", str(tmp_path / "nope")]) == 2


def test_cli_align_check_old_run(tmp_path, capsys):
    from realstack.apps.cli import main
    rr = RunRecord(tmp_path, "old", {}, video=False, fps=30.0, clock=FakeClock())
    rr.close("ok")
    assert main(["align-check", str(rr.dir)]) == 0
    assert "不可用" in capsys.readouterr().out


def test_close_survives_ctrl_c_during_telemetry_write(tmp_path):
    """11-20 上机: 收尾时再按 Ctrl+C 打断 np.savez -> 整条 run 没 telemetry.npz。收尾期间推迟 SIGINT, 写完再补抛。"""
    import signal
    import pytest
    from realstack.eval import record as rec_mod
    rr = RunRecord(tmp_path, "sig", {}, video=False, fps=30.0, clock=FakeClock())
    orig = rr._write_npz

    def write_with_interrupt():
        signal.raise_signal(signal.SIGINT)      # 模拟收尾中第二次 Ctrl+C
        orig()
    rr._write_npz = write_with_interrupt
    with pytest.raises(KeyboardInterrupt):
        rr.close("interrupted")
    assert (rr.dir / "telemetry.npz").is_file() and (rr.dir / "meta.json").is_file()
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler   # handler 已还原
    assert rec_mod is not None

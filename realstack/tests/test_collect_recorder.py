"""EpisodeRecorder: 单拍规则 vs 冻结 legacy_record_tick, 生命周期 (= 旧 RecState), 线程节拍, 写盘器错误策略。

对标: legacy_ref/record_tick.py::legacy_record_tick (旧 _RecordThread 单拍) + 旧 RecorderController 状态机。
差异: 旧快照 (deg/mm, BGR) 由同一组 SI 值 / RGB 图按 realstack.core.units 换算得到 (写盘器边界换算的定义)。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from realstack.collect.base import (REASON_LEADER_GRIPPER_MISSING, CollectFrame, EmptyEpisodeError,
                                    FrameRejected)
from realstack.core.clock import FakeClock, MonotonicClock
from realstack.core.errors import CameraError, ContractError, HardwareReadError
from realstack.core.events import ListSink
from realstack.core.types import ArmState, Image, Stamped
from realstack.core.units import m2mm, rad2deg

H, W = 24, 32
DT = 1.0 / 30


# ----------------------------------------------------------------------------- fakes
class ScriptCam:
    """每次 read() 返回 self.cur (Stamped) ; cur None → CameraError (= 旧 snapshot None)。"""

    def __init__(self, name):
        self.name = name
        self.cur: Stamped | None = None

    def open(self):
        pass

    def close(self):
        pass

    def read(self):
        if self.cur is None:
            raise CameraError(f"{self.name}: no frame")
        return self.cur


class ScriptLeader:
    def __init__(self):
        self.cur: Stamped | None = None

    def read(self):
        if self.cur is None:
            raise HardwareReadError("leader stale")
        return self.cur


class ScriptFollower:
    def __init__(self):
        self.cur: ArmState | None = None

    def __call__(self):
        if self.cur is None:
            raise HardwareReadError("follower unreadable")
        return self.cur


class MemWriter:
    """内存写盘器: 与真写盘器同协议 (FrameRejected / EmptyEpisodeError / end 失败保留数据)。"""

    def __init__(self, fail_end=0, reject_leader_none=True):
        self.frames: list[CollectFrame] = []
        self.open = False
        self.begun: list[dict] = []
        self.ended: list[tuple] = []
        self.discards = 0
        self.fail_end = fail_end
        self.reject_leader_none = reject_leader_none
        self.threads: set[str] = set()
        self.on_end = None

    def begin(self, meta):
        assert not self.open
        self.open = True
        self.frames = []
        self.begun.append(dict(meta))

    def add(self, frame):
        self.threads.add(threading.current_thread().name)
        assert self.open
        if self.reject_leader_none and frame.leader.gripper is None:
            raise FrameRejected(REASON_LEADER_GRIPPER_MISSING)
        self.frames.append(frame)

    def end(self, outcome, extra=None):
        if self.on_end:
            self.on_end()
        if not self.frames:
            self.discard()
            raise EmptyEpisodeError("empty")
        if self.fail_end > 0:
            self.fail_end -= 1
            raise OSError("disk full")
        self.ended.append((outcome, dict(extra or {}), len(self.frames)))
        self.open = False
        return Path(f"ep{len(self.ended) - 1}")

    def discard(self):
        self.discards += 1
        self.frames = []
        self.open = False

    def finalize(self):
        return {}


def _img(i, salt=0):
    yy, xx = np.mgrid[0:H, 0:W]
    base = (xx * 3 + yy * 2 + i * 7 + salt) % 256
    return np.stack([base, (base + 80) % 256, 255 - base], -1).astype(np.uint8)


def _rig(writer=None, clock=None, sink=None, **kw):
    from realstack.collect.recorder import EpisodeRecorder
    cams = {"high": ScriptCam("high"), "wrist": ScriptCam("wrist")}
    leader, follower = ScriptLeader(), ScriptFollower()
    writer = writer or MemWriter()
    clock = clock or FakeClock(100.0)
    rec = EpisodeRecorder(cams, follower, leader, writer, clock, sink=sink, **kw)
    return SimpleNamespace(rec=rec, cams=cams, leader=leader, follower=follower, writer=writer, clock=clock)


def _arm(rng, grip=True):
    q = rng.uniform(-np.pi, np.pi, 7)
    return ArmState(q=q, gripper=float(rng.uniform(0, 0.08)) if grip else None, status={})


# ----------------------------------------------------------------------------- 200 拍逐拍对齐
def _scenario(n=200, seed=0):
    """每拍: (now, wrist(seq,t_cap)|None, high|None, leader ArmState|None, follower ArmState|None)。
    覆盖: 正常、相机缺、主/从缺、单路陈旧 (> 0.2 s)、恰好 0.2 s (不跳)、两路都无新 seq、一路新一路旧、从臂夹爪 None。"""
    rng = np.random.default_rng(seed)
    out = []
    ws = hs = 0
    tw = th = 100.0
    for k in range(n):
        now = 100.0 + k * DT
        r = rng.random()
        kind = ("normal" if r < 0.45 else "dup" if r < 0.58 else "one_new" if r < 0.68 else
                "w_stale" if r < 0.74 else "h_stale" if r < 0.79 else "edge_age" if r < 0.82 else
                "w_miss" if r < 0.86 else "h_miss" if r < 0.89 else "l_miss" if r < 0.93 else
                "f_miss" if r < 0.96 else "fg_none")
        if kind in ("normal", "w_miss", "h_miss", "l_miss", "f_miss", "fg_none"):
            ws, hs, tw, th = ws + 1, hs + 1, now - 0.01, now - 0.02
        elif kind == "one_new":
            hs, th = hs + 1, now - 0.005
        elif kind == "w_stale":
            hs, th = hs + 1, now
            tw = now - 0.25
        elif kind == "h_stale":
            ws, tw = ws + 1, now
            th = now - 0.21
        elif kind == "edge_age":
            ws, hs = ws + 1, hs + 1
            tw = th = now - 0.2          # 恰好 0.2: 旧规则 `> 0.2` 不跳
        wrist = None if kind == "w_miss" else (ws, tw)
        high = None if kind == "h_miss" else (hs, th)
        leader = None if kind == "l_miss" else _arm(rng)
        follower = None if kind == "f_miss" else _arm(rng, grip=kind != "fg_none")
        out.append((now, wrist, high, leader, follower, kind))
    return out


def _legacy_inputs(wrist, high, leader, follower, imgs):
    def snap(c, rgb):
        if c is None:
            return None
        return SimpleNamespace(rgb=np.ascontiguousarray(rgb[..., ::-1]), frame_idx=c[0], capture_ts=c[1])
    ls = None if leader is None else SimpleNamespace(
        joints_deg=[float(x) for x in rad2deg(leader.q)], gripper_mm=float(m2mm(leader.gripper)))
    fs = None if follower is None else SimpleNamespace(joints_deg=[float(x) for x in rad2deg(follower.q)])
    fg = None if follower is None or follower.gripper is None else float(m2mm(follower.gripper))
    return snap(wrist, imgs["wrist"]), snap(high, imgs["high"]), ls, fs, fg


def test_tick_matches_legacy_record_tick_200():
    from realstack.collect.writers.lerobot import LeRobotWriter
    from realstack.tests.legacy_ref.record_tick import legacy_record_tick
    r = _rig()
    r.rec.start(run_thread=False)
    last_w = last_h = -1
    kinds_seen, reasons_seen = set(), set()
    n_written = 0
    for k, (now, wrist, high, leader, follower, kind) in enumerate(_scenario()):
        imgs = {"wrist": _img(wrist[0] if wrist else 0, 1), "high": _img(high[0] if high else 0, 2)}
        r.cams["wrist"].cur = None if wrist is None else Stamped(Image(imgs["wrist"], "wrist"), wrist[1], now, wrist[0])
        r.cams["high"].cur = None if high is None else Stamped(Image(imgs["high"], "high"), high[1], now, high[0])
        r.leader.cur = None if leader is None else Stamped(leader, now - 0.003, now, k)
        r.follower.cur = follower
        got = r.rec.tick(now)
        lw, lh, ls, fs, fg = _legacy_inputs(wrist, high, leader, follower, imgs)
        reason, qpos, action, rgb_w, rgb_h = legacy_record_tick(lw, lh, ls, fs, fg, last_w, last_h, now)
        assert got == reason, (k, kind)
        kinds_seen.add(kind)
        reasons_seen.add(reason)
        if reason is None:
            last_w, last_h = lw.frame_idx, lh.frame_idx
            n_written += 1
            fr = r.writer.frames[-1]
            q16, a16 = LeRobotWriter.to_16(fr)
            np.testing.assert_array_equal(q16, qpos, err_msg=f"tick {k}")
            np.testing.assert_array_equal(a16, action, err_msg=f"tick {k}")
            np.testing.assert_array_equal(fr.wrist_rgb, rgb_w)
            np.testing.assert_array_equal(fr.high_rgb, rgb_h)
        assert len(r.writer.frames) == n_written
    assert reasons_seen == {None, "wrist_missing", "high_missing", "arm_missing", "cam_stale", "cam_dup"}
    assert len(kinds_seen) == 11
    sc = r.rec.skip_counts
    assert sum(sc.values()) + n_written == 200 == r.rec.tick_count
    assert r.rec.frame_count == n_written


def test_frame_rejected_counted_not_fatal_and_seq_consumed():
    r = _rig()
    rng = np.random.default_rng(1)
    r.rec.start(run_thread=False)
    for k in range(6):
        now = 100.0 + k * DT
        for nm in ("wrist", "high"):
            r.cams[nm].cur = Stamped(Image(_img(k), nm), now, now, k + 1)
        la = _arm(rng)
        if k in (2, 3):
            la = ArmState(q=la.q, gripper=None, status={})
        r.leader.cur = Stamped(la, now, now, k)
        r.follower.cur = _arm(rng)
        assert r.rec.tick(now) == (REASON_LEADER_GRIPPER_MISSING if k in (2, 3) else None)
    # 同一 seq 再来一拍: 被拒收的帧也已消耗 seq (= 旧: add 之前更新 last idx)
    assert r.rec.tick(100.0 + 6 * DT) == "cam_dup"
    assert r.rec.skip_counts == {REASON_LEADER_GRIPPER_MISSING: 2, "cam_dup": 1}
    assert r.rec.frame_count == 4 and len(r.writer.frames) == 4


def test_other_add_error_is_write_error():
    class Boom(MemWriter):
        def add(self, frame):
            raise RuntimeError("encoder died")
    sink = ListSink()
    r = _rig(writer=Boom(), sink=sink)
    rng = np.random.default_rng(2)
    r.rec.start(run_thread=False)
    for k in range(3):
        now = 100.0 + k * DT
        for nm in ("wrist", "high"):
            r.cams[nm].cur = Stamped(Image(_img(k), nm), now, now, k + 1)
        r.leader.cur = Stamped(_arm(rng), now, now, k)
        r.follower.cur = _arm(rng)
        assert r.rec.tick(now) == "write_error"
    assert r.rec.skip_counts == {"write_error": 3}
    assert sum(e.kind == "write_error" for e in sink.events) == 3
    assert sum(e.kind == "collect_skip" for e in sink.events) == 1      # 跳过事件按变化沿, 不逐拍刷屏


# ----------------------------------------------------------------------------- 生命周期
class _LiveRig:
    """相机/主从读数随 FakeClock 实时刷新 (每次 read 都是新 seq) —— 给线程跑。"""

    def __init__(self, writer=None, clock=None, **kw):
        from realstack.collect.recorder import EpisodeRecorder
        self.clock = clock or FakeClock(100.0)
        self.writer = writer or MemWriter()
        rng = np.random.default_rng(3)
        self.arm = ArmState(q=rng.uniform(-1, 1, 7), gripper=0.03, status={})
        outer = self

        class LiveCam:
            def __init__(s, name):
                s.name, s.seq = name, 0

            def read(s):
                s.seq += 1
                t = outer.clock.now()
                return Stamped(Image(_img(s.seq), s.name), t, t, s.seq)

        class LiveLeader:
            def read(s):
                t = outer.clock.now()
                return Stamped(outer.arm, t, t, 0)

        self.rec = EpisodeRecorder({"high": LiveCam("high"), "wrist": LiveCam("wrist")},
                                   lambda: outer.arm, LiveLeader(), self.writer, self.clock, **kw)


def test_lifecycle_matches_legacy_ui():
    from realstack.collect.recorder import RecState
    sink = ListSink()
    lr = _LiveRig(sink=sink)
    rec = lr.rec
    seen_in_end = []
    lr.writer.on_end = lambda: seen_in_end.append(rec.state)
    assert rec.state == RecState.IDLE
    rec.start(max_ticks=5)
    assert rec.state == RecState.RECORDING
    assert rec.join(5.0)
    rec.pause()
    assert rec.state == RecState.PAUSED
    n_paused = rec.frame_count
    rec.resume()                               # 无上限线程: 到 pause 前跑了几拍不确定
    assert rec.state == RecState.RECORDING
    rec.pause()
    n_resumed = rec.frame_count
    rec.start(max_ticks=4)                     # PAUSED → RECORDING (= 旧 start_or_resume)
    assert rec.join(5.0)
    path = rec.save("success")
    assert seen_in_end == [RecState.SAVING]
    assert rec.state == RecState.IDLE and path == Path("ep0")
    assert n_paused == 5 and lr.writer.ended[0][2] == n_resumed + 4
    assert len(lr.writer.begun) == 1 and lr.writer.begun[0]["fps"] == 30
    trans = [(e.data["from"], e.data["to"]) for e in sink.events if e.kind == "collect_state"]
    assert trans == [("IDLE", "RECORDING"), ("RECORDING", "PAUSED"), ("PAUSED", "RECORDING"),
                     ("RECORDING", "PAUSED"), ("PAUSED", "RECORDING"), ("RECORDING", "SAVING"), ("SAVING", "IDLE")]
    with pytest.raises(ContractError):
        rec.save()                              # IDLE 不能 save
    rec.close()


def test_save_failure_keeps_data_and_retry_succeeds():
    from realstack.collect.recorder import RecState
    lr = _LiveRig(writer=MemWriter(fail_end=1))
    rec = lr.rec
    rec.start(max_ticks=7)
    assert rec.join(5.0)
    with pytest.raises(OSError):
        rec.save("success")
    assert rec.state == RecState.SAVE_FAILED
    assert lr.writer.discards == 0 and len(lr.writer.frames) == 7 and lr.writer.open
    with pytest.raises(ContractError):
        rec.start()                             # SAVE_FAILED 不能开新 episode (= 旧 cannot_start_in_failed_state)
    assert rec.save("failure") == Path("ep0")
    assert rec.state == RecState.IDLE
    outcome, extra, n = lr.writer.ended[0]
    assert outcome == "failure" and n == 7 and extra["frames_written"] == 7
    rec.close()


def test_save_empty_episode_goes_idle():
    from realstack.collect.recorder import RecState
    r = _rig()
    r.rec.start(run_thread=False)
    assert r.rec.tick(100.0) == "wrist_missing"
    with pytest.raises(EmptyEpisodeError):
        r.rec.save()
    assert r.rec.state == RecState.IDLE and r.writer.discards == 1
    r.rec.start(run_thread=False)              # 可立刻开下一条
    assert r.rec.state == RecState.RECORDING


def test_retry_after_writer_dropped_buffer_reports_loss():
    """lerobot16: save_episode 失败后 buffer 已被重置 → 重试得到带说明的 EmptyEpisodeError, 回 IDLE。"""
    from realstack.collect.recorder import RecState

    class Dropping(MemWriter):
        def end(self, outcome, extra=None):
            if self.fail_end:
                self.fail_end = 0
                self.frames = []
                raise OSError("encode failed")
            return super().end(outcome, extra)
    lr = _LiveRig(writer=Dropping(fail_end=1))
    lr.rec.start(max_ticks=3)
    assert lr.rec.join(5.0)
    with pytest.raises(OSError):
        lr.rec.save()
    with pytest.raises(EmptyEpisodeError, match="上次 save 失败"):
        lr.rec.save()
    assert lr.rec.state == RecState.IDLE


def test_discard_returns_idle():
    from realstack.collect.recorder import RecState
    lr = _LiveRig()
    lr.rec.start(max_ticks=3)
    assert lr.rec.join(5.0)
    lr.rec.discard()
    assert lr.rec.state == RecState.IDLE and lr.writer.discards == 1 and lr.rec.frame_count == 0


# ----------------------------------------------------------------------------- 线程节拍
def test_thread_cadence_fakeclock_30_ticks_30_frames():
    lr = _LiveRig()
    t0 = lr.clock.now()
    lr.rec.start(max_ticks=30)
    assert lr.rec.join(5.0)
    assert lr.rec.tick_count == 30 and lr.rec.frame_count == 30 and len(lr.writer.frames) == 30
    ts = np.array([f.t for f in lr.writer.frames])
    np.testing.assert_allclose(ts, t0 + np.arange(30) * DT, atol=1e-9)
    assert lr.writer.threads == {"EpisodeRecorder"}          # writer.add 只在节拍线程上
    path = lr.rec.save()
    assert path == Path("ep0")
    extra = lr.writer.ended[0][1]
    assert extra["skip_counts"] == {} and extra["ticks"] == 30 and extra["frames_written"] == 30


def test_thread_real_clock_cadence():
    lr = _LiveRig(clock=MonotonicClock())
    t0 = time.perf_counter()
    lr.rec.start(max_ticks=15)
    assert lr.rec.join(5.0)
    el = time.perf_counter() - t0
    assert 14 * DT - 0.01 <= el <= 14 * DT + 0.25
    d = np.diff([f.t for f in lr.writer.frames])
    assert np.median(d) == pytest.approx(DT, abs=0.004)
    lr.rec.discard()
    lr.rec.close()


def test_close_bounded_join_on_stuck_writer():
    from realstack.collect.recorder import RecState
    gate = threading.Event()

    class Stuck(MemWriter):
        def add(self, frame):
            gate.wait(10)
            super().add(frame)
    lr = _LiveRig(writer=Stuck(), clock=MonotonicClock(), join_timeout_s=0.2)
    lr.rec.start()
    time.sleep(0.1)
    t0 = time.perf_counter()
    with pytest.raises(ContractError, match="卡死"):
        lr.rec.save()
    assert time.perf_counter() - t0 < 1.0
    assert lr.rec.state == RecState.SAVE_FAILED
    with pytest.raises(ContractError):
        lr.rec.discard()                        # 线程仍活着 → 拒绝任何 writer 调用
    assert lr.rec.close(timeout_s=0.1) is False
    gate.set()


# ----------------------------------------------------------------------------- 只读
def test_recorder_is_read_only_structurally():
    import inspect

    from realstack.collect import recorder as mod
    from realstack.hw.fake.arm import FakeArm
    arm = FakeArm()
    lr = _LiveRig()
    lr.rec._follower = lambda: arm.read()       # 采集期间唯一接触从臂的通路 = 读 callable
    lr.rec.start(max_ticks=10)
    assert lr.rec.join(5.0)
    lr.rec.save()
    assert arm.commands == []
    import re
    src = inspect.getsource(mod)
    for bad in (r"\.move_\w+\(", r"\.enable\w*\(", r"\.set_speed\w*\(", r"\.clear_errors\(",
                r"\.write\(", r"\.recover\(", r"\.connect\w*\(", r"\.prepare_motion\("):
        assert not re.search(bad, src), bad
    with pytest.raises(ContractError):
        mod.EpisodeRecorder({"high": None, "wrist": None}, arm, None, MemWriter(), FakeClock())


def test_requires_high_and_wrist():
    from realstack.collect.recorder import EpisodeRecorder
    with pytest.raises(ContractError):
        EpisodeRecorder({"high": ScriptCam("high")}, lambda: None, ScriptLeader(), MemWriter(), FakeClock())


# ----------------------------------------------------------------------------- 真写盘器: meta / 孤儿 / discard 失败
def _agilex_rig(tmp_path, start_index=0, sink=None):
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    pytest.importorskip("cv2")
    w = AgilexRawWriter(tmp_path / "raw", start_index=start_index)
    return _LiveRig(writer=w, sink=sink)


def test_agilex_skip_counts_in_sidecar_meta(tmp_path):
    lr = _agilex_rig(tmp_path)
    lr.rec.start({"operator": "czj"}, max_ticks=4)
    assert lr.rec.join(5.0)
    lr.rec._skips["cam_stale"] += 2             # 模拟本条 episode 的跳过计数
    p = lr.rec.save("success")
    assert p == tmp_path / "raw" / "episode_0"
    rec = json.loads((tmp_path / "raw" / "realstack_episodes.jsonl").read_text().splitlines()[0])
    assert rec["meta"]["operator"] == "czj" and rec["meta"]["fps"] == 30
    assert rec["meta"]["skip_counts"] == {"cam_stale": 2}
    assert rec["meta"]["frames_written"] == 4 and rec["outcome"] == "success"


def test_writer_end_without_extra_is_unchanged(tmp_path):
    """end(outcome) 旧调用法照旧: 侧车 meta = begin meta。"""
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    from realstack.tests.test_collect_writers import synthetic_frames
    pytest.importorskip("cv2")
    w = AgilexRawWriter(tmp_path)
    w.begin({"a": 1})
    for f in synthetic_frames(n=3, h=H, w=W):
        w.add(f)
    w.end("success")
    w.begin({"a": 2})
    for f in synthetic_frames(n=3, h=H, w=W, t0=2000.0):
        w.add(f)
    w.end("failure", extra={"skip_counts": {"cam_dup": 1}, "a": 3})
    lines = [json.loads(x) for x in (tmp_path / "realstack_episodes.jsonl").read_text().splitlines()]
    assert lines[0]["meta"] == {"a": 1}
    assert lines[1]["meta"] == {"a": 3, "skip_counts": {"cam_dup": 1}}


def test_lerobot_skip_counts_in_sidecar_meta(tmp_path):
    pytest.importorskip("lerobot")
    from realstack.collect.writers.lerobot import SIDECAR, LeRobotWriter
    from realstack.tests.test_collect_writers import synthetic_frames
    w = LeRobotWriter(tmp_path / "ds", task="t", fps=30, cam_h=H, cam_w=W)
    try:
        lr = _LiveRig(writer=w)
        lr.rec.start({"operator": "x"}, max_ticks=5)
        assert lr.rec.join(10.0)
        lr.rec._skips["arm_missing"] += 1
        lr.rec.save()
        w.begin({"b": 1})                       # 旧签名 end(outcome) 照旧: meta = begin meta
        for f in synthetic_frames(n=3, h=H, w=W):
            w.add(f)
        w.end("success")
    finally:
        w.close()
    lines = [json.loads(x) for x in (tmp_path / "ds" / SIDECAR).read_text().splitlines()]
    assert lines[0]["meta"]["skip_counts"] == {"arm_missing": 1}
    assert lines[0]["meta"]["operator"] == "x" and lines[0]["num_frames"] == 5
    assert lines[1]["meta"] == {"b": 1}


def test_agilex_orphan_reported_not_deleted(tmp_path):
    from realstack.collect.recorder import RecState
    raw = tmp_path / "raw"
    orphan = raw / "episode_0" / "arm"
    orphan.mkdir(parents=True)
    (orphan / "x.json").write_text("{}")
    sink = ListSink()
    lr = _agilex_rig(tmp_path, start_index=0, sink=sink)
    with pytest.raises(ContractError, match="已存在且非空"):
        lr.rec.start(run_thread=False)          # index 0 被孤儿占着 → begin 明确失败
    assert lr.rec.state == RecState.IDLE
    ev = [e for e in sink.events if e.kind == "orphan_episodes"]
    assert ev and ev[0].data["paths"] == [str(raw / "episode_0")]
    assert any(e.kind == "begin_failed" for e in sink.events)
    assert (orphan / "x.json").exists()
    sink2 = ListSink()
    lr2 = _agilex_rig(tmp_path, start_index=1, sink=sink2)
    lr2.rec.start(max_ticks=2)
    assert lr2.rec.join(5.0)
    assert [e.data["paths"] for e in sink2.events if e.kind == "orphan_episodes"] == [[str(raw / "episode_0")]]
    lr2.rec.save()
    assert lr2.writer.orphans() == [raw / "episode_0"]      # 已保存的 episode_1 不是孤儿
    assert (orphan / "x.json").exists()


def test_agilex_discard_rmtree_failure_surfaced(tmp_path, monkeypatch):
    from realstack.collect.recorder import RecState
    from realstack.collect.writers import agilex_raw
    sink = ListSink()
    lr = _agilex_rig(tmp_path, sink=sink)
    lr.rec.start(max_ticks=3)
    assert lr.rec.join(5.0)

    def bad_rmtree(p, *a, **k):
        raise PermissionError("file in use")
    monkeypatch.setattr(agilex_raw.shutil, "rmtree", bad_rmtree)
    with pytest.raises(ContractError, match="卡住"):
        lr.rec.discard()
    assert lr.rec.state == RecState.IDLE
    assert [e.data["paths"] for e in sink.events if e.kind == "discard_incomplete"] == \
        [[str(tmp_path / "raw" / "episode_0")]]


# ----------------------------------------------------------------------------- fix round 1
def _lerobot_frames_check(root, frames):
    """parquet 的 state/action == to_16(frames); 两路 mp4 帧数 == len(frames)。"""
    import av
    import pandas as pd
    from realstack.collect.writers.lerobot import LeRobotWriter
    pq = sorted((root / "data").rglob("episode_000000.parquet"))
    assert len(pq) == 1
    df = pd.read_parquet(pq[0])
    assert len(df) == len(frames)
    exp = [LeRobotWriter.to_16(f) for f in frames]
    np.testing.assert_array_equal(np.stack(df["observation.state"].to_numpy()), np.stack([q for q, _ in exp]))
    np.testing.assert_array_equal(np.stack(df["action"].to_numpy()), np.stack([a for _, a in exp]))
    np.testing.assert_array_equal(df["frame_index"].to_numpy(), np.arange(len(frames)))
    for cam in ("cam_wrist", "cam_high"):
        mp4 = root / f"videos/chunk-000/observation.images.{cam}/episode_000000.mp4"
        with av.open(str(mp4)) as c:
            assert sum(1 for _ in c.decode(c.streams.video[0])) == len(frames), cam


def test_lerobot_precommit_failure_retry_saves_everything(tmp_path, monkeypatch):
    """encode 中途失败 (未提交) → buffer/hf_dataset 恢复、png 保留 → 重试 end() 存下全部帧, 数值正确。"""
    pytest.importorskip("lerobot")
    pytest.importorskip("av")
    from lerobot.common.datasets import video_utils as vu
    from realstack.collect.writers.lerobot import SIDECAR, LeRobotWriter
    from realstack.tests.test_collect_writers import synthetic_frames
    real = vu.encode_video_frames
    n_fail = [1]

    def flaky(*a, **kw):
        if "cam_high" in str(kw["video_path"]) and n_fail[0] > 0:
            n_fail[0] -= 1
            raise RuntimeError("injected encode failure")
        return real(*a, **kw)
    monkeypatch.setattr(vu, "encode_video_frames", flaky)
    root = tmp_path / "ds"
    w = LeRobotWriter(root, task="t", fps=30, cam_h=H, cam_w=W)
    frames = synthetic_frames(n=9, seed=21, h=H, w=W)
    try:
        w.begin({"operator": "x"})
        for f in frames:
            w.add(f)
        with pytest.raises(RuntimeError, match="injected"):
            w.end("success", extra={"skip_counts": {"cam_dup": 2}})
        assert w.ds.meta.total_episodes == 0 and w._buffer_size() == 9
        assert not list(root.rglob("*.mp4")) and not list(root.rglob("*.parquet"))
        assert len(list(root.rglob("episode_000000/*.png"))) == 18
        p = w.end("success", extra={"skip_counts": {"cam_dup": 2}})
        assert p.name == "episode_000000.parquet" and w.ds.meta.total_episodes == 1
        assert len(w.ds.hf_dataset) == 9                 # hf_dataset 没被半成品 concat 污染
        assert w.pop_warnings() == []
    finally:
        w.close()
    _lerobot_frames_check(root, frames)
    lines = [json.loads(x) for x in (root / SIDECAR).read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["num_frames"] == 9
    assert lines[0]["meta"] == {"operator": "x", "skip_counts": {"cam_dup": 2}}


def test_lerobot_postcommit_failure_counts_as_saved(tmp_path, monkeypatch):
    """提交后的检查失败 (total_episodes 已 +1) → 当作已保存: 返回路径、侧车在、warning 事件、下一条 index 1。"""
    pytest.importorskip("lerobot")
    from lerobot.common.datasets import lerobot_dataset as ld
    from realstack.collect.recorder import RecState
    from realstack.collect.writers.lerobot import SIDECAR, LeRobotWriter
    from realstack.tests.test_collect_writers import synthetic_frames

    def bad_sync(*a, **k):
        raise ValueError("injected post-commit check failure")
    monkeypatch.setattr(ld, "check_timestamps_sync", bad_sync)
    root = tmp_path / "ds"
    w = LeRobotWriter(root, task="t", fps=30, cam_h=H, cam_w=W)
    frames = synthetic_frames(n=5, seed=22, h=H, w=W)
    sink = ListSink()
    try:
        lr = _LiveRig(writer=w, sink=sink)
        lr.rec.start(run_thread=False)
        for f in frames:                                # 已知帧直接喂写盘器, 便于逐值比对
            w.add(f)
        p = lr.rec.save()
        assert p.name == "episode_000000.parquet" and lr.rec.state == RecState.IDLE
        warns = [e.data["message"] for e in sink.events if e.kind == "writer_warning"]
        assert len(warns) == 1 and "已提交" in warns[0]
        assert not any(e.kind == "save_failed" for e in sink.events)
        assert w.ds.meta.total_episodes == 1 and w._buffer_size() == 0
        monkeypatch.undo()
        w.begin({})
        for f in synthetic_frames(n=3, seed=23, h=H, w=W):
            w.add(f)
        assert w.end("success").name == "episode_000001.parquet"
    finally:
        w.close()
    _lerobot_frames_check(root, frames)
    lines = [json.loads(x) for x in (root / SIDECAR).read_text().splitlines()]
    assert [x["episode_index"] for x in lines] == [0, 1]


def test_lerobot_sidecar_failure_is_committed_not_lost(tmp_path, monkeypatch):
    """episode 已提交但侧车写 (含一次重试) 都失败 → CommittedError(path); recorder 回 IDLE, 报"已保存但侧车写失败"。"""
    pytest.importorskip("lerobot")
    from realstack.collect import base
    from realstack.collect.base import CommittedError
    from realstack.collect.recorder import RecState
    from realstack.collect.writers import lerobot as lw
    calls = []

    def failing_open(*a, **k):
        calls.append(a)
        raise OSError("disk full")
    sink = ListSink()
    w = lw.LeRobotWriter(tmp_path / "ds", task="t", fps=30, cam_h=H, cam_w=W)
    try:
        lr = _LiveRig(writer=w, sink=sink)
        lr.rec.start(max_ticks=4)
        assert lr.rec.join(10.0)
        real_append = base.append_sidecar_once

        def append_with_bad_open(path, rec, retries=1):
            monkeypatch.setattr(base, "open", failing_open, raising=False)
            try:
                return real_append(path, rec, retries=retries)
            finally:
                monkeypatch.delattr(base, "open")
        monkeypatch.setattr(lw, "append_sidecar_once", append_with_bad_open)
        with pytest.raises(CommittedError) as ei:
            lr.rec.save()
        assert len(calls) == 2                            # 失败后重试过一次
        assert ei.value.path.is_file() and ei.value.path.name == "episode_000000.parquet"
        assert lr.rec.state == RecState.IDLE              # 当作已保存, 不进 SAVE_FAILED, 不提示重录
        ev = [e for e in sink.events if e.kind == "episode_saved_sidecar_failed"]
        assert len(ev) == 1 and ev[0].data["path"] == str(ei.value.path)
        assert not any(e.kind == "save_failed" for e in sink.events)
        assert w.ds.meta.total_episodes == 1
    finally:
        w.close()


def test_append_sidecar_once_retries_then_raises(tmp_path, monkeypatch):
    from realstack.collect import base
    calls = []

    def bad_open(*a, **k):
        calls.append(a)
        raise OSError("EIO")
    p = tmp_path / "s.jsonl"
    monkeypatch.setattr(base, "open", bad_open, raising=False)
    with pytest.raises(OSError, match="EIO"):
        base.append_sidecar_once(p, {"episode_index": 0}, retries=1)
    assert len(calls) == 2 and not p.exists()


def test_append_sidecar_once_fsync_failure_then_retry_is_idempotent(tmp_path, monkeypatch):
    from realstack.collect import base
    calls = []

    def bad_fsync(fd):
        calls.append(fd)
        raise OSError("EIO")
    p = tmp_path / "s.jsonl"
    monkeypatch.setattr(base.os, "fsync", bad_fsync)
    # 第一次 write+flush 已进文件, 只是 fsync 失败 → 内部重试看到该 index 已在, 不重复写, 返回 False
    assert base.append_sidecar_once(p, {"episode_index": 0}, retries=1) is False
    assert len(calls) == 1
    assert p.read_text().splitlines() == ['{"episode_index": 0}']


def test_recorder_committed_error_from_any_writer_goes_idle():
    from realstack.collect.base import CommittedError
    from realstack.collect.recorder import RecState

    class SidecarFails(MemWriter):
        def end(self, outcome, extra=None):
            raise CommittedError(Path("ep0"), "OSError")
    lr = _LiveRig(writer=SidecarFails())
    lr.rec.start(max_ticks=2)
    assert lr.rec.join(5.0)
    with pytest.raises(CommittedError, match="已保存"):
        lr.rec.save()
    assert lr.rec.state == RecState.IDLE


def test_agilex_fsync_failure_retry_no_duplicate_sidecar(tmp_path, monkeypatch):
    from realstack.collect import base
    from realstack.collect.recorder import RecState
    real = base.os.fsync
    n = [1]

    def flaky_fsync(fd):
        if n[0] > 0:
            n[0] -= 1
            raise OSError("fsync EIO")
        return real(fd)
    monkeypatch.setattr(base.os, "fsync", flaky_fsync)
    lr = _agilex_rig(tmp_path)
    lr.rec.start(max_ticks=3)
    assert lr.rec.join(5.0)
    with pytest.raises(OSError, match="fsync"):
        lr.rec.save()
    assert lr.rec.state == RecState.SAVE_FAILED
    p = lr.rec.save()                                   # 重试: 行已写过 → 不重复追加
    assert p == tmp_path / "raw" / "episode_0" and lr.rec.state == RecState.IDLE
    lines = (tmp_path / "raw" / "realstack_episodes.jsonl").read_text().splitlines()
    assert [json.loads(x)["episode_index"] for x in lines] == [0]
    assert lr.writer.orphans() == []
    with pytest.raises(ContractError, match="已保存过"):
        type(lr.writer)(tmp_path / "raw", start_index=0).begin({})   # 已登记 index 不得再用


def test_append_sidecar_once_repairs_partial_line(tmp_path):
    from realstack.collect.base import append_sidecar_once, sidecar_indices
    p = tmp_path / "s.jsonl"
    p.write_text('{"episode_index": 0}\n{"episode_ind', encoding="utf-8")   # 上次写到一半
    assert append_sidecar_once(p, {"episode_index": 1}) is True
    assert append_sidecar_once(p, {"episode_index": 1}) is False
    assert sidecar_indices(p) == {0, 1}
    assert p.read_text().splitlines()[-1] == '{"episode_index": 1}'


def test_pause_with_stuck_thread_raises():
    from realstack.collect.recorder import RecState
    gate = threading.Event()

    class Stuck(MemWriter):
        def add(self, frame):
            gate.wait(10)
            super().add(frame)
    lr = _LiveRig(writer=Stuck(), clock=MonotonicClock(), join_timeout_s=0.2)
    try:
        lr.rec.start()
        time.sleep(0.1)
        with pytest.raises(ContractError, match="卡死"):
            lr.rec.pause()
        assert lr.rec.state == RecState.SAVE_FAILED
        with pytest.raises(ContractError, match="卡死"):
            lr.rec.pause()                              # 之后再 pause 也抛
    finally:
        gate.set()


def test_overrun_tick_counted_separately_from_dup():
    r = _rig()
    rng = np.random.default_rng(5)
    r.rec.start(run_thread=False)
    for nm in ("wrist", "high"):
        r.cams[nm].cur = Stamped(Image(_img(0), nm), 100.0, 100.0, 1)
    r.leader.cur = Stamped(_arm(rng), 100.0, 100.0, 0)
    r.follower.cur = _arm(rng)
    assert r.rec.tick(100.0) is None
    assert r.rec.tick(100.0 + DT, late=True) == "cam_dup"     # 返回标签仍是旧标签
    assert r.rec.tick(100.0 + 2 * DT) == "cam_dup"
    assert r.rec.skip_counts == {"cam_dup_overrun": 1, "cam_dup": 1}
    assert r.rec.overrun_ticks == 1


def test_thread_marks_late_ticks_as_overrun():
    class SlowOnce(MemWriter):
        def __init__(self, clock):
            super().__init__()
            self.clock, self.n = clock, 0

        def add(self, frame):
            super().add(frame)
            self.n += 1
            if self.n == 3:
                self.clock.advance(3 * DT)             # 写盘慢一次 → 之后几拍是追赶拍
    clock = FakeClock(100.0)
    lr = _LiveRig(writer=SlowOnce(clock), clock=clock)
    lr.rec.start(max_ticks=12)
    assert lr.rec.join(5.0)
    n_over = lr.rec.overrun_ticks
    assert n_over >= 1
    lr.rec.save()
    assert lr.writer.ended[0][1]["overrun_ticks"] == n_over


def test_tick_after_close_raises():
    r = _rig()
    r.rec.start(run_thread=False)
    r.rec.close()
    with pytest.raises(ContractError, match="closed"):
        r.rec.tick(100.0)
    with pytest.raises(ContractError):
        r.rec.pause()


# ----------------------------------------------------------------------------- 过采样轮询 (11-11 修 B 相机丢帧)
class _ClockCam:
    """按自身时钟出帧的相机 (fps 与录制节拍独立, 带相位): seq = floor((t - t0) * fps)。"""

    def __init__(self, name, clock, fps, t0):
        self.name, self.clock, self.fps, self.t0 = name, clock, fps, t0

    def read(self):
        k = int(np.floor((self.clock.now() - self.t0) * self.fps))
        tc = self.t0 + k / self.fps
        return Stamped(Image(_img(k % 50), self.name), tc, tc, k)


CAM_FPS = 30.5   # 略快于节拍: 30 Hz 锁步每 ~2 s 漏一帧 (真机是抖动造成同样效果)


def _clock_cam_run(writer, poll_hz=None, seconds=20.0):
    from realstack.collect.recorder import EpisodeRecorder
    clock = FakeClock(100.0)
    cams = {"high": _ClockCam("high", clock, CAM_FPS, 99.9871), "wrist": _ClockCam("wrist", clock, CAM_FPS, 99.9933)}
    rng = np.random.default_rng(1)
    arm = ArmState(q=rng.uniform(-1, 1, 7), gripper=0.03, status={})

    class L:
        def read(s):
            t = clock.now()
            return Stamped(arm, t, t, 0)
    rec = EpisodeRecorder(cams, lambda: arm, L(), writer, clock, fps=30, poll_hz=poll_hz)
    rec.start(max_ticks=int(seconds * rec.poll_hz))
    assert rec.join(30.0)
    return rec, cams


class _StreamWriter(MemWriter):
    independent_streams = True


def test_independent_writer_autopolls_and_sees_every_camera_frame():
    w = _StreamWriter()
    rec, cams = _clock_cam_run(w)
    assert rec.poll_hz == 60.0 and w.begun[0]["poll_hz"] == 60.0 and w.begun[0]["fps"] == 30
    for key, attr in (("high", "cam_high"), ("wrist", "cam_wrist")):
        seqs = sorted({f.stamps[attr] for f in w.frames})
        gaps = np.diff(seqs)
        assert np.max(gaps) < 1.5 / CAM_FPS, f"{key}: 漏帧 (最大间隔 {np.max(gaps) * 1000:.1f} ms)"
    sk = rec.skip_counts
    assert "cam_dup" not in sk and sk.get("cam_dup_poll", 0) > 0     # 空拍单独计, 不污染 cam_dup
    n_high = len({f.stamps["cam_high"] for f in w.frames})
    assert rec.frame_count == n_high and abs(n_high - 20 * CAM_FPS) <= 2   # UI 时长 = frame_count / fps 不翻倍


def test_old_lockstep_polling_drops_frames_regression_witness():
    """旧行为 (poll = fps = 30) 对着 30.5 fps 相机: 会漏帧 —— 证明上面的测试真的测到了丢帧。"""
    w = MemWriter()
    rec, cams = _clock_cam_run(w)
    assert rec.poll_hz == 30.0 and "poll_hz" not in w.begun[0]
    seqs = sorted({f.stamps["cam_high"] for f in w.frames})
    assert np.max(np.diff(seqs)) > 1.5 / CAM_FPS


def test_poll_hz_below_fps_rejected():
    with pytest.raises(ContractError):
        _rig(fps=30, poll_hz=20)

"""eval.RunRecord / legacy_export / viz 测试。

对标: pytest tmp_path 夹具; 差异: 无。
"""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.core.events import LoopEvent, TickRecord
from realstack.core.types import Image, Stamped
from realstack.eval.legacy_export import to_legacy_traj
from realstack.eval.record import RunRecord
from realstack.eval.viz import LiveViz


def _rec(i, ma=True):
    q = np.linspace(0.1, 0.7, 7) + 0.01 * i
    return TickRecord(tick=i, t=i / 30, state_q=q, state_grip=0.04 if i % 2 else None,
                      model_action=np.arange(8, dtype=float) * 0.01 if ma else None,
                      target_q=q + 0.01, target_grip=0.03, safe_q=q + 0.005, safe_grip=0.03,
                      source="policy", chunk_id=i // 8, chunk_index=i % 8, infer_ms=70.0, loop_dt=0.033,
                      safety_mode="NORMAL", safety_changes=["vel:j1", "pos:j3"] if i == 1 else [])


def _frames(rr, n):
    for i in range(n):
        rr.add_frame(np.full((48, 64, 3), i * 10, np.uint8), np.full((48, 64, 3), 200, np.uint8))


def _meta(d):
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def test_normal_close(tmp_path):
    rr = RunRecord(tmp_path, "t", {"a": 1}, True, 30.0, FakeClock())
    assert _meta(rr.dir)["end_status"] is None
    rr.emit(LoopEvent(0, 0.0, "hello", {"x": 1}))
    assert "hello" in (rr.dir / "events.jsonl").read_text()  # flushed immediately
    for i in range(4):
        rr.log_tick(_rec(i, ma=i != 2))
    _frames(rr, 4)
    rr.close("ok")
    rr.close("ok")  # idempotent
    for f in ("meta.json", "events.jsonl", "telemetry.npz", "video.mp4"):
        assert (rr.dir / f).exists()
    m = _meta(rr.dir)
    assert m["end_status"] == "ok" and m["profile"] == {"a": 1} and m["n_ticks"] == 4 and "git_hash" in m
    d = np.load(rr.dir / "telemetry.npz")
    assert d["source"].dtype == np.dtype("U16") and d["safety_changes"][1] == "vel:j1|pos:j3"
    assert np.isnan(d["model_action"][2]).all() and np.isnan(d["state_grip"][0])


def test_exception_in_with(tmp_path):
    with pytest.raises(RuntimeError):
        with RunRecord(tmp_path, "t", {}, True, 30.0, FakeClock()) as rr:
            rr.log_tick(_rec(0))
            _frames(rr, 5)
            raise RuntimeError("boom")
    assert _meta(rr.dir)["end_status"] == "error" and "boom" in _meta(rr.dir)["error"]
    cap = cv2.VideoCapture(str(rr.dir / "video.mp4"))
    assert cap.isOpened()
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 5 == _meta(rr.dir)["n_video_frames"]


def test_video_writer_failure(tmp_path):
    class Bad:
        def isOpened(self):
            return False

        def release(self):
            pass

    rr = RunRecord(tmp_path, "t", {}, True, 30.0, FakeClock(), writer_factory=lambda *a: Bad())
    rr.log_tick(_rec(0))
    _frames(rr, 3)
    rr.close("ok")
    assert (rr.dir / "telemetry.npz").exists() and not (rr.dir / "video.mp4").exists()
    evs = [json.loads(l) for l in (rr.dir / "events.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in evs].count("video_disabled") == 1  # 不每帧重试


def test_legacy_export(tmp_path):
    rr = RunRecord(tmp_path, "tg", {}, False, 30.0, FakeClock())
    for i in range(3):
        rr.log_tick(_rec(i))
    rr.close("ok")
    p = to_legacy_traj(rr.dir)
    assert p.name == f"traj_{rr.stamp}_tg.npz"
    d = np.load(p)
    t = np.load(rr.dir / "telemetry.npz")
    assert d["state"].dtype == np.float32
    np.testing.assert_allclose(d["state"][:, :7], np.rad2deg(t["state_q"]), rtol=1e-5)
    np.testing.assert_allclose(d["safe"][:, 7], 30.0, rtol=1e-5)
    assert d["raw"].shape == d["state"].shape == (3, 8)
    np.testing.assert_allclose(d["raw"][0], np.arange(8) * 0.01, rtol=1e-6)  # 不换算
    assert abs(d["raw"][0, 7] - 0.07) < 1e-6


def test_legacy_raw_nan_rows(tmp_path):
    rr = RunRecord(tmp_path, "n", {}, False, 30.0, FakeClock())
    rr.log_tick(_rec(0))
    rr.log_tick(_rec(1, ma=False))
    rr.close("ok")
    raw = np.load(to_legacy_traj(rr.dir))["raw"]
    assert np.isnan(raw[1]).all() and not np.isnan(raw[0]).any()


def test_same_second_same_tag_distinct_dirs(tmp_path):
    a = RunRecord(tmp_path, "x", {}, False, 30.0, FakeClock())
    b = RunRecord(tmp_path, "x", {}, False, 30.0, FakeClock())
    assert a.dir != b.dir
    a.close("ok"); b.close("ok")


def test_npz_failure_marks_error(tmp_path, monkeypatch):
    rr = RunRecord(tmp_path, "f", {}, False, 30.0, FakeClock())
    rr.log_tick(_rec(0))
    monkeypatch.setattr(np, "savez", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    rr.close("ok")
    m = _meta(rr.dir)
    assert m["end_status"] == "error" and "disk" in m["error"]


def test_viz_render_only(monkeypatch):
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *a: None)
    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda n, c: shown.append(c))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: 113)

    def im(n):
        return Stamped(Image(np.full((480, 640, 3), 128, np.uint8), n), 0.0, 0.0, 0)

    snap = SimpleNamespace(images={"high": im("high"), "wrist": im("wrist")}, arm=None)
    assert LiveViz(threaded=False).render(snap, _rec(1)) is None
    assert shown[0].shape == (590, 1280, 3)
    assert shown[0][0:480, 0:640].any() and shown[0][0:480, 640:1280].any()  # 两路并排, 图像区域非空白


def test_viz_threaded_render_does_not_block_and_drops_stale_frames(monkeypatch):
    """11-11: 渲染挪到独立线程 —— render() 只交接最新一帧, 慢的 imshow 不拖控制环。"""
    import threading
    import time
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a: None)
    shown, gate = [], threading.Event()

    def slow_show(n, c):
        gate.wait(1.0)
        shown.append(c)
    monkeypatch.setattr(cv2, "imshow", slow_show)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: time.sleep(ms / 1000) or -1)
    im = Stamped(Image(np.zeros((480, 640, 3), np.uint8), "high"), 0.0, 0.0, 0)
    snap = SimpleNamespace(images={"high": im, "wrist": im}, arm=None)
    v = LiveViz(hz=50)
    t0 = time.monotonic()
    for i in range(30):
        v.render(snap, _rec(i))
    assert time.monotonic() - t0 < 0.2          # 控制侧不被慢渲染阻塞
    gate.set()
    time.sleep(0.2)
    v.close()
    assert 1 <= len(shown) < 30                 # 跳帧: 只画最新的


def test_viz_cam_keys_match_perception_contract():
    from realstack.eval import viz
    from realstack.perception.contracts import base
    assert viz.CAM_HIGH == base.CAM_HIGH and viz.CAM_WRIST == base.CAM_WRIST


def test_frame_size_change_is_resized_not_silently_dropped_and_video_ticks(tmp_path):
    """Plan 3 T7 fix: cv2 VideoWriter 对尺寸不符的帧静默丢弃 (只 WARN) -> n_video_frames 与文件不符、tick 错位。
    现在每帧 resize 到首帧尺寸; video_ticks.npy 记每帧对应 tick (写帧后没记 tick 的末帧 = -1)。"""
    rr = RunRecord(tmp_path, "t", {}, True, 30.0, FakeClock())
    for i in range(6):
        h, w = (48, 64) if i < 3 else (40, 50)  # 第 3 帧起相机分辨率变了
        rr.add_frame(np.full((h, w, 3), 40 * i, np.uint8), np.full((h, w, 3), 200, np.uint8))
        rr.log_tick(_rec(10 + i))
    rr.add_frame(np.zeros((48, 64, 3), np.uint8), np.zeros((48, 64, 3), np.uint8))  # 中断: 有帧无 tick
    rr.close("interrupted")
    cap = cv2.VideoCapture(str(rr.dir / "video.mp4"))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    assert n == 7 == _meta(rr.dir)["n_video_frames"]
    assert np.load(rr.dir / "video_ticks.npy").tolist() == [10, 11, 12, 13, 14, 15, -1]
    # fix round 2: resize 不再静默 —— 每种新尺寸一条事件 + meta 计数
    assert _meta(rr.dir)["n_resized_frames"] == 3
    evs = [json.loads(x) for x in (rr.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    rs = [e["data"] for e in evs if e["kind"] == "video_frame_resized"]
    assert rs == [{"from_shape": [40, 100], "to_shape": [48, 128], "tick": 13, "frame_index": 3}]
    assert not (rr.dir / "video_ticks.npy.tmp").exists()


def test_video_ticks_save_failure_is_reported_and_leaves_no_partial_file(tmp_path, monkeypatch, capsys):
    rr = RunRecord(tmp_path, "t", {}, True, 30.0, FakeClock())
    _frames(rr, 2)
    rr.log_tick(_rec(0))

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(np, "save", boom)
    rr.close("ok")
    monkeypatch.undo()
    assert not (rr.dir / "video_ticks.npy").exists() and not (rr.dir / "video_ticks.npy.tmp").exists()
    evs = [json.loads(x) for x in (rr.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["kind"] for e in evs] == ["video_ticks_save_failed"] and "disk full" in evs[0]["data"]["error"]
    assert "video_ticks.npy" in capsys.readouterr().err
    assert _meta(rr.dir)["end_status"] == "ok"


def test_video_ticks_absent_without_video(tmp_path):
    rr = RunRecord(tmp_path, "t", {}, False, 30.0, FakeClock())
    rr.log_tick(_rec(0))
    rr.close("ok")
    assert not (rr.dir / "video_ticks.npy").exists()
    assert set(np.load(rr.dir / "telemetry.npz").files) >= {"tick", "safe_q"}


def test_concurrent_emit_from_two_threads_and_close_gives_only_valid_json_lines(tmp_path):
    """final fix wave #3: 后端流线程 (fault / safety_mode) 与控制线程并发 emit, 以及 emit 与 close 竞争:
    events.jsonl 每行都是完整 JSON, 不抛 (closed file)。"""
    import threading
    rr = RunRecord(tmp_path, "t", {}, False, 30.0, FakeClock())
    blob = "x" * 9000   # 超过 TextIOWrapper 缓冲块, 放大交错窗口
    errors, go = [], threading.Event()

    def worker(name, n):
        go.wait()
        try:
            for i in range(n):
                rr.emit(LoopEvent(tick=i, t=0.0, kind=name, data={"i": i, "blob": blob}))
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))
    ts = [threading.Thread(target=worker, args=(k, 1500)) for k in ("backend", "loop")]
    for t in ts:
        t.start()
    go.set()
    for t in ts:
        t.join()
    late = threading.Thread(target=worker, args=("late", 3000))
    late.start()
    rr.close("ok")
    late.join()
    assert errors == []
    lines = (rr.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    parsed = [json.loads(x) for x in lines]
    assert sum(1 for e in parsed if e["kind"] == "backend") == 1500
    assert sum(1 for e in parsed if e["kind"] == "loop") == 1500

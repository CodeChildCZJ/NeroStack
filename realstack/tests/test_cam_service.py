"""常驻相机服务测试: 共享内存帧通道 / ServiceCamera / 统一工厂 auto 选择 / 服务进程逻辑 / 预览排版。

对标: LeRobot cameras 测试 (mock 设备) + iceoryx / seqlock 的并发一致性测试 (写快读慢, 每帧自校验)。
差异: 全部用假帧 / FakeCamera / 假 VideoCapture, 不开真相机 (czj 上机时真相机被占着); 共享内存前缀每个测试独有
     (conftest 另有进程级隔离), 不会碰到真服务; 跨进程用例起一个只写假帧的子进程。
"""
import itertools
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from realstack.apps import cam_service as CS
from realstack.config.loader import load_profile
from realstack.config.schema import CameraCfg, HardwareCfg
from realstack.core.clock import FakeClock, MonotonicClock
from realstack.core.errors import CameraError
from realstack.hw.base import camera_registry
from realstack.hw.cameras import factory as F
from realstack.hw.cameras import shm as S
from realstack.hw.cameras.opencv_cam import WARMUP_FRAMES, OpenCVCamera
from realstack.hw.cameras.service_cam import ServiceCamera
from realstack.hw.fake.camera import FakeCamera

REPO = Path(__file__).resolve().parents[2]
_N = itertools.count()


@pytest.fixture
def prefix(monkeypatch):
    """每个测试独有的共享内存 / 锁前缀 (失败的测试留下的句柄不会串到下一个)。"""
    p = f"rst{os.getpid()}_{next(_N)}_"
    monkeypatch.setenv(S.PREFIX_ENV, p)
    return p


class FakeTime:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def wait_until(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.002)
    return False


def frame(h, w, val):
    return np.full((h, w, 3), val % 256, np.uint8)


def hw_cfg(*names, h=4, w=6, **kw):
    return HardwareCfg(cameras=[CameraCfg(name=n, index=i, width=w, height=h) for i, n in enumerate(names)], **kw)


# =========================================================================== 共享内存通道
def test_roundtrip_pixels_seq_tcapture(prefix):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    w = S.ShmFrameWriter("high", 48, 64)
    r = S.ShmFrameReader("high")
    try:
        assert r.read() is None  # 还没帧
        assert w.write(img, 123.25, 7)
        fr = r.read()
        assert fr is not None and np.array_equal(fr.rgb, img) and fr.seq == 7 and fr.t_capture == 123.25
        assert r.read(since=fr.latest) is None  # 没新帧不重复拷贝
        assert not w.write(img, 124.0, 7) and not w.write(img, 124.0, 6)  # 源 seq 不前进 -> 跳过
        fr.rgb[:] = 0  # 读者拿到的是拷贝, 改它不影响共享内存
        assert np.array_equal(r.read().rgb, img)
        info = r.info()
        assert (info.pid, info.height, info.width, info.channels, info.n_slots) == (os.getpid(), 48, 64, 3, 3)
        assert info.name == f"{prefix}high" and not info.closed and r.alive()
    finally:
        r.close()
        w.close()


def test_writer_rejects_bad_shape_and_too_few_slots(prefix):
    with pytest.raises(ValueError, match="n_slots"):
        S.ShmFrameWriter("high", 4, 6, n_slots=2)
    w = S.ShmFrameWriter("high", 4, 6)
    try:
        with pytest.raises(CameraError, match="不符"):
            w.write(np.zeros((4, 7, 3), np.uint8), 0.0, 1)
    finally:
        w.close()


def test_multiple_readers_and_reader_close_is_independent(prefix):
    w = S.ShmFrameWriter("high", 4, 6)
    r1, r2 = S.ShmFrameReader("high"), S.ShmFrameReader("high")
    try:
        w.write(frame(4, 6, 9), 1.0, 1)
        assert r1.read().seq == 1 and r2.read().seq == 1
        r1.close()
        w.write(frame(4, 6, 10), 2.0, 2)
        fr = r2.read()
        assert fr.seq == 2 and int(fr.rgb[0, 0, 0]) == 10
        with pytest.raises(CameraError, match="已关闭"):
            r1.read()
    finally:
        r2.close()
        w.close()


class _LapOnCopy:
    """包一个槽的像素视图: 第一次 copy() 之前让写者连写 n_slots 帧, 把这个槽绕圈覆盖 (模拟读者拷贝途中被挂起)。"""

    def __init__(self, arr, on_first_copy):
        self.arr, self.hook = arr, on_first_copy

    def copy(self):
        if self.hook is not None:
            h, self.hook = self.hook, None
            h()
        return self.arr.copy()


def test_seqlock_detects_lapping_writer_and_rereads(prefix):
    w = S.ShmFrameWriter("high", 4, 6)
    r = S.ShmFrameReader("high")
    try:
        for s in (1, 2):
            w.write(frame(4, 6, s), float(s), s)
        i = (r.info().latest - 1) % r.n_slots  # 已发布槽

        def lap():
            for s in (3, 4, 5):  # 3 帧 = 绕回同一槽 (版本号变了)
                w.write(frame(4, 6, s), float(s), s)
        r._seg.pix[i] = _LapOnCopy(r._seg.pix[i], lap)
        fr = r.read()
        assert r.torn_retries == 1  # 第一次拷贝作废
        assert fr.seq == 5 and np.all(fr.rgb == 5) and fr.t_capture == 5.0  # 重读拿到最新整帧
    finally:
        r.close()
        w.close()


def test_reader_never_trusts_slot_being_written(prefix):
    w = S.ShmFrameWriter("high", 4, 6)
    r = S.ShmFrameReader("high")
    try:
        w.write(frame(4, 6, 1), 1.0, 1)
        i = (r.info().latest - 1) % r.n_slots
        w._seg.slot_u[i][S.S_VERSION] += 1  # 卡在"写到一半" (奇数版本)
        with pytest.raises(CameraError, match="正在被覆盖"):
            r.read()
    finally:
        r.close()
        w.close()


def _check_frames_consistent(reader, stop, out, errs):
    n = 0
    last = 0
    while not stop.is_set():
        try:
            fr = reader.read()
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))
            return
        if fr is None:
            continue
        v = fr.seq % 256
        if not (np.all(fr.rgb == v) and fr.t_capture == fr.seq * 1e-3):
            errs.append(f"撕裂: seq {fr.seq} 像素 {np.unique(fr.rgb)[:5]} t {fr.t_capture}")
            return
        if fr.seq < last:
            errs.append(f"seq 倒退 {last} -> {fr.seq}")
            return
        last = fr.seq
        n += 1
    out.append(n)


def test_fast_writer_slow_readers_never_tear_threads(prefix):
    """写者全速写 (每帧填常数 = seq), 两个读者线程持续读并逐帧校验整帧一致 (numpy 大块拷贝会释放 GIL, 真并发)。"""
    h, w_ = 480, 640
    w = S.ShmFrameWriter("high", h, w_)
    readers = [S.ShmFrameReader("high") for _ in range(2)]
    stop = threading.Event()
    counts, errs = [], []
    ts = [threading.Thread(target=_check_frames_consistent, args=(r, stop, counts, errs)) for r in readers]
    try:
        bufs = [frame(h, w_, v) for v in range(256)]
        for t in ts:
            t.start()
        seq, t_end = 0, time.monotonic() + 1.0
        while time.monotonic() < t_end:
            seq += 1
            w.write(bufs[seq % 256], seq * 1e-3, seq)
        stop.set()
        for t in ts:
            t.join(5)
        assert not errs, errs
        assert len(counts) == 2 and min(counts) > 10 and seq > 100
    finally:
        stop.set()
        for r in readers:
            r.close()
        w.close()


_WRITER_SCRIPT = textwrap.dedent("""
    import sys, time
    import numpy as np
    from realstack.hw.cameras.shm import ShmFrameWriter
    h, w, dur = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    wr = ShmFrameWriter("high", h, w)
    bufs = [np.full((h, w, 3), v, np.uint8) for v in range(256)]
    print("ready", flush=True)
    seq, t_end = 0, time.perf_counter() + dur
    while time.perf_counter() < t_end:
        seq += 1
        wr.write(bufs[seq % 256], seq * 1e-3, seq)
        wr.beat()
    print("done", seq, flush=True)
    wr.close()
""")


def _spawn_writer(prefix, h, w, dur):
    env = {**os.environ, S.PREFIX_ENV: prefix, "PYTHONPATH": str(REPO)}
    p = subprocess.Popen([sys.executable, "-c", _WRITER_SCRIPT, str(h), str(w), str(dur)], cwd=str(REPO), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    assert line.strip() == "ready", (line, p.stderr.read() if p.poll() is not None else "")
    return p


def test_cross_process_writer_no_tearing(prefix):
    """真正的跨进程并行 (写者在子进程, 不共享 GIL): 读者持续校验整帧一致。"""
    p = _spawn_writer(prefix, 480, 640, 1.5)
    try:
        r = S.ShmFrameReader("high")
        stop, counts, errs = threading.Event(), [], []
        t = threading.Thread(target=_check_frames_consistent, args=(r, stop, counts, errs))
        t.start()
        out, _ = p.communicate(timeout=30)
        stop.set()
        t.join(5)
        r.close()
        assert not errs, errs
        assert counts and counts[0] > 10, (counts, out)
    finally:
        if p.poll() is None:
            p.kill()


def test_cross_process_service_killed_reader_keeps_last_frame_then_disconnected(prefix):
    """服务进程被杀 (TerminateProcess, 来不及置 closed): ServiceCamera 仍返回最后一帧 (seq / t_capture 不前进),
    心跳超时后 disconnected=True; 本进程还挂着句柄, 段不消失。"""
    p = _spawn_writer(prefix, 4, 6, 1e9)  # 一直写, 直到被杀
    try:
        cam = ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4), heartbeat_timeout_s=0.3)
        cam.open()
        assert not cam.disconnected and cam.read().seq >= 1
        p.kill()
        p.wait(10)
        assert wait_until(lambda: cam.disconnected, 5.0)
        s2, s3 = cam.read(), cam.read()
        assert s2.seq == s3.seq and s2.t_capture == s3.t_capture  # 冻在最后一帧
        assert np.all(s2.value.rgb == s2.seq % 256)
        cam.close()
    finally:
        if p.poll() is None:
            p.kill()


def test_cross_process_tcapture_is_same_timebase(prefix):
    env = {**os.environ, S.PREFIX_ENV: prefix, "PYTHONPATH": str(REPO)}
    code = ("import time, numpy as np\n"
            "from realstack.hw.cameras.shm import ShmFrameWriter\n"
            "w = ShmFrameWriter('high', 4, 6)\n"
            "w.write(np.zeros((4, 6, 3), np.uint8), time.perf_counter(), 1)\n"
            "print('ready', flush=True)\n"
            "import sys; sys.stdin.readline()\n"
            "w.close()\n")
    p = subprocess.Popen([sys.executable, "-c", code], cwd=str(REPO), env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ready", p.stderr.read()
        fr = S.ShmFrameReader("high")
        dt = time.perf_counter() - fr.read().t_capture
        fr.close()
        assert 0 <= dt < 5.0, dt  # 不同时基会差出进程启动以来的整段时间 (或负数)
    finally:
        p.communicate("\n", timeout=10)


# =========================================================================== ServiceCamera
def test_service_camera_open_without_service_raises(prefix):
    cam = ServiceCamera(name="high", cfg=CameraCfg(name="high"))
    with pytest.raises(CameraError, match="没有相机服务"):
        cam.open()
    with pytest.raises(CameraError, match="未 open"):
        cam.read()
    assert camera_registry._items["service"] is ServiceCamera


def test_service_camera_read_semantics_and_heartbeat_stale(prefix):
    ft, clk = FakeTime(), FakeClock(50.0)
    w = S.ShmFrameWriter("high", 4, 6, time_fn=ft)
    w.write(frame(4, 6, 3), 7.5, 3)
    cam = ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4), clock=clk, time_fn=ft)
    try:
        cam.open()
        assert cam.service_pid == os.getpid() and not cam.disconnected
        s = cam.read()
        assert (s.seq, s.t_capture, s.t_receive, s.value.camera) == (3, 7.5, 50.0, "high")
        assert np.all(s.value.rgb == 3)
        ft.t += 1.5  # 服务心跳停了
        clk.advance(1.0)
        assert cam.disconnected
        s2 = cam.read()  # 仍返回最后一帧, t_capture 不前进
        assert (s2.seq, s2.t_capture, s2.t_receive) == (3, 7.5, 51.0)
        w.beat()  # 恢复
        assert not cam.disconnected
        w.write(frame(4, 6, 4), 8.0, 4)
        s3 = cam.read()
        assert s3.seq == 4 and np.all(s3.value.rgb == 4)
        assert cam.reconnect_success_count == 1
        w.beat(src_disconnected=True)  # 服务那边相机断了
        assert cam.disconnected
    finally:
        cam.close()
        w.close()


def test_service_camera_closed_service_is_disconnected_immediately(prefix):
    w = S.ShmFrameWriter("high", 4, 6)
    w.write(frame(4, 6, 1), 1.0, 1)
    cam = ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4))
    cam.open()
    try:
        w.close()
        assert cam.disconnected  # closed 标记, 不等 1 s 心跳
        assert cam.read().seq == 1
    finally:
        cam.close()


def test_service_restart_takeover_keeps_seq_monotonic(prefix):
    w1 = S.ShmFrameWriter("high", 4, 6)
    for s in range(1, 6):
        w1.write(frame(4, 6, s), float(s), s)
    cam = ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4), reattach_interval_s=0.0)
    cam.open()
    try:
        assert cam.read().seq == 5
        w1.close()
        assert cam.disconnected
        w2 = S.ShmFrameWriter("high", 4, 6)  # 新服务 (Windows: 读者还挂着, 段还在 -> 接管)
        try:
            if sys.platform == "win32":
                assert w2.took_over
            w2.write(frame(4, 6, 1), 9.0, 1)  # 新服务的源从 seq 1 开始
            s = cam.read()
            assert not cam.disconnected and s.t_capture == 9.0 and s.seq > 5 and np.all(s.value.rgb == 1)
            assert cam.reconnect_success_count == 1
        finally:
            w2.close()
    finally:
        cam.close()


def test_takeover_of_segment_crashed_mid_write(prefix):
    """旧写者崩在写下一帧的半路 (槽版本停在奇数): 新写者接管后该槽照常可用, 读者不会卡死在"正在写"。"""
    w1 = S.ShmFrameWriter("high", 4, 6, time_fn=FakeTime(time.perf_counter() - 10.0))  # 心跳停在 10 s 前
    w1.write(frame(4, 6, 1), 1.0, 1)
    w1._seg.slot_u[w1._count % w1.n_slots][S.S_VERSION] += 1
    w2 = S.ShmFrameWriter("high", 4, 6)
    try:
        assert w2.took_over
        for s in range(1, 5):  # 绕一圈多, 每个槽 (含崩掉的那个) 都写到
            w2.write(frame(4, 6, 10 + s), float(s), s)
            r = S.ShmFrameReader("high")
            fr = r.read()
            r.close()
            assert fr.seq == 1 + s and np.all(fr.rgb == 10 + s)
    finally:
        w2.close()
        w1._seg.close()  # = 死进程的句柄被 OS 回收 (不置 closed)


def test_takeover_refused_while_writer_alive(prefix):
    w1 = S.ShmFrameWriter("high", 4, 6)
    try:
        with pytest.raises(CameraError, match="还活着"):
            S.ShmFrameWriter("high", 4, 6)
    finally:
        w1.close()


@pytest.mark.skipif(sys.platform != "win32", reason="POSIX 上写者退出即 unlink, 不存在旧段")
def test_takeover_refused_on_layout_mismatch(prefix):
    w1 = S.ShmFrameWriter("high", 4, 6)
    r = S.ShmFrameReader("high")  # 读者挂着 -> 段不消失
    w1.close()
    try:
        with pytest.raises(CameraError, match="布局不同"):
            S.ShmFrameWriter("high", 8, 6)
    finally:
        r.close()


def test_windows_segment_vanishes_when_last_handle_closes(prefix):
    w = S.ShmFrameWriter("high", 4, 6)
    w.close()
    with pytest.raises(FileNotFoundError):
        S.ShmFrameReader("high")
    w2 = S.ShmFrameWriter("high", 8, 8)  # 全新段, 不是接管
    assert not w2.took_over
    w2.close()


def test_service_camera_geometry_mismatch_fails_fast(prefix):
    w = S.ShmFrameWriter("high", 4, 6)
    w.write(frame(4, 6, 1), 1.0, 1)
    try:
        cam = ServiceCamera(name="high", cfg=CameraCfg(name="high"))  # 默认 640x480
        with pytest.raises(CameraError, match="服务给的帧是 6x4x3"):
            cam.open()
    finally:
        w.close()


def test_service_camera_open_waits_for_first_frame(prefix):
    w = S.ShmFrameWriter("high", 4, 6)
    cfg = CameraCfg(name="high", width=6, height=4)
    try:
        with pytest.raises(CameraError, match="没有出第一帧"):
            ServiceCamera(name="high", cfg=cfg, first_frame_timeout_s=0.05).open()
        threading.Timer(0.05, lambda: w.write(frame(4, 6, 2), 2.0, 2)).start()
        cam = ServiceCamera(name="high", cfg=cfg, first_frame_timeout_s=3.0)
        cam.open()
        assert cam.read().seq == 2
        cam.close()
    finally:
        w.close()


def test_service_camera_open_refuses_stale_service(prefix):
    ft = FakeTime()
    w = S.ShmFrameWriter("high", 4, 6, time_fn=ft)
    w.write(frame(4, 6, 1), 1.0, 1)
    ft.t += 5.0
    try:
        with pytest.raises(CameraError, match="心跳"):
            ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4), time_fn=ft).open()
    finally:
        w.close()


def test_service_camera_concurrent_readers_threads(prefix):
    """同一 ServiceCamera 被两个线程同时 read (UI 预览定时器 + 录制线程): 不抛, 各自 seq 单调, 帧整。"""
    w = S.ShmFrameWriter("high", 48, 64)
    w.write(frame(48, 64, 1), 1e-3, 1)
    cam = ServiceCamera(name="high", cfg=CameraCfg(name="high", width=64, height=48))
    cam.open()
    stop, errs = threading.Event(), []

    def reader():
        last = 0
        while not stop.is_set():
            try:
                s = cam.read()
            except Exception as e:  # noqa: BLE001
                errs.append(repr(e))
                return
            if s.seq < last or not np.all(s.value.rgb == s.seq % 256):
                errs.append(f"seq {last} -> {s.seq}")
                return
            last = s.seq
    ts = [threading.Thread(target=reader) for _ in range(2)]
    try:
        for t in ts:
            t.start()
        for s in range(2, 2000):
            w.write(frame(48, 64, s), s * 1e-3, s)
        stop.set()
        for t in ts:
            t.join(5)
        assert not errs, errs
    finally:
        stop.set()
        cam.close()
        w.close()


def test_service_camera_close_only_detaches_self(prefix):
    w = S.ShmFrameWriter("high", 4, 6)
    w.write(frame(4, 6, 1), 1.0, 1)
    cfg = CameraCfg(name="high", width=6, height=4)
    a, b = ServiceCamera(name="high", cfg=cfg), ServiceCamera(name="high", cfg=cfg)
    a.open()
    b.open()
    try:
        a.close()
        w.write(frame(4, 6, 2), 2.0, 2)
        assert b.read().seq == 2 and not b.disconnected
        assert a.read().seq == 1 and not a.disconnected  # 关了的: 返回最后一帧 (同 OpenCVCamera), 不再刷新
    finally:
        b.close()
        w.close()


# =========================================================================== 统一工厂 / auto 选择
class StubCam:
    def __init__(self, name=None, clock=None, cfg=None, **_):
        self.name = name

    def open(self):
        pass

    def close(self):
        pass


def _live_writers(*names, time_fn=time.perf_counter):
    ws = [S.ShmFrameWriter(n, 4, 6, time_fn=time_fn) for n in names]
    for w in ws:
        w.write(frame(4, 6, 1), 1.0, 1)
    return ws


def test_auto_without_service_is_direct(prefix, monkeypatch):
    monkeypatch.setitem(camera_registry._items, "opencv", StubCam)
    said = []
    cams = F.make_cameras(hw_cfg("high", "wrist"), FakeClock(), say=said.append)
    assert set(cams) == {"high", "wrist"} and all(isinstance(c, StubCam) for c in cams.values())
    assert said == ["[cam] 相机来源: 直连 (没有相机服务在跑)"]


def test_auto_with_live_service_is_service(prefix):
    ws = _live_writers("high", "wrist")
    said = []
    try:
        cams = F.make_cameras(hw_cfg("high", "wrist"), FakeClock(), say=said.append)
        assert all(isinstance(c, ServiceCamera) for c in cams.values())
        assert said == [f"[cam] 相机来源: 服务 (pid {os.getpid()})"]
        for c in cams.values():
            c.open()
            assert c.read().seq == 1
            c.close()
    finally:
        for w in ws:
            w.close()


def test_auto_stale_or_closed_service_is_direct(prefix, monkeypatch):
    monkeypatch.setitem(camera_registry._items, "opencv", StubCam)
    ft = FakeTime(time.perf_counter() - 10.0)  # 心跳停在 10 s 前
    ws = _live_writers("high", "wrist", time_fn=ft)
    try:
        cams = F.make_cameras(hw_cfg("high", "wrist"), FakeClock(), say=None)
        assert all(isinstance(c, StubCam) for c in cams.values())
    finally:
        for w in ws:
            w.close()
    w = _live_writers("high")[0]
    r = S.ShmFrameReader("high")  # 挂着 (Windows 上段不消失), 但写者已 closed
    w.close()
    try:
        assert isinstance(F.make_cameras(hw_cfg("high"), FakeClock(), say=None)["high"], StubCam)
    finally:
        r.close()


def test_auto_partial_service_raises(prefix):
    ws = _live_writers("high")
    try:
        with pytest.raises(CameraError, match=r"缺 \['wrist'\]"):
            F.make_cameras(hw_cfg("high", "wrist"), FakeClock(), say=None)
    finally:
        for w in ws:
            w.close()


def test_forced_direct_and_forced_service(prefix, monkeypatch):
    monkeypatch.setitem(camera_registry._items, "opencv", StubCam)
    ws = _live_writers("high")
    said = []
    try:
        cams = F.make_cameras(hw_cfg("high", camera_source="direct"), FakeClock(), say=said.append)
        assert isinstance(cams["high"], StubCam) and "camera_source=direct" in said[-1]
    finally:
        for w in ws:
            w.close()
    cams = F.make_cameras(hw_cfg("high", camera_source="service"), FakeClock(), say=said.append)
    assert isinstance(cams["high"], ServiceCamera) and "没探测到活服务" in said[-1]
    with pytest.raises(CameraError, match="没有相机服务"):
        cams["high"].open()


def test_explicit_kind_skips_probe_and_print(prefix):
    said = []
    cams = F.make_cameras(hw_cfg("high"), FakeClock(), kind="fake", say=said.append)
    assert isinstance(cams["high"], FakeCamera) and said == []
    assert F.make_cameras(HardwareCfg(cameras=[]), FakeClock(), say=said.append) == {} and said == []


def test_make_camera_single_uses_auto(prefix, monkeypatch):
    monkeypatch.setitem(camera_registry._items, "opencv", StubCam)
    cc = CameraCfg(name="wrist", index=1, width=6, height=4)
    assert isinstance(F.make_camera(cc, FakeClock(), say=None), StubCam)
    ws = _live_writers("wrist")
    try:
        assert isinstance(F.make_camera(cc, FakeClock(), say=None), ServiceCamera)
    finally:
        ws[0].close()


def test_schema_camera_source_default_and_validation():
    assert hw_cfg("high").camera_source == "auto"
    assert load_profile("ref").hardware.camera_source == "auto"
    assert load_profile("ref", ["hardware.camera_source=service"]).hardware.camera_source == "service"
    from realstack.core.errors import ConfigError
    with pytest.raises(ConfigError):
        load_profile("ref", ["hardware.camera_source=bogus"])


def test_session_from_profile_picks_service_but_fake_arm_stays_fake(prefix, monkeypatch):
    from realstack.hw.session import HardwareSession
    monkeypatch.setitem(camera_registry._items, "opencv", StubCam)
    p = load_profile("ref", ["hardware.cameras=[{name: high, index: 0, width: 6, height: 4}, "
                             "{name: wrist, index: 1, width: 6, height: 4}]"])
    s = HardwareSession.from_profile(p, dry_run=True, clock=FakeClock())
    assert all(isinstance(c, StubCam) for c in s.cameras.values())  # 没服务: 直连 (旧行为)
    ws = _live_writers("high", "wrist")
    try:
        s = HardwareSession.from_profile(p, dry_run=True, clock=MonotonicClock())
        assert all(isinstance(c, ServiceCamera) for c in s.cameras.values())
        with s:  # 并行 open (连空臂) + 释放, 不影响服务
            assert s.cameras["high"].read().seq == 1
        assert all(not w._closed for w in ws)
        pf = p.model_copy(update={"hardware": p.hardware.model_copy(update={"arm": "fake"})})
        s = HardwareSession.from_profile(pf, dry_run=False, clock=FakeClock())
        assert all(isinstance(c, FakeCamera) for c in s.cameras.values())
    finally:
        for w in ws:
            w.close()


def test_collect_default_cameras_use_factory(prefix, monkeypatch):
    from realstack.apps import collect as C
    monkeypatch.setitem(camera_registry._items, "opencv", StubCam)
    p = load_profile("ref", ["hardware.cameras=[{name: high, index: 0, width: 6, height: 4}]"])
    assert isinstance(C._default_cameras(p, FakeClock())["high"], StubCam)
    ws = _live_writers("high")
    try:
        assert isinstance(C._default_cameras(p, FakeClock())["high"], ServiceCamera)
    finally:
        ws[0].close()


# =========================================================================== OpenCVCamera on_frame 钩子
class _Cap:
    def __init__(self, val=0):
        self.val = val
        self.n = 0

    def isOpened(self):
        return True

    def set(self, k, v):
        return True

    def grab(self):
        time.sleep(0.002)
        return True

    def retrieve(self):
        self.n += 1
        return True, np.full((4, 6, 3), self.n % 256, np.uint8)

    def release(self):
        pass


def test_opencv_on_frame_hook_called_and_errors_contained():
    got = []

    def cb(rgb, t, seq):
        got.append((rgb.shape, seq))
        if seq == 2:
            raise RuntimeError("boom")
    cam = OpenCVCamera(name="high", cfg=CameraCfg(name="high", index=0, width=6, height=4), clock=FakeClock(),
                       capture_factory=lambda i, b: _Cap(), on_frame=cb)
    cam.open()
    try:
        assert wait_until(lambda: len(got) >= 5)  # 回调抛异常后抓帧线程照常
        assert [s for _, s in got[:5]] == [1, 2, 3, 4, 5] and got[0][0] == (4, 6, 3)
        assert cam.on_frame_errors == 1 and not cam.disconnected
    finally:
        cam.close()


# =========================================================================== 服务本体


def fake_sources(made=None, disconnected=None):
    def factory(cc, hw, clock, on_frame):
        frames = [frame(cc.height, cc.width, v)[..., ::-1] for v in range(1, 50)]  # FakeCamera 按 BGR 收
        c = FakeCamera(name=cc.name, frames=frames, clock=clock)
        if disconnected is not None:
            c.disconnected = disconnected.get(cc.name, False)
        if made is not None:
            made[cc.name] = c
        return c
    return factory


def test_service_end_to_end_inprocess(prefix):
    said = []
    svc = CS.CameraService(hw_cfg("high", "wrist"), MonotonicClock(), source_factory=fake_sources(), poll_s=0.005,
                           say=said.append)
    with svc:
        cams = F.make_cameras(hw_cfg("high", "wrist"), MonotonicClock(), say=None)
        assert all(isinstance(c, ServiceCamera) for c in cams.values())
        for c in cams.values():
            c.open()
        s0 = cams["high"].read()
        assert wait_until(lambda: cams["high"].read().seq > s0.seq + 5)
        s = cams["wrist"].read()
        assert np.all(s.value.rgb == s.value.rgb.flat[0])  # FakeCamera 第 k 帧常数 k (经 BGR->RGB 不变)
        assert abs(time.perf_counter() - s.t_capture) < 2.0
        st = {x.name: x for x in svc.stats()}
        assert wait_until(lambda: {x.name: x for x in svc.stats()}["high"].fps > 0)
        assert st["high"].has_frame and st["high"].shape == (4, 6, 3) and not st["high"].disconnected
    # 服务退出: 客户端立刻 disconnected, 仍返回最后一帧
    assert all(c.disconnected for c in cams.values())
    last = cams["high"].read().seq
    assert cams["high"].read().seq == last
    for c in cams.values():
        c.close()
    assert said == []  # 尺寸与配置一致: 无告警


def test_service_mutex_only_one(prefix):
    a = CS.CameraService(hw_cfg("high"), source_factory=fake_sources(), say=None)
    b = CS.CameraService(hw_cfg("high"), source_factory=fake_sources(), say=None)
    made = {}
    c = CS.CameraService(hw_cfg("high"), source_factory=fake_sources(made), say=None)
    with a:
        with pytest.raises(CS.ServiceAlreadyRunning, match=f"pid {os.getpid()}"):
            b.start()
        assert not b.sources and not b.writers  # 没开相机就拒绝
    with c:  # 前一个退出后可以再起
        assert made["high"]._opened
    assert not made["high"]._opened  # stop 关相机


def test_service_start_failure_releases_everything(prefix):
    class Bad(FakeCamera):
        def open(self):
            raise CameraError("无法打开相机 index=1 (wrist)")
    good = {}

    def factory(cc, hw, clock, on_frame):
        if cc.name == "wrist":
            return Bad(name=cc.name, cfg=cc, clock=clock)
        return fake_sources(good)(cc, hw, clock, on_frame)
    svc = CS.CameraService(hw_cfg("high", "wrist"), source_factory=factory, say=None)
    with pytest.raises(CameraError, match="wrist"):
        svc.start()
    assert not good["high"]._opened and not svc.writers
    with pytest.raises(FileNotFoundError):  # 共享内存没留下
        S.ShmFrameReader("high")
    with CS.CameraService(hw_cfg("high"), source_factory=fake_sources(), say=None):  # 锁已放
        pass


def test_service_propagates_source_disconnect(prefix):
    disc = {"high": False}
    made = {}
    said = []
    with CS.CameraService(hw_cfg("high"), source_factory=fake_sources(made, disc), poll_s=0.005,
                          say=said.append):
        cam = ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4))
        cam.open()
        assert not cam.disconnected
        made["high"].disconnected = True
        assert wait_until(lambda: cam.disconnected)
        made["high"].disconnected = False
        assert wait_until(lambda: not cam.disconnected)
        cam.close()
    assert any("断连" in s for s in said) and any("恢复" in s for s in said)


def test_service_with_real_opencv_camera_push_path(prefix):
    """真 OpenCVCamera (假 VideoCapture) 经 on_frame 回调推帧: 读者 seq 与源相机 seq 一致, 像素一致。"""
    caps = {}

    def factory(cc, hw, clock, on_frame):
        return OpenCVCamera(name=cc.name, cfg=cc, clock=clock, on_frame=on_frame,
                            capture_factory=lambda i, b, n=cc.name: caps.setdefault(n, _Cap()))
    with CS.CameraService(hw_cfg("high"), MonotonicClock(), source_factory=factory, poll_s=10.0, say=None) as svc:
        cam = ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4))
        cam.open()
        s0 = cam.read()
        assert wait_until(lambda: cam.read().seq >= s0.seq + 5)  # poll_s=10 s: 新帧只可能来自推送
        s = cam.read()
        src = svc.sources["high"].read()
        assert src.seq >= s.seq
        assert np.all(s.value.rgb == (s.seq + WARMUP_FRAMES) % 256)  # _Cap 第 n 次 retrieve 填 n (预热 30 次)
        cam.close()


def test_service_warns_when_camera_ignores_resolution(prefix):
    said = []

    def factory(cc, hw, clock, on_frame):
        return FakeCamera(name=cc.name, frames=[np.zeros((8, 10, 3), np.uint8)], clock=clock)
    with CS.CameraService(hw_cfg("high"), source_factory=factory, say=said.append):
        r = S.ShmFrameReader("high")
        assert r.shape == (8, 10, 3)  # 段按相机实际出的帧建
        r.close()
        with pytest.raises(CameraError, match="服务给的帧是 10x8x3"):
            ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4)).open()
    assert any("实际出 10x8" in s for s in said)


# ---- 预览 ----
def test_compose_preview_layout():
    import cv2
    hi = np.zeros((480, 640, 3), np.uint8)
    hi[..., 0] = 200  # R
    stats = [CS.CamStat("high", seq=10, fps=29.9, has_frame=True),
             CS.CamStat("wrist", seq=3, disconnected=True, has_frame=True)]
    canvas = CS.compose_preview([("high", hi, (480, 640)), ("wrist", None, (480, 640))], stats, "footer")
    assert canvas.shape == (480 + CS.BAR_H, 1280, 3)
    assert canvas[300, 300].tolist() == [0, 0, 200]  # RGB -> BGR
    assert canvas[100:400, 700:1200].max() > 0  # wrist 无帧: 画了 "no frame" 字
    assert cv2 is not None


def test_run_view_stops_when_display_says_quit(prefix):
    shows = []

    class Disp:
        def show(self, canvas):
            shows.append(canvas.shape)
            return len(shows) < 3

        def close(self):
            pass
    with CS.CameraService(hw_cfg("high", "wrist"), source_factory=fake_sources(), say=None) as svc:
        CS.run_view(svc, Disp(), lambda: False)
    assert shows == [(4 + CS.BAR_H, 12, 3)] * 3


# ---- CLI ----
_CAMS_OV = ["--set", "hardware.cameras=[{name: high, index: 0, width: 6, height: 4}, "
                     "{name: wrist, index: 1, width: 6, height: 4}]"]


def _run_main_in_thread(argv, **kw):
    ready, stop, rc = threading.Event(), threading.Event(), []
    t = threading.Thread(target=lambda: rc.append(CS.cam_service_main(
        argv, source_factory=fake_sources(), stop_event=stop, on_ready=lambda svc: ready.set(), **kw)))
    t.start()
    return ready, stop, rc, t


def test_cam_service_main_no_view_serves_clients_then_exits(prefix, capsys):
    ready, stop, rc, t = _run_main_in_thread(["--profile", "ref", "--no-view", *_CAMS_OV])
    try:
        assert ready.wait(10)
        said = []
        cams = F.make_cameras(load_profile("ref", [_CAMS_OV[1]]).hardware, MonotonicClock(), say=said.append)
        assert all(isinstance(c, ServiceCamera) for c in cams.values()) and "服务 (pid" in said[0]
        for c in cams.values():
            c.open()
            assert c.read().value.rgb.shape == (4, 6, 3)
        # 第二个服务: 拒绝, 退出码 2
        assert CS.cam_service_main(["--profile", "ref", "--no-view", *_CAMS_OV],
                                   source_factory=fake_sources()) == 2
        assert all(not c.disconnected for c in cams.values())  # 第二个的失败不影响第一个
    finally:
        stop.set()
        t.join(10)
    assert rc == [0]
    assert all(c.disconnected for c in cams.values())
    for c in cams.values():
        c.close()
    out = capsys.readouterr().out
    assert "就绪" in out and "已有相机服务在跑" in out and "已退出" in out


def test_cam_service_main_view_path_with_stub_display(prefix):
    shows = []

    class Disp:
        def show(self, canvas):
            shows.append(1)
            return len(shows) < 2

        def close(self):
            shows.append("closed")
    rc = CS.cam_service_main(["--profile", "ref", *_CAMS_OV], source_factory=fake_sources(),
                             display_factory=Disp)
    assert rc == 0 and shows == [1, 1, "closed"]
    with pytest.raises(FileNotFoundError):
        S.ShmFrameReader("high")  # 退出后段消失 (没有读者挂着)


def test_cam_service_main_start_failure_returns_1(prefix, capsys):
    class Bad(FakeCamera):
        def open(self):
            raise CameraError("无法打开相机 index=0 (high)")
    rc = CS.cam_service_main(["--profile", "ref", "--no-view", *_CAMS_OV],
                             source_factory=lambda cc, hw, clock, on_frame: Bad(name=cc.name, cfg=cc, clock=clock))
    assert rc == 1 and "启动失败" in capsys.readouterr().out


def test_cli_dispatch_and_help_gbk():
    from realstack.apps import cli
    assert "cam-service" in cli.USAGE
    env = {**os.environ, "PYTHONIOENCODING": "gbk"}
    r = subprocess.run([sys.executable, "-m", "realstack", "cam-service", "--help"], capture_output=True, env=env,
                       cwd=str(REPO))
    assert r.returncode == 0, r.stderr.decode("gbk", "replace")
    assert "--no-view" in r.stdout.decode("gbk")


def test_service_lock_mutual_exclusion_and_release(prefix):
    a, b = S.ServiceLock(), S.ServiceLock()
    assert a.acquire() and not b.acquire()
    assert b.holder_pid() == os.getpid()
    a.release()
    assert b.acquire()
    b.release()

import numpy as np
import pytest

from realstack.apps import latency_probe
from realstack.apps.run import camera_latency_for
from realstack.config.calib import load_camera_latency, save_camera_latency
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.core.errors import ConfigError
from realstack.core.events import ListSink
from realstack.core.types import Image, Stamped
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.perception.hub import SensorHub
from realstack.perception.latency import decode_clock, measure, render_clock_frame, summarize
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyState


def test_render_then_decode_roundtrip():
    t = 1234.567891
    assert abs(decode_clock(render_clock_frame(t)) - t) < 1e-6


def test_decode_garbage_returns_none():
    assert decode_clock(np.full((480, 640, 3), 255, np.uint8)) is None


class _LagCamera:
    """read() 返回 "L 秒之前显示的那一帧" (直接按 now-L 渲染, 无帧间量化), t_receive = clock.now()。"""
    name = "high"

    def __init__(self, clock, lag, fail_every=0):
        self.clock, self.lag, self.fail_every, self.n = clock, lag, fail_every, 0

    def open(self): ...

    def close(self): ...

    DELIVERY = 0.006  # 帧采集后到被读到的延迟 (t_receive > t_capture)

    def read(self):
        self.n += 1
        now = self.clock.now()
        k = int((now - self.DELIVERY) * 30 + 1e-9)  # 1/30 s 网格上最新已采集的帧
        t_cap = k / 30.0
        if self.fail_every and self.n % self.fail_every == 0:
            bgr = np.full((480, 480, 3), 255, np.uint8)
        else:
            bgr = render_clock_frame(t_cap - self.lag)  # 采集时刻屏幕上显示的是 lag 之前的时钟
        return Stamped(Image(rgb=np.ascontiguousarray(bgr[..., ::-1]), camera="high"), t_cap, now, k)


def test_measure_recovers_injected_latency():
    clock = FakeClock(100.0)
    res = measure(_LagCamera(clock, 0.085), lambda img: None, clock, 5.0)
    assert abs(res["median_ms"] - 85) < 2.0
    assert res["n"] >= 100 and res["n_decode_fail"] == 0


def test_measure_skips_repeated_seq_and_survives_read_errors():
    from realstack.core.errors import CameraError
    clock = FakeClock(0.0)
    cam = _LagCamera(clock, 0.05)
    orig = cam.read
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] % 5 == 0:
            raise CameraError("boom")
        return orig()
    cam.read = flaky
    # 轮询快于帧率 (每轮 10ms) -> 同一帧会被读多次, 必须只计一次
    import realstack.perception.latency as L
    old = L.ROUND_PERIOD_S
    L.ROUND_PERIOD_S = 0.01
    try:
        res = measure(cam, lambda img: None, clock, 4.0)
    finally:
        L.ROUND_PERIOD_S = old
    assert res["n_read_fail"] > 0 and res["n_dup"] > 0
    assert res["n"] <= 4.0 * 30 + 1
    assert abs(res["median_ms"] - 50) < 2.0


def test_probe_fails_clearly_when_no_first_frame(tmp_path):
    from realstack.core.errors import CameraError

    class Dead(_LagCamera):
        def read(self):
            raise CameraError("no frame")
    clock = FakeClock(0.0)
    with pytest.raises(ConfigError, match="无帧"):
        latency_probe.latency_probe_main(
            ["--camera", "high", "--out", str(tmp_path / "x.yaml"), "--set", _mapping_override(tmp_path)],
            display_factory=lambda: (lambda img: None, lambda: None),
            camera_factory=lambda p, cc: Dead(clock, 0.05), clock=clock)


def test_missing_or_corrupt_latency_file_warns_not_raises(tmp_path):
    warns = []
    p = load_profile("ref", [f"hardware.camera_latency_file={(tmp_path / 'nope.yaml').as_posix()}",
                             _mapping_override(tmp_path)])
    assert camera_latency_for(p, warns.append) == {}
    bad = tmp_path / "bad.yaml"
    bad.write_text("cameras: [1, 2", encoding="utf-8")
    p = load_profile("ref", [f"hardware.camera_latency_file={bad.as_posix()}", _mapping_override(tmp_path)])
    assert camera_latency_for(p, warns.append) == {}
    assert len(warns) == 2 and all("不使用" in w for w in warns)


@pytest.mark.parametrize("lat", [None, 0.1])
def test_frozen_capture_goes_stale_with_and_without_latency(lat):
    clock = FakeClock(10.0)
    st = SafetyState(ListSink(), clock)

    class Frozen:
        name = "high"

        def read(self):  # t_capture 冻结, t_receive 随时间走 (OpenCVCamera 断线后的行为)
            return Stamped(Image(rgb=np.zeros((4, 4, 3), np.uint8), camera="high"), 10.0, clock.now(), 1)
    cams = {"high": Frozen()}
    hub = SensorHub(FakeArm(q0=np.full(7, 0.1), clock=clock), FakeGripper(width0=0.03, clock=clock), cams, clock,
                    FaultCounter("arm", 3, st), {"high": FaultCounter("high", 3, st)}, stale_after_s=0.5,
                    camera_latency_s=None if lat is None else {"high": lat})
    assert hub.snapshot(0).stale["high"] is False
    clock.advance(0.45)
    assert hub.snapshot(1).stale["high"] is (lat is not None)  # 0.45+0.1 > 0.5; 0.45 < 0.5
    clock.advance(0.3)
    assert hub.snapshot(2).stale["high"] is True


def test_measure_counts_decode_failures():
    clock = FakeClock(0.0)
    res = measure(_LagCamera(clock, 0.05, fail_every=3), lambda img: None, clock, 5.0)
    assert abs(res["n_decode_fail"] / res["n_rounds"] - 1 / 3) < 0.03
    assert res["n"] + res["n_decode_fail"] + res["n_dup"] + res["n_read_fail"] == res["n_rounds"]


def test_summarize_rejects_few_samples():
    with pytest.raises(ConfigError):
        summarize([0.05] * 10)


def test_calib_roundtrip_and_incomplete_rejected(tmp_path):
    e = dict(median_ms=80.0, p90_ms=90.0, n=100, index=0, width=640, height=480, measured_at="x")
    save_camera_latency(tmp_path / "c.yaml", {"high": e})
    assert load_camera_latency(tmp_path / "c.yaml") == {"high": e}
    with pytest.raises(ConfigError):
        save_camera_latency(tmp_path / "d.yaml", {"high": {"median_ms": 1}})


def _profile(tmp_path, index):
    f = tmp_path / "lat.yaml"
    save_camera_latency(f, {"high": dict(median_ms=100.0, p90_ms=110.0, n=50, index=index, width=640, height=480,
                                         measured_at="t")})
    return load_profile("ref", [f"hardware.camera_latency_file={f.as_posix()}", _mapping_override(tmp_path)])


def _mapping_override(tmp_path):
    m = tmp_path / "cam_mapping.json"
    m.write_text('{"cam_high": 0, "cam_wrist": 1}', encoding="utf-8")
    return f"hardware.cam_mapping_file={m.as_posix()}"


def test_hub_applies_latency_only_when_matching(tmp_path):
    warns = []
    p_ok = _profile(tmp_path, 0)
    from realstack.hw.cameras.mapping import resolve_camera_indices
    cur = resolve_camera_indices(p_ok.hardware)["high"]
    # 不匹配: 标定 index 与解析出的 index 不同
    bad = _profile(tmp_path, cur + 1)
    assert camera_latency_for(bad, warns.append) == {}
    assert warns and "不匹配" in warns[0]
    # 匹配
    good = _profile(tmp_path, cur)
    lat = camera_latency_for(good, warns.append)
    assert lat == {"high": pytest.approx(0.1)}

    clock = FakeClock(10.0)
    st = SafetyState(ListSink(), clock)

    class Cam:
        def __init__(self, name):
            self.name = name

        def read(self):
            return Stamped(Image(rgb=np.zeros((4, 4, 3), np.uint8), camera=self.name), clock.now(), clock.now(), 1)

    cams = {"high": Cam("high"), "wrist": Cam("wrist")}
    cf = {n: FaultCounter(n, 3, st) for n in cams}
    hub = SensorHub(FakeArm(q0=np.full(7, 0.1), clock=clock), FakeGripper(width0=0.03, clock=clock), cams, clock,
                    FaultCounter("arm", 3, st), cf, stale_after_s=0.5, camera_latency_s={"high": 0.6})
    s = hub.snapshot(0)
    assert s.images["high"].t_capture == pytest.approx(10.0 - 0.6)
    assert s.stale["high"] is True          # 估计采集时刻已超 0.5 s -> 陈旧
    assert s.images["wrist"].t_capture == 10.0 and s.stale["wrist"] is False
    # 未给定 -> 同 Plan 1
    hub2 = SensorHub(FakeArm(q0=np.full(7, 0.1), clock=clock), FakeGripper(width0=0.03, clock=clock), cams, clock,
                     FaultCounter("arm", 3, st), cf)
    assert hub2.snapshot(0).stale["high"] is False


def test_cli_dispatch_and_probe_writes_merged_file(tmp_path, capsys):
    out = tmp_path / "cal.yaml"
    save_camera_latency(out, {"wrist": dict(median_ms=5.0, p90_ms=6.0, n=40, index=1, width=640, height=480,
                                            measured_at="t")})
    clock = FakeClock(0.0)
    shown = []
    rc = latency_probe.latency_probe_main(
        ["--camera", "high", "--duration", "3", "--out", str(out), "--set", _mapping_override(tmp_path)],
        display_factory=lambda: (shown.append, lambda: None),
        camera_factory=lambda profile, cc: _LagCamera(clock, 0.07), clock=clock)
    assert rc == 0 and shown
    d = load_camera_latency(out)
    assert set(d) == {"high", "wrist"} and abs(d["high"]["median_ms"] - 70) < 1.0
    assert "偏大" in capsys.readouterr().out

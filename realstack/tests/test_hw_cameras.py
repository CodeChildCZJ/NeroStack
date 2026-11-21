"""OpenCV 相机线程 + 映射测试 (全部注入假 VideoCapture, 不开真相机)。

对标: LeRobot cameras/opencv 测试(mock VideoCapture)。
差异: 线程用 wait_until 轮询事件, 无固定 sleep 断言。
"""
import json
import time

import numpy as np
import pytest

from realstack.config.schema import CameraCfg, HardwareCfg
from realstack.core.clock import FakeClock
from realstack.core.errors import CameraError, ConfigError
from realstack.hw.base import camera_registry
from realstack.hw.cameras import opencv_cam
from realstack.hw.cameras.mapping import resolve_camera_indices
from realstack.hw.cameras.opencv_cam import FAIL_THRESHOLD, WARMUP_FRAMES, OpenCVCamera


def wait_until(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.002)
    return False


class FakeCap:
    """script: 每次 grab 取下一项 (True/False); 耗尽后 grab 睡 5ms 并返回 default。"""

    def __init__(self, opened=True, script=(), default=True, frame=None):
        self.opened = opened
        self.script = list(script)
        self.default = default
        self.frame = frame if frame is not None else np.zeros((4, 6, 3), np.uint8)
        self.grabs = 0
        self.props = {}
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, k, v):
        self.props[k] = v
        return True

    def grab(self):
        self.grabs += 1
        if self.script:
            return self.script.pop(0)
        time.sleep(0.005)
        return self.default

    def retrieve(self):
        return True, self.frame.copy()

    def release(self):
        self.released = True


def make_cam(caps, **kw):
    caps = list(caps)
    calls = []

    def factory(index, backend):
        calls.append((index, backend))
        return caps.pop(0) if len(caps) > 1 else caps[0]

    cam = OpenCVCamera(name="high", cfg=CameraCfg(name="high", index=3), clock=FakeClock(5.0),
                       capture_factory=factory, **kw)
    return cam, calls


def test_registered():
    assert camera_registry._items["opencv"] is OpenCVCamera


def test_open_failure_raises_camera_error():
    cam, _ = make_cam([FakeCap(opened=False)])
    with pytest.raises(CameraError):
        cam.open()


def test_bgr_to_rgb_and_props_and_warmup():
    frame = np.zeros((4, 6, 3), np.uint8)
    frame[..., 0] = 10  # B
    frame[..., 2] = 200  # R
    cap = FakeCap(frame=frame)
    cam, calls = make_cam([cap])
    cam.open()
    try:
        assert calls[0][0] == 3
        assert cap.props[opencv_cam.cv2.CAP_PROP_BUFFERSIZE] == 1
        assert cap.props[opencv_cam.cv2.CAP_PROP_FRAME_WIDTH] == 640
        assert wait_until(lambda: cap.grabs > WARMUP_FRAMES + 1)
        s = cam.read()
        assert s.value.camera == "high"
        assert s.value.rgb[0, 0].tolist() == [200, 0, 10]
        assert s.t_capture == 5.0 and s.seq >= 1
    finally:
        cam.close()
    assert cap.released


def test_read_before_any_frame_raises():
    cam, _ = make_cam([FakeCap()])
    with pytest.raises(CameraError):
        cam.read()


def test_disconnect_keeps_last_frame_then_reconnect_continues_seq():
    clk = FakeClock(1.0)
    # 预热 30 次 grab 之后: 3 次好帧, 然后 30 次失败 -> 断连
    cap1 = FakeCap(script=[True] * WARMUP_FRAMES + [True] * 3 + [False] * FAIL_THRESHOLD)
    cap2 = FakeCap(opened=False)  # 闸门: 测试放行前重连一直失败
    cam = OpenCVCamera(name="high", cfg=CameraCfg(name="high", index=0), clock=clk,
                       capture_factory=_seq_factory([cap1, cap2]), reconnect_interval=0.02)
    cam.open()
    try:
        assert wait_until(lambda: cam.disconnected)
        # 断连后 clock 前进, 但最后一帧的 t_capture 不动
        clk.advance(10.0)
        s = cam.read()
        assert s.t_capture == 1.0 and s.t_receive == 11.0
        assert cam.reconnect_success_count == 0
        cap2.opened = True
        assert wait_until(lambda: cam.reconnect_success_count == 1)
        assert cap1.released
        assert wait_until(lambda: cam.read().seq > 4)  # 重连后 seq 继续累加(未清零)
        assert cam.read().t_capture == 11.0
        assert cam.drop_count >= FAIL_THRESHOLD
    finally:
        cam.close()


def _seq_factory(caps):
    caps = list(caps)

    def f(index, backend):
        return caps.pop(0) if len(caps) > 1 else caps[0]
    return f


def test_reconnect_failure_retries():
    cap1 = FakeCap(script=[True] * (WARMUP_FRAMES + 1) + [False] * FAIL_THRESHOLD)
    cam = OpenCVCamera(name="high", cfg=CameraCfg(name="high", index=0), clock=FakeClock(),
                       capture_factory=_seq_factory([cap1, FakeCap(opened=False), FakeCap()]),
                       reconnect_interval=0.01)
    cam.open()
    try:
        assert wait_until(lambda: cam.reconnect_success_count == 1)
        assert cam.reconnect_attempts >= 2
    finally:
        cam.close()


def _hw(tmp_path, mapping=None, idx=None):
    mf = None
    if mapping is not None:
        mf = tmp_path / "m.json"
        mf.write_text(json.dumps(mapping))
    return HardwareCfg(cameras=[CameraCfg(name="high", index=idx), CameraCfg(name="wrist")],
                       cam_mapping_file=mf)


def test_mapping_from_file(tmp_path):
    hw = HardwareCfg(cameras=[CameraCfg(name="high"), CameraCfg(name="wrist")],
                     cam_mapping_file=_hw(tmp_path, {"cam_wrist": 1, "cam_high": 0}).cam_mapping_file)
    assert resolve_camera_indices(hw) == {"high": 0, "wrist": 1}


def test_explicit_index_overrides_file(tmp_path):
    hw = _hw(tmp_path, {"cam_wrist": 1, "cam_high": 0}, idx=7)
    assert resolve_camera_indices(hw) == {"high": 7, "wrist": 1}


def test_no_index_no_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        resolve_camera_indices(_hw(tmp_path))


def test_missing_key_raises(tmp_path):
    with pytest.raises(ConfigError):
        resolve_camera_indices(_hw(tmp_path, {"cam_high": 0}))


def test_camera_resolves_index_via_hw(tmp_path):
    hw = _hw(tmp_path, {"cam_wrist": 1, "cam_high": 0})
    cam = OpenCVCamera(name="wrist", cfg=hw.cameras[1], clock=FakeClock(), hw=hw,
                       capture_factory=lambda i, b: (calls.append(i), FakeCap())[1])
    calls = []
    cam.open()
    cam.close()
    assert calls == [1]


def test_reopen_after_close_resets_state_no_leak():
    cap1, cap2 = FakeCap(), FakeCap()
    cam, _ = make_cam([cap1, cap2])
    cam.open()
    cam.disconnected = True  # 模拟上一会话残留
    cam.close()
    assert cap1.released
    cam.open()
    try:
        assert cam.disconnected is False and cam.read is not None
        assert wait_until(lambda: cap2.grabs > WARMUP_FRAMES + 1)
        assert not cap2.released
    finally:
        cam.close()
    assert cap2.released


def test_exception_in_frame_iteration_counts_as_failure():
    class BoomCap(FakeCap):
        def retrieve(self):
            if self.grabs > WARMUP_FRAMES:
                raise RuntimeError("boom")
            return super().retrieve()

    cap = BoomCap()  # 预热后一帧都不出: 关掉 open 的首帧等待, 只验线程不死
    cam, _ = make_cam([cap, FakeCap(opened=False)], reconnect_interval=0.02, first_frame_timeout_s=0)
    cam.open()
    try:
        assert wait_until(lambda: cam.disconnected)  # 线程没死, 连续失败后判断连
        assert cam._thread.is_alive()
    finally:
        cam.close()


def test_unknown_backend_raises_config_error():
    from types import SimpleNamespace
    cfg = SimpleNamespace(name="high", index=3, backend="bogus", width=640, height=480, fps=30)
    cam = OpenCVCamera(name="high", cfg=cfg, clock=FakeClock(5.0), capture_factory=lambda i, b: FakeCap())
    with pytest.raises(ConfigError):
        cam.open()


def test_factory_exception_becomes_camera_error():
    def boom(index, backend):
        raise OSError("usb gone")

    cam = OpenCVCamera(name="high", cfg=CameraCfg(name="high", index=3), clock=FakeClock(5.0),
                       capture_factory=boom)
    with pytest.raises(CameraError):
        cam.open()


def test_open_waits_for_first_frame_and_times_out_with_camera_error():
    """上机实测 (2026-11-10): open 返回后立刻 snapshot 曾抛 '还没有任何帧'; 现在 open 等到首帧才返回。"""
    cam, _ = make_cam([FakeCap()])
    cam.open()
    try:
        assert cam.read().value is not None  # 不需要再等
    finally:
        cam.close()

    class NeverCap(FakeCap):
        def grab(self):
            self.grabs += 1
            return self.grabs <= WARMUP_FRAMES

    cam2, _ = make_cam([NeverCap()], first_frame_timeout_s=0.2)
    with pytest.raises(CameraError, match="第一帧"):
        cam2.open()
    assert cam2._thread is None

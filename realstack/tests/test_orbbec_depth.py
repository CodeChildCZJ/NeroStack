"""Orbbec 深度通路 (默认关): 配置 / 共享内存 uint16 段 + 内参文件 / OrbbecV1Camera (假 SDK) / 相机服务 + 客户端 /
采集写盘 (16-bit PNG + config.json) / hdf5 事后挂深度。

对标: pyorbbecsdk v1.3.4 examples (depth_color_sync_align_viewer / multi_device / save_pointcloud_to_disk) 的 API 面,
     这里用假 SDK 模块 (同名方法) 驱动; 其余同 test_cam_service.py (假帧, 不开真相机, 共享内存前缀每测试独有)。
差异: 不需要硬件, 不 import 真 pyorbbecsdk (new_machine 环境里装的是 v2, 正好验证"拒绝 v2"那条)。
"""
from __future__ import annotations

import itertools
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.apps import cam_service as CS
from realstack.config.loader import load_profile
from realstack.config.schema import CameraCfg, DepthCfg, HardwareCfg
from realstack.core.clock import FakeClock, MonotonicClock
from realstack.core.errors import CameraError, ConfigError, ContractError
from realstack.core.types import ArmState, DepthImage, Stamped
from realstack.hw.cameras import factory as F
from realstack.hw.cameras import orbbec_cam as OC
from realstack.hw.cameras import shm as S
from realstack.hw.cameras.service_cam import ServiceCamera
from realstack.hw.fake.camera import FakeCamera, FakeDepthCamera

_N = itertools.count()
SER_HIGH, SER_WRIST = "CHADB420053", "CH2SA33006E"


@pytest.fixture
def prefix(monkeypatch):
    p = f"rsd{os.getpid()}_{next(_N)}_"
    monkeypatch.setenv(S.PREFIX_ENV, p)
    return p


def wait_until(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.002)
    return False


def hw_cfg(*names, h=4, w=6, depth=None):
    kw = {} if depth is None else {"depth": depth}
    return HardwareCfg(cameras=[CameraCfg(name=n, index=i, width=w, height=h) for i, n in enumerate(names)], **kw)


def depth_on(cams=("high",)):
    return DepthCfg(enabled=True, cameras=list(cams), serials={"high": SER_HIGH, "wrist": SER_WRIST},
                    depth_width=6, depth_height=4)  # 深度 profile = 假彩色尺寸 (cam-service 要求同尺寸)


# =========================================================================== 配置
def test_depth_config_default_off_and_validation():
    hw = hw_cfg("high", "wrist")
    assert hw.depth.enabled is False and not hw.depth_enabled_for("high")
    with pytest.raises(ConfigError, match="序列号"):
        hw_cfg("high", depth=DepthCfg(enabled=True, cameras=["high"]))
    with pytest.raises(ConfigError, match="hardware.cameras"):
        hw_cfg("high", depth=DepthCfg(enabled=True, cameras=["nope"], serials={"nope": "x"}))
    with pytest.raises(ConfigError, match="重复"):
        hw_cfg("high", "wrist", depth=DepthCfg(enabled=True, cameras=["high", "wrist"],
                                                serials={"high": "A", "wrist": "A"}))
    on = hw_cfg("high", "wrist", depth=depth_on())
    assert on.depth_enabled_for("high") and not on.depth_enabled_for("wrist")
    # 关着时乱填 cameras / 不给序列号不报错 (默认关 = 旧行为, 不多管)
    assert not hw_cfg("high", depth=DepthCfg(cameras=["zzz"])).depth_enabled_for("zzz")


def test_depth_config_via_cli_overrides():
    p = load_profile("collect_software_fast", ["hardware.depth.enabled=true",
                                               f"hardware.depth.serials.high={SER_HIGH}",
                                               "hardware.depth.serials.wrist=123"])
    assert p.hardware.depth.enabled and p.hardware.depth.serials == {"high": SER_HIGH, "wrist": "123"}
    assert p.hardware.depth_enabled_for("high") and not p.hardware.depth_enabled_for("wrist")
    assert load_profile("collect_software_fast").hardware.depth.enabled is False


# =========================================================================== 共享内存
def test_color_segment_layout_unchanged(prefix):
    """彩色段: 类型码格 = 0, 段大小 / 步长 = 旧公式 (老客户端照读)。"""
    assert S.layout(480, 640, 3, 3) == S.layout(480, 640, 3, 3, 1)
    stride_old = S.SLOT_HEADER_BYTES + (480 * 640 * 3 + 63) // 64 * 64
    assert S.layout(480, 640, 3, 3)[0] == stride_old
    wr = S.ShmFrameWriter("high", 4, 6, 3)
    try:
        assert int(wr._seg.u[S.H_DTYPE]) == 0 and wr.dtype == np.uint8
        r = S.ShmFrameReader("high")
        assert r.dtype == np.uint8
        r.close()
    finally:
        wr.close()


def test_uint16_depth_segment_roundtrip_and_mismatch(prefix):
    name = S.depth_segment_camera("high")
    wr = S.ShmFrameWriter(name, 4, 6, 1, dtype=np.uint16)
    try:
        d = (np.arange(24, dtype=np.uint16).reshape(4, 6, 1) * 1000)
        assert wr.write(d, 12.5, 7)
        r = S.ShmFrameReader(name)
        fr = r.read()
        assert r.dtype == np.uint16 and fr.data.dtype == np.uint16 and np.array_equal(fr.data, d)
        assert fr.t_capture == 12.5 and fr.seq == 7
        with pytest.raises(CameraError, match="uint16"):
            wr.write(d.astype(np.uint8), 13.0, 8)
        r.close()
        with pytest.raises(ValueError):
            S.ShmFrameWriter("x", 2, 2, 1, dtype=np.float32)
    finally:
        wr.close()


def test_takeover_refuses_dtype_change(prefix):
    if os.name != "nt":
        pytest.skip("Windows 段语义 (读者挂着段才在)")
    wr = S.ShmFrameWriter("cam", 4, 6, 2)
    r = S.ShmFrameReader("cam")
    wr.close()
    try:
        with pytest.raises(CameraError, match="布局不同"):
            S.ShmFrameWriter("cam", 4, 6, 2, dtype=np.uint16)  # 同形状, 不同像素类型
    finally:
        r.close()


def test_meta_file_instance_check(prefix):
    S.write_meta("high", 42, {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
    try:
        assert S.read_meta("high", 42)["K"][0][0] == 1
        assert S.read_meta("high", 43) is None            # 上一个服务的旧文件
        assert S.read_meta("high") is not None
    finally:
        S.remove_meta("high")
    assert S.read_meta("high") is None


# =========================================================================== 假 SDK
NAN = float("nan")


class FakeSDK:
    """pyorbbecsdk v1 的最小假模块: Context/Pipeline/Config/枚举/出厂标定列表。取帧 = 调用方自己轮询
    wait_for_frames(ms) (真后端不用 SDK 帧回调); 每次等 period 出一个 frameset, 暂停时等满超时返回 None。
    Pipeline 记录 stop() 那一刻还有没有线程在 wait_for_frames 里 / 调用过它的线程是否还活着 (死锁回归)。"""

    class OBSensorType:
        COLOR_SENSOR, DEPTH_SENSOR = "color", "depth"

    class OBFormat:
        RGB, BGR, MJPG, YUYV, Y11, Y12, Y16 = "RGB", "BGR", "MJPG", "YUYV", "Y11", "Y12", "Y16"

    class OBAlignMode:
        HW_MODE, SW_MODE, DISABLE = "HW", "SW", "OFF"

    DCW_DEPTH = [(640, 480, 30), (1024, 768, 10), (1024, 768, 5), (640, 360, 30), (512, 384, 30), (320, 240, 30)]

    def __init__(self, serials=(SER_HIGH,), color_wh=(6, 4), scale=1.0, depth_every=3, depth_offset_us=-10_000,
                 formats=("RGB",), depth_formats=("Y11", "Y12"), depth_profiles=None, d2c=True, period=0.002,
                 calib=None, hidden_serials=()):
        self.serials = list(serials)
        self.hidden_serials = set(hidden_serials)  # 枚举时报 "" 的 (实测: 第二台 OpenNI DCW), 建 device 后才读得到
        self.opened_by_index = []
        self.color_wh = color_wh
        self.scale = scale
        self.depth_every = depth_every
        self.depth_offset_us = depth_offset_us
        self.formats = formats
        self.depth_formats = depth_formats          # DCW: 只有 Y11 / Y12
        self.depth_profiles = depth_profiles or [(6, 4, 30), (6, 3, 30), *self.DCW_DEPTH]
        self.d2c = d2c                              # align HW/SW 时深度输出 = 彩色尺寸 (对齐生效)
        self.period = period
        self.calib = dcw_calib() if calib is None else calib
        self.paused = threading.Event()
        self.pipelines = []
        self.starts = 0
        sdk = self

        class Config:
            def __init__(self):
                self.streams, self.align = [], None

            def enable_stream(self, p):
                self.streams.append(p)

            def set_align_mode(self, m):
                self.align = m

        class Context:
            def query_devices(self):
                return _DevList(sdk)

        class Pipeline:
            def __init__(self, dev):
                self.dev, self.synced, self.config = dev, False, None
                self.started = self.stopped = self.started_with_callback = False
                self.k = 0
                self.inside = 0                 # 此刻在 wait_for_frames 里的线程数
                self.waiters = set()            # 调过 wait_for_frames 的线程
                self.inside_at_stop = self.waiters_alive_at_stop = None
                self.calls_after_stop = 0
                sdk.pipelines.append(self)

            def get_stream_profile_list(self, sensor):
                return _ProfList(sdk, sensor)

            def enable_frame_sync(self):
                self.synced = True

            def start(self, config, *callback):
                self.config, self.started = config, True
                self.started_with_callback = bool(callback)
                sdk.starts += 1

            def stop(self):
                self.inside_at_stop = self.inside
                self.waiters_alive_at_stop = sum(t.is_alive() for t in self.waiters)
                self.stopped = True

            def wait_for_frames(self, timeout_ms):
                if self.stopped or not self.started:
                    self.calls_after_stop += 1
                    return None
                self.waiters.add(threading.current_thread())
                self.inside += 1
                try:
                    if sdk.paused.is_set():
                        time.sleep(timeout_ms / 1000)
                        return None
                    time.sleep(sdk.period)
                    self.k += 1
                    return sdk._frameset(self, self.k)
                finally:
                    self.inside -= 1

        self.Config, self.Context, self.Pipeline = Config, Context, Pipeline

    def _frameset(self, pipe, k):
        cp, dp = pipe.config.streams
        w, h = cp.w, cp.h
        ts = k * 33_333
        color = _Frame(w, h, self.OBFormat.RGB, np.full(h * w * 3, k % 256, np.uint8), ts)
        depth = None
        if (k - 1) % self.depth_every == 0:
            aligned = pipe.config.align in (self.OBAlignMode.HW_MODE, self.OBAlignMode.SW_MODE) and self.d2c
            dw, dh = (w, h) if aligned else (dp.w, dp.h)
            raw = np.full(dh * dw, 1000 + k, "<u2")
            depth = _Frame(dw, dh, dp.fmt, raw.view(np.uint8), ts + self.depth_offset_us, self.scale)
        return NS(get_color_frame=lambda: color, get_depth_frame=lambda: depth)


class _Frame:
    def __init__(self, w, h, fmt, data, ts_us, scale=1.0):
        self.w, self.h, self.fmt, self.data, self.ts, self.scale = w, h, fmt, data, ts_us, scale

    def get_width(self):
        return self.w

    def get_height(self):
        return self.h

    def get_format(self):
        return self.fmt

    def get_data(self):
        return self.data

    def get_timestamp_us(self):
        return self.ts

    def get_depth_scale(self):
        return self.scale


class _Prof:
    def __init__(self, w, h, fps, fmt):
        self.w, self.h, self.fps, self.fmt = w, h, fps, fmt

    def get_width(self):
        return self.w

    def get_height(self):
        return self.h

    def get_fps(self):
        return self.fps

    def get_format(self):
        return self.fmt


class _ProfList:
    def __init__(self, sdk, sensor):
        self.sdk, self.sensor = sdk, sensor

    def get_video_stream_profile(self, w, h, fmt, fps):
        if self.sensor == "color":
            if fmt in self.sdk.formats and (w, h) == self.sdk.color_wh:
                return _Prof(w, h, fps, fmt)
            raise RuntimeError(f"no color profile {w}x{h} {fmt}")
        if fmt in self.sdk.depth_formats:  # SDK v1: 0 = ANY
            for pw, ph, pf in self.sdk.depth_profiles:
                if w in (0, pw) and h in (0, ph) and fps in (0, pf):
                    return _Prof(pw, ph, pf, fmt)
        raise RuntimeError(f"no depth profile {w}x{h}@{fps} {fmt}")


class _CalibList:  # SDK v1 CameraParamList
    def __init__(self, params):
        self.params = params

    def get_count(self):
        return len(self.params)

    def get_camera_param(self, i):
        return self.params[i]


class _DevList:
    def __init__(self, sdk):
        self.sdk = sdk

    def get_count(self):
        return len(self.sdk.serials)

    def get_device_serial_number_by_index(self, i):
        s = self.sdk.serials[i]
        return "" if s in self.sdk.hidden_serials else s

    def _dev(self, s):
        info = NS(get_name=lambda: "DaBai DCW", get_pid=lambda: 0x0659, get_firmware_version=lambda: "fake",
                  get_serial_number=lambda: s)
        return NS(serial=s, get_device_info=lambda: info,
                  get_calibration_camera_param_list=lambda: _CalibList(self.sdk.calib))

    def get_device_by_serial_number(self, s):
        if s in self.sdk.hidden_serials:  # 真 SDK: 枚举里序列号为空的设备按序列号找不到
            raise RuntimeError(f"no device with serial {s}")
        return self._dev(s)

    def get_device_by_index(self, i):
        self.sdk.opened_by_index.append(i)
        return self._dev(self.sdk.serials[i])


def cam_param(depth_wh=(6, 4), f=5.0, rgb_wh=(16, 9), rgb_f=200.0, rot=None, trans=(-25.0, 0.0, 0.5)):
    """一条出厂标定 (OBCameraParam 形状): fy = fx + 1, 主点 = 中心; rot 3x3 float32, transform 3 个 mm。"""
    def intr(wh, fx):
        return NS(fx=fx, fy=fx + 1, cx=wh[0] / 2, cy=wh[1] / 2, width=wh[0], height=wh[1])
    dist = NS(k1=0.1, k2=0.0, k3=0.0, k4=0.0, k5=0.0, k6=0.0, p1=0.0, p2=0.0)
    return NS(rgb_intrinsic=intr(rgb_wh, rgb_f), depth_intrinsic=intr(depth_wh, f), rgb_distortion=dist,
              depth_distortion=dist, transform=NS(rot=np.eye(3, dtype=np.float32) if rot is None else rot,
                                                  transform=np.array(trans, np.float32)))


def dcw_calib():
    """仿 DCW 出厂标定列表: RGB 内参各条相同 (16:9), 深度分辨率各条不同; 第 0 条全 NaN 且深度也是 6x4 (要被跳过)。"""
    return [cam_param(depth_wh=(6, 4), f=NAN, rgb_f=NAN, trans=(NAN, 0.0, 0.0)),
            cam_param(depth_wh=(640, 480), f=470.0), cam_param(depth_wh=(6, 4), f=5.0),
            cam_param(depth_wh=(6, 3), f=4.0), cam_param(depth_wh=(16, 9), f=12.0)]


NATIVE_K = [[200.0, 0.0, 8.0], [0.0, 201.0, 4.5], [0.0, 0.0, 1.0]]  # dcw_calib 的 16:9 RGB 内参


def orbbec(sdk, name="high", h=4, w=6, depth=None, **kw):
    """真 OrbbecV1Camera + 假 SDK。depth: DepthCfg 额外字段 (默认深度 profile 6x4, 与假彩色同尺寸)。"""
    dkw = {"depth_width": 6, "depth_height": 4, **(depth or {})}
    hw = hw_cfg(name, h=h, w=w, depth=DepthCfg(enabled=True, cameras=[name], serials={name: SER_HIGH}, **dkw))
    return OC.OrbbecV1Camera(name=name, cfg=hw.cameras[0], clock=MonotonicClock(), hw=hw, sdk=sdk, **kw)


# =========================================================================== OrbbecV1Camera
def test_sdk_version_gate():
    OC.check_sdk_v1(("pyorbbecsdk", "1.3.1"))
    OC.check_sdk_v1(None)
    for bad in (("pyorbbecsdk2", "2.1.1"), ("pyorbbecsdk", "2.0.13")):
        with pytest.raises(OC.SdkUnavailable, match="v1"):
            OC.check_sdk_v1(bad)


def test_open_refuses_v2_sdk_without_importing(monkeypatch):
    monkeypatch.setattr(OC, "sdk_distribution", lambda: ("pyorbbecsdk2", "2.1.1"))
    cam = orbbec(None)
    with pytest.raises(OC.SdkUnavailable, match="orbbec_v1"):
        cam.open()


def test_orbbec_open_read_color_and_raw_depth_align_none():
    """默认 align=none: 不让 SDK 对齐, 发布原始深度 (尺寸可以与彩色不同), meta depth_aligned_to=depth + 出厂内参。"""
    sdk = FakeSDK(depth_offset_us=-10_000)
    cam = orbbec(sdk, depth={"depth_width": 6, "depth_height": 3})
    assert cam.depth_cfg.align == "none"
    cam.open()
    try:
        p = sdk.pipelines[0]
        assert p.config.align == "OFF" and len(p.config.streams) == 2 and not p.synced
        assert not p.started_with_callback                  # 不用 SDK 帧回调 (回调模式 pipe.stop() 死锁)
        assert p.config.streams[1].get_format() == "Y11"
        s0 = cam.read()
        assert s0.value.rgb.shape == (4, 6, 3) and s0.value.rgb.dtype == np.uint8
        assert wait_until(lambda: cam.read_depth().seq >= 3)
        d = cam.read_depth()
        assert isinstance(d.value, DepthImage) and d.value.depth_mm.shape == (3, 6)
        assert d.value.depth_mm.dtype == np.uint16 and int(d.value.depth_mm[0, 0]) > 1000
        assert cam.read().seq > d.seq  # 彩色帧率 ~3x 深度
        assert cam.depth_shape_mismatch == 0
        m = cam.camera_meta()
        assert m["align"] == "none" and m["depth_aligned_to"] == "depth"
        assert (m["width"], m["height"], m["depth_width"], m["depth_height"]) == (6, 4, 6, 3)
        assert m["K"] is None and "pending verification" in m["K_note"] and m["color_distortion"] is None
        assert m["color_K_native_16x9"] == NATIVE_K
        assert m["depth_K"] == [[4.0, 0.0, 3.0], [0.0, 5.0, 1.5], [0.0, 0.0, 1.0]] and m["calib_index"] == 3
        T = np.asarray(m["T_color_depth"])
        assert T.shape == (4, 4) and T[:3, 3] == pytest.approx([-0.025, 0.0, 0.0005]) and T[3].tolist() == [0, 0, 0, 1]
        assert m["serial"] == SER_HIGH and m["depth_unit"] == "mm" and m["extrinsic"] is None
        assert m["device"]["pid"] == 0x0659 and m["color_profile"]["format"] == "RGB"
        assert m["depth_profile"] == {"width": 6, "height": 3, "fps": 30, "format": "Y11"}
        json.dumps(m)  # 进内参文件 / config.json
    finally:
        cam.close()
    assert sdk.pipelines[0].stopped


def test_orbbec_close_is_prompt_and_joins_reader_before_pipe_stop():
    """回归 (上机死锁): 帧一直在来时 close() 很快返回; pipe.stop() 那一刻取帧线程已退出
    (不在 wait_for_frames 里, 之后也不再调它)。"""
    sdk = FakeSDK(period=0.001)
    cam = orbbec(sdk)
    cam.open()
    reader = cam._reader
    assert reader is not None and reader.is_alive() and reader.daemon
    assert wait_until(lambda: cam.read().seq > 20)  # 帧在流
    t0 = time.monotonic()
    cam.close()
    assert time.monotonic() - t0 < 1.0
    p = sdk.pipelines[0]
    assert p.stopped and p.inside_at_stop == 0 and p.waiters_alive_at_stop == 0
    assert not reader.is_alive() and cam._reader is None and p.calls_after_stop == 0
    seq = cam.read().seq
    time.sleep(0.05)
    assert cam.read().seq == seq  # 停了就不再出帧


def test_orbbec_open_failure_stops_pipeline_without_deadlock():
    """open() 检查失败 -> _stop_pipeline (上机卡死的就是这条路): 先 join 取帧线程再 pipe.stop()。"""
    sdk = FakeSDK(d2c=False)  # align=sw 但 D2C 没生效: 深度 6x3 != 彩色 6x4
    cam = orbbec(sdk, depth={"align": "sw", "depth_width": 6, "depth_height": 3})
    t0 = time.monotonic()
    with pytest.raises(CameraError, match="D2C"):
        cam.open()
    assert time.monotonic() - t0 < 2.0
    p = sdk.pipelines[0]
    assert p.stopped and p.inside_at_stop == 0 and p.waiters_alive_at_stop == 0 and cam._reader is None


def test_depth_profile_prefers_y11_default_640x480_30():
    sdk = FakeSDK()
    pipe = sdk.Pipeline(None)
    unset = {"depth_width": None, "depth_height": None}
    p = orbbec(sdk, depth=unset)._depth_profile(sdk, pipe)
    assert (p.get_width(), p.get_height(), p.get_fps(), p.get_format()) == (640, 480, 30, "Y11")
    for fmts, want in ((("Y12",), "Y12"), (("Y16",), "Y16")):  # 只有 Y12 / 别的型号只有 Y16
        s = FakeSDK(depth_formats=fmts)
        assert orbbec(s, depth=unset)._depth_profile(s, s.Pipeline(None)).get_format() == want
    # 1024x768 只有 5/10 fps: 不给 fps (= 30) -> 报错且列出试过的格式; 给 10 -> Y11
    with pytest.raises(CameraError, match=r"1024x768@30.*Y11/Y12/Y16"):
        orbbec(sdk, depth={"depth_width": 1024, "depth_height": 768})._depth_profile(sdk, pipe)
    p = orbbec(sdk, depth={"depth_width": 1024, "depth_height": 768, "depth_fps": 10})._depth_profile(sdk, pipe)
    assert (p.get_width(), p.get_height(), p.get_fps(), p.get_format()) == (1024, 768, 10, "Y11")
    with pytest.raises(CameraError, match="640x400"):  # DCW 没有 640x400
        orbbec(sdk, depth={"depth_width": 640, "depth_height": 400})._depth_profile(sdk, pipe)


def test_hw_align_rejects_non_16x9_color_before_start():
    sdk = FakeSDK()
    with pytest.raises(CameraError, match="16:9"):
        orbbec(sdk, depth={"align": "hw"}).open()  # 彩色 6x4
    hw = hw_cfg("high", h=480, w=640, depth=DepthCfg(enabled=True, cameras=["high"], serials={"high": SER_HIGH},
                                                     align="hw"))
    with pytest.raises(CameraError, match="640x360"):
        OC.OrbbecV1Camera(name="high", cfg=hw.cameras[0], hw=hw, sdk=sdk).open()
    assert sdk.pipelines == [] and sdk.starts == 0  # 起流之前就拦下 (没碰设备)


def test_hw_align_16x9_color_aligned_depth_meta():
    sdk = FakeSDK(color_wh=(16, 9))
    cam = orbbec(sdk, h=9, w=16, depth={"align": "hw"})
    cam.open()
    try:
        assert sdk.pipelines[0].config.align == "HW" and not sdk.pipelines[0].started_with_callback
        assert cam.read_depth().value.depth_mm.shape == (9, 16)
        m = cam.camera_meta()
        assert m["depth_aligned_to"] == "color" and m["K_note"] == "ok" and m["K"] == NATIVE_K
        assert m["depth_K"] == m["K"] and m["color_distortion"]["k1"] == pytest.approx(0.1)
        assert m["calib_index"] == 2 and m["depth_intrinsic"]["fx"] == 5.0  # 原始深度内参 (profile 6x4) 照记
    finally:
        cam.close()


def test_calib_to_meta_640x480_color_uses_measured_4x3_mapping():
    # 真 DCW 形状: 出厂 RGB 640x360, 出图 640x480 -> 用 2026-11-12 实测映射 (不是理想裁剪)
    k16 = dict(fx=362.813232421875, cx=319.42327880859375, cy=178.7814178466797)
    p = cam_param(depth_wh=(640, 480), f=384.63, rgb_wh=(640, 360), rgb_f=k16["fx"])
    p.rgb_intrinsic.fy, p.rgb_intrinsic.cx, p.rgb_intrinsic.cy = k16["fx"], k16["cx"], k16["cy"]
    m = OC.calib_to_meta([p], (640, 480), (640, 480), depth_aligned_to_color=False)
    s, tx, ty = 0.755, 77.8, 0.35
    assert np.allclose(m["K"], [[k16["fx"] / s, 0, (k16["cx"] - tx) / s], [0, k16["fx"] / s, (k16["cy"] - ty) / s],
                                [0, 0, 1]])
    assert m["K"][0][0] == pytest.approx(480.5, abs=0.1) and m["K"][1][2] == pytest.approx(236.3, abs=0.1)
    assert m["K_note"].startswith("measured") and m["color_distortion"]["k1"] == pytest.approx(0.1)
    assert m["color_K_native_16x9"][0][0] == pytest.approx(k16["fx"])


def test_calib_to_meta_skips_invalid_entries_and_picks_depth_entry():
    params = dcw_calib()
    m = OC.calib_to_meta(params, (640, 480), (640, 480), depth_aligned_to_color=False)
    assert m["calib_count"] == 5 and m["calib_entries"][0] == {"index": 0, "rgb_wh": (16, 9), "depth_wh": (6, 4),
                                                              "rgb_ok": False, "depth_ok": False, "T_ok": False}
    assert m["K"] is None
    assert m["K_note"].startswith("640x480 color K pending verification (4:3 is a horizontal crop of 16:9)")
    assert m["color_K_native_16x9"] == NATIVE_K and m["color_intrinsic_native_16x9"]["width"] == 16
    assert m["color_distortion_native_16x9"]["k1"] == pytest.approx(0.1)
    assert m["depth_K"] == [[470.0, 0.0, 320.0], [0.0, 471.0, 240.0], [0.0, 0.0, 1.0]] and m["calib_index"] == 1
    assert np.asarray(m["T_color_depth"])[:3, 3] == pytest.approx([-0.025, 0.0, 0.0005])
    # 深度 6x4: 第 0 条 (NaN, 同分辨率) 跳过 -> 第 2 条
    m = OC.calib_to_meta(params, (6, 4), (6, 4), False)
    assert m["calib_index"] == 2 and m["depth_K"][0][0] == 5.0 and "第 2 条" in m["T_color_depth_note"]
    # fx <= 0 也跳过; 没有匹配 -> depth_K None + 列出有效的深度分辨率
    m = OC.calib_to_meta([cam_param(depth_wh=(320, 240), f=0.0), *params], (640, 480), (320, 240), False)
    assert m["depth_K"] is None and m["calib_index"] is None and "320x240" in m["depth_K_note"]
    assert "(640, 480)" in m["depth_K_note"] and m["calib_entries"][0]["depth_ok"] is False
    # 同宽高比 (32x18 vs 出厂 16x9): 按比例缩放
    m = OC.calib_to_meta(params, (32, 18), (6, 4), False)
    assert m["K"][0] == [400.0, 0.0, 16.0] and "缩放" in m["K_note"]
    # 选中那条的 transform 无效 (rot 全 0) -> 用第一条有效的
    m = OC.calib_to_meta([cam_param(depth_wh=(6, 4), rot=np.zeros((3, 3), np.float32)),
                          cam_param(depth_wh=(8, 8), trans=(10.0, 0.0, 0.0))], (16, 9), (6, 4), False)
    assert m["calib_index"] == 0 and m["T_color_depth"][0][3] == pytest.approx(0.01)
    assert "第 1 条" in m["T_color_depth_note"]
    # 全 NaN (DCW 的 pipe.get_camera_param() 就是这样) / 空列表: 全 None, 不抛
    for ps in ([params[0]], []):
        m = OC.calib_to_meta(ps, (640, 480), (640, 480), False)
        assert m["K"] is None and m["depth_K"] is None and m["T_color_depth"] is None
        assert m["color_K_native_16x9"] is None
        json.dumps(m)
    # 对齐到彩色: depth_K = K
    m = OC.calib_to_meta(params, (16, 9), (6, 4), True)
    assert m["depth_K"] == m["K"] == NATIVE_K and m["calib_index"] == 2


def test_depth_host_time_uses_device_ts_difference():
    assert OC.depth_host_time(10.0, 1_000_000, 990_000, 10.02) == pytest.approx(9.99)
    assert OC.depth_host_time(None, None, 990_000, 10.02) == 10.02          # 只有深度: 收到时刻
    assert OC.depth_host_time(10.0, 5_000_000, 1_000_000, 10.02) == 10.02  # 差 4 s: 不信


def test_depth_scale_to_mm_and_color_formats():
    raw = np.array([1001, 2003, 0, 65535], "<u2")
    f = _Frame(2, 2, "Y16", raw.view(np.uint8), 1, scale=0.1)
    assert OC.depth_to_mm(f).tolist() == [[100, 200], [0, 6554]]
    assert OC.depth_to_mm(_Frame(2, 2, "Y11", raw.view(np.uint8), 1)).tolist() == [[1001, 2003], [0, 65535]]
    assert OC.depth_to_mm(_Frame(4, 4, "Y16", raw.view(np.uint8), 1)) is None  # 数据不够
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8)
    out = OC.color_to_rgb(_Frame(3, 2, "RGB", rgb, 1), FakeSDK)
    assert out.shape == (2, 3, 3) and out.flags.c_contiguous and np.array_equal(out.reshape(-1), rgb)
    bgr = OC.color_to_rgb(_Frame(3, 2, "BGR", rgb, 1), FakeSDK)
    assert np.array_equal(bgr, rgb.reshape(2, 3, 3)[..., ::-1])
    assert OC.color_to_rgb(_Frame(3, 2, "XYZ", rgb, 1), FakeSDK) is None


def test_scale_K():
    i = {"fx": 600.0, "fy": 600.0, "cx": 640.0, "cy": 360.0, "width": 1280, "height": 720}
    K, note = OC.scale_K(i, 640, 360)
    assert K[0] == [300.0, 0.0, 320.0] and "缩放" in note
    assert OC.scale_K(i, 1280, 720)[1] == "ok"
    K, note = OC.scale_K(i, 640, 480)  # 4:3 vs 16:9
    assert K is None and "宽高比" in note


def test_orbbec_device_not_found_lists_serials():
    cam = orbbec(FakeSDK(serials=("OTHER1", "OTHER2")))
    with pytest.raises(CameraError, match=r"OTHER1.*OTHER2"):
        cam.open()


def test_orbbec_finds_device_whose_serial_is_hidden_in_enumeration():
    # 2026-11-12 上机: 两台 DCW 时 SDK 枚举出 ['CHADB420053', ''] —— 第二台要先建 device 才读得到序列号
    sdk = FakeSDK(serials=("OTHER1", SER_HIGH), hidden_serials=(SER_HIGH,))
    dev = orbbec(sdk)._find_device(sdk)
    assert dev.serial == SER_HIGH and sdk.opened_by_index == [1]


def test_orbbec_hidden_serial_mismatch_still_reports_real_serials():
    sdk = FakeSDK(serials=("OTHER1", "OTHER2"), hidden_serials=("OTHER2",))
    with pytest.raises(CameraError, match=r"OTHER1.*OTHER2"):
        orbbec(sdk)._find_device(sdk)


def test_orbbec_visible_serial_does_not_open_other_devices():
    sdk = FakeSDK(serials=(SER_HIGH, "OTHER2"), hidden_serials=("OTHER2",))
    assert orbbec(sdk)._find_device(sdk).serial == SER_HIGH and sdk.opened_by_index == [0]


def test_orbbec_color_profile_fallback_and_missing():
    sdk = FakeSDK(formats=("YUYV",))
    cam = orbbec(sdk)
    p = cam._color_profile(sdk, sdk.Pipeline(None))
    assert p.get_format() == "YUYV"
    with pytest.raises(CameraError, match="彩色 profile"):
        orbbec(sdk, h=8, w=8)._color_profile(sdk, sdk.Pipeline(None))  # 配置要 8x8, 设备只有 6x4


def test_orbbec_frame_sync_and_sw_align_flags():
    sdk = FakeSDK()
    cam = orbbec(sdk, depth={"align": "sw", "frame_sync": True})
    cam.open()
    try:
        assert sdk.pipelines[0].synced and sdk.pipelines[0].config.align == "SW"
        assert cam.camera_meta()["depth_aligned_to"] == "color"
    finally:
        cam.close()


def test_orbbec_disconnect_then_reconnect():
    sdk = FakeSDK()
    cam = orbbec(sdk, frame_timeout_s=0.1, reconnect_interval=0.05)
    cam.open()
    try:
        sdk.paused.set()
        assert wait_until(lambda: cam.disconnected, 3)
        last = cam.read().seq
        assert cam.read().seq == last                  # 断连: 返回最后一帧
        assert wait_until(lambda: cam.reconnect_attempts >= 1, 3)
        sdk.paused.clear()
        assert wait_until(lambda: not cam.disconnected and cam.read().seq > last, 3)
        assert cam.reconnect_success_count >= 1 and sdk.starts >= 2
        old = [p for p in sdk.pipelines if p.stopped]
        assert old and all(p.waiters_alive_at_stop == 0 for p in old)  # 重连也是先 join 取帧线程
    finally:
        cam.close()


# =========================================================================== 工厂 / 服务 / 客户端
def test_factory_direct_depth_cams_use_orbbec_backend(prefix):
    hw = hw_cfg("high", "wrist", depth=depth_on())
    said = []
    cams = F.make_cameras(hw, MonotonicClock(), say=said.append, source="direct")
    assert type(cams["high"]).__name__ == "OrbbecV1Camera" and type(cams["wrist"]).__name__ == "OpenCVCamera"
    assert "Orbbec SDK v1" in said[0]
    plain = F.make_cameras(hw_cfg("high", "wrist"), MonotonicClock(), say=said.append, source="direct")
    assert {type(c).__name__ for c in plain.values()} == {"OpenCVCamera"} and "Orbbec" not in said[1]


def depth_sources(made=None, sdk=None):
    """high: FakeDepthCamera (或给 sdk 时用真 OrbbecV1Camera + 假 SDK), 其余 FakeCamera。"""
    def factory(cc, hw, clock, on_frame):
        frames = [np.full((cc.height, cc.width, 3), v, np.uint8) for v in range(1, 50)]
        if hw.depth_enabled_for(cc.name):
            if sdk is not None:
                c = OC.OrbbecV1Camera(name=cc.name, cfg=cc, clock=clock, hw=hw, sdk=sdk, on_frame=on_frame)
            else:
                c = FakeDepthCamera(name=cc.name, frames=frames, clock=clock, depth_every=3)
        else:
            c = FakeCamera(name=cc.name, frames=frames, clock=clock)
        if made is not None:
            made[cc.name] = c
        return c
    return factory


def test_service_serves_depth_and_meta_to_depth_clients(prefix):
    hw = hw_cfg("high", "wrist", depth=depth_on())
    svc = CS.CameraService(hw, MonotonicClock(), source_factory=depth_sources(), poll_s=0.005, say=None)
    with svc:
        assert set(svc.depth_writers) == {"high"}
        cams = F.make_cameras(hw, MonotonicClock(), say=None)
        for c in cams.values():
            c.open()
        hi = cams["high"]
        d0 = hi.read_depth()
        assert d0.value.depth_mm.shape == (4, 6) and d0.value.depth_mm.dtype == np.uint16
        assert wait_until(lambda: hi.read_depth().seq > d0.seq + 2)
        d = hi.read_depth()
        assert np.all(d.value.depth_mm == d.value.depth_mm.flat[0])  # FakeDepthCamera 第 k 帧常数 k
        assert hi.camera_meta()["K"][0][0] == 500.0
        assert abs(time.perf_counter() - d.t_capture) < 2.0
        with pytest.raises(CameraError, match="没开深度"):
            cams["wrist"].read_depth()
        assert cams["wrist"].camera_meta() is None
        # 不要深度的老客户端 (profile 没开 depth): 照常读彩色, 不碰深度段
        old = F.make_cameras(hw_cfg("high", "wrist"), MonotonicClock(), say=None)
        old["high"].open()
        assert old["high"].read().value.rgb.shape == (4, 6, 3) and old["high"].camera_meta() is None
        old["high"].close()
        assert wait_until(lambda: {s.name: s for s in svc.stats()}["high"].depth_fps > 0)
    assert hi.disconnected  # 服务退出
    assert S.read_meta("high") is None  # 内参文件随服务删掉
    for c in cams.values():
        c.close()


def test_depth_client_fails_fast_when_service_has_no_depth(prefix):
    svc = CS.CameraService(hw_cfg("high", "wrist"), MonotonicClock(), source_factory=depth_sources(),
                           poll_s=0.005, say=None)
    with svc:
        cam = ServiceCamera(name="high", cfg=CameraCfg(name="high", width=6, height=4),
                            hw=hw_cfg("high", "wrist", depth=depth_on()))
        with pytest.raises(CameraError, match="orbbec_v1"):
            cam.open()
        assert cam._reader is None  # 彩色读者也关了


def test_service_with_orbbec_backend_push_path(prefix):
    """真 OrbbecV1Camera (假 SDK) 取帧线程经 on_frame + 深度回调推进服务; 深度时刻 = 彩色时刻 - 设备时间戳差。"""
    sdk = FakeSDK(depth_offset_us=-10_000, period=0.003)
    hw = hw_cfg("high", "wrist", depth=depth_on())
    svc = CS.CameraService(hw, MonotonicClock(), source_factory=depth_sources(sdk=sdk), poll_s=0.2, say=None)
    with svc:
        cam = F.make_cameras(hw, MonotonicClock(), say=None)["high"]
        cam.open()
        d0 = cam.read_depth().seq
        assert wait_until(lambda: cam.read_depth().seq > d0 + 3, 3)  # 泵 0.2 s 一次: 这么快只能是取帧线程推的
        d, c = cam.read_depth(), cam.read()
        assert int(d.value.depth_mm[0, 0]) > 1000 and c.seq > d.seq
        assert cam.camera_meta()["serial"] == SER_HIGH
        cam.close()


def test_cam_service_main_prints_serial_for_depth_cams(prefix, capsys, monkeypatch):
    """真相机路径的开场白: 深度相机报序列号, 不查 OpenCV index (映射文件里没它也行)。"""
    started = {}

    class _Svc(CS.CameraService):
        def start(self):
            started["msg"] = self._opening_msg
            raise CameraError("stop here")
    monkeypatch.setattr(CS, "CameraService", _Svc)
    rc = CS.cam_service_main(["--profile", "collect_software_fast", "--no-view",
                              "--set", "hardware.cameras=[{name: high}, {name: wrist, index: 1}]",
                              "hardware.depth.enabled=true", f"hardware.depth.serials.high={SER_HIGH}"])
    assert rc == 1
    assert f"high=Orbbec SDK v1 序列号 {SER_HIGH}" in started["msg"] and "wrist=index 1" in started["msg"]


# =========================================================================== 采集写盘
class _Leader:
    def __init__(self, clock):
        self.clock = clock

    def read(self):
        return Stamped(ArmState(q=np.zeros(7), gripper=0.03, status={}), t_capture=self.clock.now(),
                       t_receive=self.clock.now(), seq=1)


def _record(tmp_path, depth_cams, n=12, depth_stall_after=None):
    pytest.importorskip("cv2")
    from realstack.collect.recorder import EpisodeRecorder
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    clock = FakeClock(100.0)
    frames = [np.full((4, 6, 3), v, np.uint8) for v in range(1, 60)]
    hi = FakeDepthCamera(name="high", frames=frames, clock=clock, depth_every=3)
    wr = FakeCamera(name="wrist", frames=frames, clock=clock)
    hi.open(), wr.open()
    writer = AgilexRawWriter(tmp_path, **({"depth_cams": depth_cams} if depth_cams else {}))
    rec = EpisodeRecorder({"high": hi, "wrist": wr}, lambda: ArmState(q=np.zeros(7), gripper=0.03, status={}),
                          _Leader(clock), writer, clock, fps=30, depth_max_age_s=0.2)
    rec.start({"op": "t"}, run_thread=False)
    for k in range(n):
        if depth_stall_after is not None and k == depth_stall_after:
            hi.depth_stall()
        clock.advance(1 / 30)
        rec.tick(clock.now())
    ep = rec.save()
    side = [json.loads(x) for x in (tmp_path / "realstack_episodes.jsonl").read_text().splitlines()]
    return ep, side[-1]


def test_recorder_writes_depth_png_and_intrinsics(tmp_path):
    import cv2
    ep, side = _record(tmp_path, ("cam_high",))
    pngs = sorted((ep / "camera" / "depth" / "cam_high").glob("*.png"))
    jpgs = sorted((ep / "camera" / "color" / "cam_high").glob("*.jpg"))
    assert len(jpgs) == 12 and len(pngs) == 4            # 深度 1/3 帧率, 只落新帧
    img = cv2.imread(str(pngs[1]), cv2.IMREAD_UNCHANGED)
    assert img.dtype == np.uint16 and img.shape == (4, 6) and int(img[0, 0]) == 2
    assert {p.stem for p in pngs} <= {p.stem for p in jpgs}  # 同命名规则 <ts:.6f>, 深度时刻 = 当时的彩色时刻
    cfg = json.loads((ep / "camera" / "color" / "cam_high" / "config.json").read_text(encoding="utf-8"))
    assert cfg["K"] == [500.0, 0.0, 3.0, 0.0, 500.0, 2.0, 0.0, 0.0, 1.0] and cfg["extrinsic"] is None
    dcfg = json.loads((ep / "camera" / "depth" / "cam_high" / "config.json").read_text(encoding="utf-8"))
    assert dcfg["depth_unit"] == "mm" and dcfg["aligned_to"] == "color"
    assert not (ep / "camera" / "depth" / "cam_wrist").exists()
    m = side["meta"]
    assert m["depth_cams"] == ["cam_high"] and m["depth_counts"]["cam_high_new"] == 4
    assert side["counts"]["cam_high_depth"] == 4 and side["depth_write_errors"] == 0


def test_recorder_depth_stale_never_blocks_rgb(tmp_path):
    ep, side = _record(tmp_path, ("cam_high",), n=15, depth_stall_after=4)
    assert len(list((ep / "camera" / "color" / "cam_high").glob("*.jpg"))) == 15  # RGB 一帧不少
    assert side["meta"]["depth_counts"].get("cam_high_stale", 0) > 0
    assert side["meta"]["skip_counts"] == {}


def test_recorder_without_depth_is_unchanged(tmp_path):
    """默认 (写盘器无 depth_cams): 即使相机能出深度也不读, 目录 / 侧车里没有任何深度痕迹。"""
    ep, side = _record(tmp_path, ())
    assert not (ep / "camera" / "depth").exists()
    assert not (ep / "camera" / "color" / "cam_high" / "config.json").exists()
    assert set(side["counts"]) == {"master", "puppet", "cam_high", "cam_wrist"} and "depth_write_errors" not in side
    assert not any(k.startswith("depth") for k in side["meta"])


def test_writer_rejects_unknown_depth_cam(tmp_path):
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    with pytest.raises(ContractError):
        AgilexRawWriter(tmp_path, depth_cams=("cam_top",))


def test_build_writer_depth_only_for_agilex(tmp_path):
    from realstack.apps.collect import build_writer
    on = ["hardware.depth.enabled=true", f"hardware.depth.serials.high={SER_HIGH}"]
    p = load_profile("collect_software_fast", [*on, "collect.writer=agilex_raw8"])
    w = build_writer(p, tmp_path / "raw")
    assert w.depth_cams == ("cam_high",)
    p2 = load_profile("collect_software_fast", ["collect.writer=agilex_raw8"])
    assert build_writer(p2, tmp_path / "raw2").depth_cams == ()
    p3 = load_profile("collect_software_fast", [*on, "collect.writer=lerobot16"])
    with pytest.raises(ConfigError, match="agilex_raw8"):
        build_writer(p3, tmp_path / "ds")


# =========================================================================== hdf5 事后挂深度
def test_match_hold_last():
    from realstack.collect.depth_attach import match_hold_last
    idx, age = match_hold_last([0.0, 0.033, 0.066, 0.1, 0.5, -1.0], [0.0, 0.1], max_age_s=0.2)
    assert idx.tolist() == [0, 0, 0, 1, -1, -1]
    assert age[1] == pytest.approx(0.033) and np.isnan(age[4]) and np.isnan(age[5])


def test_attach_depth_to_hdf5(tmp_path):
    h5py = pytest.importorskip("h5py")
    import cv2
    from realstack.collect.depth_attach import attach_depth, main
    ep = tmp_path / "raw" / "episode_0"
    cdir, ddir = ep / "camera" / "color" / "cam_high", ep / "camera" / "depth" / "cam_high"
    cdir.mkdir(parents=True), ddir.mkdir(parents=True)
    cts = [100.0 + k / 30 for k in range(9)]
    for k, t in enumerate(cts):
        if k % 3 == 0:
            cv2.imwrite(str(ddir / f"{t - 0.002:.6f}.png"), np.full((4, 6), 1000 + k, np.uint16))
    (cdir / "config.json").write_text(json.dumps({"K": [1, 0, 2, 0, 1, 3, 0, 0, 1], "extrinsic": None}))
    with h5py.File(ep / "data.hdf5", "w") as f:  # = 官方 data_to_hdf5 (useIndex): 相对文件名 bytes + 空内参
        f.create_dataset("camera/color/cam_high", data=[f"camera/color/cam_high/{t:.6f}.jpg".encode() for t in cts])
        f.create_dataset("camera/colorIntrinsic/cam_high", data=[])
        f.create_dataset("camera/colorExtrinsic/cam_high", data=[])
    st = attach_depth(ep, max_age_s=0.2)
    assert st["cam_high"]["frames"] == 9 and st["cam_high"]["with_depth"] == 9 and st["cam_high"]["intrinsic"]
    assert attach_depth(ep, max_age_s=0.2) == st  # 幂等
    with h5py.File(ep / "data.hdf5", "r") as f:
        names = [x.decode() for x in f["camera/depth/cam_high"][()]]
        assert names[0] == names[1] == names[2] and names[3] != names[2]  # hold-last: 3 个彩色帧共用一帧深度
        img = cv2.imread(str(ep / names[4]), cv2.IMREAD_UNCHANGED)
        assert int(img[0, 0]) == 1003
        age = f["camera/depthAge/cam_high"][()]
        assert age[0] == pytest.approx(0.002, abs=1e-6) and age[2] == pytest.approx(2 / 30 + 0.002, abs=1e-6)
        assert f["camera/colorIntrinsic/cam_high"].shape == (3, 3) and f["camera/depthIntrinsic/cam_high"][0, 2] == 2
        assert f["camera/colorExtrinsic/cam_high"].shape == (0,)  # 未标定: 保持官方空数组
        assert f["camera/depth/cam_high"].attrs["unit"] == "mm"
    assert main(["--raw", str(tmp_path / "raw")]) == 0
    assert main(["--raw", str(tmp_path)]) == 1


def test_raw_depth_meta_flows_to_config_json_and_hdf5(tmp_path):
    """align=none: 深度目录 config.json 用深度自己的 K / 尺寸 + T_color_depth; depth_attach 的 aligned_to /
    depthIntrinsic 跟着走 (不再硬写 color); 彩色 K 待核对 (None) -> colorIntrinsic 保持官方空数组。"""
    h5py = pytest.importorskip("h5py")
    import cv2
    from realstack.collect.depth_attach import attach_depth
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    meta = OC.calib_to_meta(dcw_calib(), (640, 480), (6, 4), False)
    meta.update({"backend": "orbbec_v1", "depth_aligned_to": "depth", "width": 640, "height": 480,
                 "depth_width": 6, "depth_height": 4, "depth_unit": "mm", "depth_scale_m": 0.001, "extrinsic": None})
    wr = AgilexRawWriter(tmp_path / "raw", depth_cams=("cam_high",))
    wr.set_camera_meta("cam_high", meta)
    wr.begin({})
    ep = tmp_path / "raw" / "episode_0"
    ccfg = json.loads((ep / "camera" / "color" / "cam_high" / "config.json").read_text(encoding="utf-8"))
    dcfg = json.loads((ep / "camera" / "depth" / "cam_high" / "config.json").read_text(encoding="utf-8"))
    assert ccfg["K"] is None and (ccfg["width"], ccfg["height"]) == (640, 480) and ccfg["frame"] == "color_optical"
    assert dcfg["aligned_to"] == "depth" and dcfg["frame"] == "depth_optical"
    assert (dcfg["width"], dcfg["height"]) == (6, 4)
    assert dcfg["K"] == [5.0, 0.0, 3.0, 0.0, 6.0, 2.0, 0.0, 0.0, 1.0] and dcfg["distortion"]["k1"] == pytest.approx(0.1)
    assert dcfg["T_color_depth"][0][3] == pytest.approx(-0.025)
    cts = [100.0, 100.0 + 1 / 30]
    cv2.imwrite(str(ep / "camera" / "depth" / "cam_high" / "99.998000.png"), np.full((4, 6), 1234, np.uint16))
    with h5py.File(ep / "data.hdf5", "w") as f:
        f.create_dataset("camera/color/cam_high", data=[f"camera/color/cam_high/{t:.6f}.jpg".encode() for t in cts])
        f.create_dataset("camera/colorIntrinsic/cam_high", data=[])
    st = attach_depth(ep, max_age_s=0.2)
    assert st["cam_high"]["with_depth"] == 2
    with h5py.File(ep / "data.hdf5", "r") as f:
        assert f["camera/depth/cam_high"].attrs["aligned_to"] == "depth"
        assert f["camera/depthIntrinsic/cam_high"][()].tolist() == [[5.0, 0.0, 3.0], [0.0, 6.0, 2.0], [0.0, 0.0, 1.0]]
        assert f["camera/colorIntrinsic/cam_high"].shape == (0,)

"""nero_data_ui realstack 后端的相机来源: 有活的常驻相机服务就走服务, 否则直连 (旧行为)。

对标: realstack/tests/test_cam_service.py 的 auto 选择用例。
差异: 只验 UI 后端两个创建点 (firmware_linkage 的 _default_camera_factory / software_teleop 的 _teleop_session);
     只建对象不 open (不碰真相机), 服务用测试自己建的共享内存段 (前缀由 conftest 隔离)。
"""
from __future__ import annotations

import numpy as np

from nero_data_ui.controllers.hardware_manager_realstack import RealstackHardwareManager, _default_camera_factory
from realstack.core.clock import FakeClock
from realstack.hw.cameras.opencv_cam import OpenCVCamera
from realstack.hw.cameras.service_cam import ServiceCamera
from realstack.hw.cameras.shm import ShmFrameWriter


def _writers(*names, h=480, w=640):
    ws = [ShmFrameWriter(n, h, w) for n in names]
    for wr in ws:
        wr.write(np.zeros((h, w, 3), np.uint8), 1.0, 1)
    return ws


def test_linkage_camera_factory_direct_without_service_and_service_with_it():
    c = _default_camera_factory("high", 0, FakeClock())
    assert isinstance(c, OpenCVCamera) and c.cfg.index == 0 and c._thread is None  # 只建对象, 没 open
    ws = _writers("high")
    try:
        c = _default_camera_factory("high", 0, FakeClock())
        assert isinstance(c, ServiceCamera)
        c.open()
        assert c.read().value.rgb.shape == (480, 640, 3)
        c.close()
    finally:
        ws[0].close()


def test_teleop_session_cameras_follow_service(qtbot, tmp_path):
    hm = RealstackHardwareManager(sdk_factory=lambda cfg, **kw: object(), runs_root=tmp_path / "runs")
    s = hm._teleop_session(hm.profile, hm.clock)
    assert all(isinstance(c, OpenCVCamera) for c in s.cameras.values())
    ws = _writers("high", "wrist")
    try:
        s = hm._teleop_session(hm.profile, hm.clock)
        assert set(s.cameras) == {"high", "wrist"} and all(isinstance(c, ServiceCamera) for c in s.cameras.values())
    finally:
        for wr in ws:
            wr.close()

"""共享 pytest fixtures."""
import time
from dataclasses import dataclass, field
import pytest


@dataclass
class FakeLeaderSnap:
    joints_deg: list = field(default_factory=lambda: [1.0] * 7)
    gripper_mm: float = 30.0
    joints_ts: float = field(default_factory=time.monotonic)
    gripper_ts: float = field(default_factory=time.monotonic)
    joint_seen_ts: list = field(default_factory=lambda: [time.monotonic()] * 7)


@dataclass
class FakeFollowerSnap:
    joints_deg: list = field(default_factory=lambda: [1.1] * 7)
    ts: float = field(default_factory=time.monotonic)
    joint_seen_ts: list = field(default_factory=lambda: [time.monotonic()] * 7)
    frame_count: int = 100


@dataclass
class FakeCamSnap:
    rgb: object = None
    capture_ts: float = field(default_factory=time.monotonic)
    frame_idx: int = 1


class FakeCanStreamer:
    def __init__(self, *a, **kw):
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def leader_snapshot(self):
        return FakeLeaderSnap()

    def follower_snapshot(self):
        return FakeFollowerSnap()

    def health(self):
        return {
            "frame_count": 1000,
            "leader_joints_alive": True,
            "follower_joints_alive": True,
        }


class FakeCamStreamer:
    def __init__(self, *a, **kw):
        self.started = False
        if "name" in kw:
            self.name = kw["name"]
        elif len(a) > 1:
            self.name = a[1]
        else:
            self.name = "?"

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def snapshot(self):
        return FakeCamSnap()

    def health(self):
        return {
            "name": self.name,
            "fps_actual": 30.0,
            "frame_count": 100,
            "drop_count": 0,
        }


@pytest.fixture(autouse=True)
def _isolate_camera_service(monkeypatch):
    """测试不许看到真的常驻相机服务 (realstack cam-service, 上机时开着): 共享内存前缀换成测试进程独有的。"""
    import os
    monkeypatch.setenv("REALSTACK_CAM_SHM_PREFIX", f"rsuitest{os.getpid()}_")


@pytest.fixture
def fake_streamers(monkeypatch):
    """注入 fake streamers + fake robot, 绕过真硬件."""
    import nero_data_ui.controllers.hardware_manager as hm

    class _FakeBus:
        pass

    class _FakeComm:
        recv_bus = _FakeBus()

        def get_comm(self):
            return self

    class _FakeCtx:
        def get_comm(self):
            return _FakeComm()

    class _FakeRobot:
        _ctx = _FakeCtx()

        def disconnect(self):
            pass

    monkeypatch.setattr(hm, "CanStreamer", FakeCanStreamer)
    monkeypatch.setattr(hm, "CamStreamer", FakeCamStreamer)
    monkeypatch.setattr(hm, "_create_robot", lambda *a, **kw: _FakeRobot())

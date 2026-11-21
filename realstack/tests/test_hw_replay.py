"""hw/replay 测试。对标: pytest; 差异: 真文件缺失则 skip。"""
import cv2
import numpy as np
import pytest

from realstack.core.errors import CameraError
from realstack.hw.base import ArmDriver, Camera, GripperDriver
from realstack.hw.replay.legacy_npz import ReplayArm, ReplayGripper, load_legacy_traj
from realstack.hw.replay.video import ReplayCamera
from realstack.tests.conftest import traj_dir


@pytest.fixture(scope="module")
def traj():
    p = traj_dir() / "traj_20260813_181424_ref.npz"
    if not p.is_file():
        pytest.skip(f"missing {p}")
    return load_legacy_traj(p)


def _q(traj, k):
    return np.deg2rad(traj.state_deg_mm[k, :7].astype(np.float64))


def test_load_shapes(traj):
    assert len(traj.t) == 1066
    for a in (traj.state_deg_mm, traj.raw_deg_mm, traj.safe_deg_mm):
        assert a.shape == (1066, 8) and a.dtype == np.float32
    assert traj.t.dtype == np.float64
    assert traj.tag == "ref"


def test_arm_frame_counter(traj):
    arm = ReplayArm(traj)
    grip = ReplayGripper(arm)
    assert isinstance(arm, ArmDriver) and isinstance(grip, GripperDriver)
    s0 = arm.read()
    np.testing.assert_allclose(s0.q, _q(traj, 0), atol=1e-9)
    assert grip.read() == pytest.approx(float(traj.state_deg_mm[0, 7]) / 1000)
    np.testing.assert_array_equal(arm.read().q, s0.q)
    arm.move_cpv(1, 0.1)
    np.testing.assert_array_equal(arm.read().q, s0.q)  # cpv 不推进
    arm.move_j(np.zeros(7))
    np.testing.assert_allclose(arm.read().q, _q(traj, 1), atol=1e-9)
    assert grip.read() == pytest.approx(float(traj.state_deg_mm[1, 7]) / 1000)
    assert arm.commands[0] == ("move_cpv", 1, 0.1) and arm.commands[1][0] == "move_j"


def test_arm_clamps_last(traj):
    arm = ReplayArm(traj)
    for _ in range(1066 + 5):
        arm.move_j(np.zeros(7))
    np.testing.assert_allclose(arm.read().q, _q(traj, -1), atol=1e-9)
    assert ReplayGripper(arm).read() == pytest.approx(float(traj.state_deg_mm[-1, 7]) / 1000)


def test_camera_halves(tmp_path):
    p = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 480))
    for i in range(4):
        f = np.zeros((480, 1280, 3), np.uint8)
        f[:, :640] = (20 + 40 * i, 60, 200)  # BGR
        f[:, 640:] = (200, 100, 30 + 40 * i)
        w.write(f)
    w.release()
    left, right = ReplayCamera("cam_high", p, "left"), ReplayCamera("cam_wrist", p, "right")
    assert isinstance(left, Camera)
    left.open()
    right.open()
    for i in range(4):
        lo, ro = left.read().value.rgb, right.read().value.rgb
        assert lo.shape == (480, 640, 3)
        np.testing.assert_allclose(lo.reshape(-1, 3).mean(0), [200, 60, 20 + 40 * i], atol=6)
        np.testing.assert_allclose(ro.reshape(-1, 3).mean(0), [30 + 40 * i, 100, 200], atol=6)


def test_camera_past_end_returns_last(tmp_path):
    p = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 480))
    for i in range(3):
        w.write(np.full((480, 1280, 3), 50 * i + 20, np.uint8))
    w.release()
    cam = ReplayCamera("c", p, "left")
    cam.open()
    frames = [cam.read() for _ in range(6)]
    assert [f.seq for f in frames[:3]] == [0, 1, 2]
    assert all(f.seq == 2 and f.t_capture == pytest.approx(2 / 30) for f in frames[3:])
    for f in frames[3:]:
        np.testing.assert_array_equal(f.value.rgb, frames[2].value.rgb)
    cam.close()
    with pytest.raises(CameraError):
        cam.read()


def test_camera_missing_file_and_read_before_open(tmp_path):
    with pytest.raises(CameraError):
        ReplayCamera("c", tmp_path / "nope.mp4", "left").open()
    with pytest.raises(CameraError):  # 未 open 就 read
        ReplayCamera("c", tmp_path / "nope.mp4", "left").read()

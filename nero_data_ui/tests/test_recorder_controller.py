import time
from pathlib import Path
import numpy as np
import pytest
from nero_data_ui.controllers.recorder_controller import RecorderController, RecState


@pytest.fixture
def fake_lerobot_recorder(monkeypatch, tmp_path):
    """注入 fake LeRobotRecorder + fake EpisodeBuffer,避免真启 LeRobotDataset."""
    import nero_data_ui.controllers.recorder_controller as rc

    class FakeBuffer:
        """匹配真 EpisodeBuffer 的接口子集:note_frame / clear / __len__ / duration_s / actual_fps."""
        def __init__(self):
            self.frame_count = 0
            self.start_ts = 0.0
            self.last_ts = 0.0

        def __len__(self):
            return self.frame_count

        def note_frame(self, ts, diag_ages):
            if self.frame_count == 0:
                self.start_ts = ts
            self.last_ts = ts
            self.frame_count += 1

        def clear(self):
            self.frame_count = 0
            self.start_ts = 0.0
            self.last_ts = 0.0

        def duration_s(self):
            if self.frame_count < 2:
                return 0.0
            return float(self.last_ts - self.start_ts)

        def actual_fps(self):
            d = self.duration_s()
            if d <= 0:
                return 0.0
            return (self.frame_count - 1) / d

    class FakeRec:
        def __init__(self, dataset_dir, task, fps=30, **kw):
            self.dataset_dir = dataset_dir
            self.task = task
            self.fps = fps
            self.frames = []
            self.next_idx = 0
            self.saved_count = 0
            self._fail_next = False

        def add_frame(self, qpos, action, rgb_wrist, rgb_high):
            self.frames.append((qpos, action))

        def save(self, buf):
            # 匹配真 LeRobotRecorder.save(buf) 签名
            if self._fail_next:
                self._fail_next = False
                raise RuntimeError("simulated save failure")
            if len(buf) == 0:
                raise ValueError("empty episode buffer")
            n = self.next_idx
            self.next_idx += 1
            self.saved_count += 1
            self.frames.clear()
            return str(Path(self.dataset_dir) / f"ep_{n:04d}.parquet")

        def discard(self):
            self.frames.clear()

    monkeypatch.setattr(rc, "LeRobotRecorder", FakeRec)
    monkeypatch.setattr(rc, "EpisodeBuffer", FakeBuffer)
    return FakeRec


def test_initial_state(fake_lerobot_recorder, tmp_path):
    rc = RecorderController(hw=None, dataset_dir=tmp_path, task="t", fps=30)
    assert rc._state == RecState.IDLE
    assert rc.is_saving() is False


def test_start_pause_resume(fake_lerobot_recorder, tmp_path, qtbot):
    rc = RecorderController(hw=None, dataset_dir=tmp_path, task="t", fps=30)
    with qtbot.waitSignal(rc.state_changed, timeout=200):
        rc.start_or_resume()
    assert rc._state == RecState.RECORDING

    with qtbot.waitSignal(rc.state_changed, timeout=200):
        rc.pause()
    assert rc._state == RecState.PAUSED

    with qtbot.waitSignal(rc.state_changed, timeout=200):
        rc.start_or_resume()
    assert rc._state == RecState.RECORDING


def test_add_frame_only_when_recording(fake_lerobot_recorder, tmp_path):
    rc = RecorderController(hw=None, dataset_dir=tmp_path, task="t", fps=30)
    qpos = np.zeros(16, dtype=np.float32)
    action = np.zeros(16, dtype=np.float32)
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    # IDLE 不接收
    rc.add_frame(qpos, action, img, img)
    assert rc._recorder is None
    assert rc.frame_count() == 0

    rc.start_or_resume()
    rc.add_frame(qpos, action, img, img)
    assert len(rc._recorder.frames) == 1

    rc.pause()
    rc.add_frame(qpos, action, img, img)
    assert len(rc._recorder.frames) == 1  # PAUSED 不接收


def test_save_success(fake_lerobot_recorder, tmp_path, qtbot):
    rc = RecorderController(hw=None, dataset_dir=tmp_path, task="t", fps=30)
    rc.start_or_resume()
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(3):
        rc.add_frame(np.zeros(16, np.float32), np.zeros(16, np.float32), img, img)

    with qtbot.waitSignal(rc.episode_saved, timeout=2000) as blocker:
        rc.save()
    # 等线程 join
    qtbot.waitUntil(lambda: not rc.is_saving(), timeout=2000)
    assert rc._state == RecState.IDLE
    assert blocker.args[1] == 0  # ep_idx


def test_save_failure_keeps_buffer(fake_lerobot_recorder, tmp_path, qtbot):
    rc = RecorderController(hw=None, dataset_dir=tmp_path, task="t", fps=30)
    rc.start_or_resume()
    rc._recorder._fail_next = True   # 注入失败
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    rc.add_frame(np.zeros(16, np.float32), np.zeros(16, np.float32), img, img)
    n_frames_before = len(rc._recorder.frames)

    with qtbot.waitSignal(rc.save_failed, timeout=2000):
        rc.save()
    qtbot.waitUntil(lambda: not rc.is_saving(), timeout=2000)
    assert rc._state == RecState.SAVE_FAILED
    # buffer 仍保留(失败不清)
    assert len(rc._recorder.frames) == n_frames_before


def test_discard_clears_buffer(fake_lerobot_recorder, tmp_path):
    rc = RecorderController(hw=None, dataset_dir=tmp_path, task="t", fps=30)
    rc.start_or_resume()
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    rc.add_frame(np.zeros(16, np.float32), np.zeros(16, np.float32), img, img)
    rc.discard()
    assert rc._state == RecState.IDLE
    assert len(rc._recorder.frames) == 0

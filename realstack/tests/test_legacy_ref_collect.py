"""冒烟测试: 冻结的旧采集参照 (legacy_ref) 可导入且行为与旧代码一致。

对标: data_pipeline/core/{can_streamer,recorder}.py, experiments/agilex_route/record_b_raw.py,
      nero_data_ui/controllers/recorder_controller.py::_RecordThread._run_loop (均 @ 3f3693e)。
差异: 只验参照物本身 (可导入 + 单拍决策关键分支), 不验新写盘器; 逐字段 parity 由 T3 负责。
"""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

MODULES = ("can_streamer", "lerobot_recorder", "raw_episode_writer", "record_tick")


@pytest.mark.parametrize("name", MODULES)
def test_legacy_ref_importable(name):
    importlib.import_module(f"realstack.tests.legacy_ref.{name}")


def _cam(frame_idx, capture_ts, val=10):
    bgr = np.zeros((4, 6, 3), np.uint8)
    bgr[..., 0] = val          # B 通道
    return SimpleNamespace(rgb=bgr, frame_idx=frame_idx, capture_ts=capture_ts)


def _arm():
    from realstack.tests.legacy_ref.can_streamer import FollowerSnapshot, LeaderSnapshot
    leader = LeaderSnapshot(joints_deg=[1.0, 2, 3, 4, 5, 6, 7], gripper_mm=50.0)
    follower = FollowerSnapshot(joints_deg=[11.0, 12, 13, 14, 15, 16, 17])
    return leader, follower


def test_record_tick_skips_on_stale_camera_age():
    from realstack.tests.legacy_ref.record_tick import legacy_record_tick
    leader, follower = _arm()
    now = 100.0
    out = legacy_record_tick(_cam(5, now - 0.25), _cam(5, now), leader, follower, 30.0, -1, -1, now)
    assert out[0] is not None
    assert out[1:] == (None, None, None, None)
    out = legacy_record_tick(_cam(5, now), _cam(5, now - 0.25), leader, follower, 30.0, -1, -1, now)
    assert out[0] is not None


def test_record_tick_ok_and_copycat_fix():
    from realstack.tests.legacy_ref.record_tick import legacy_record_tick
    leader, follower = _arm()
    now = 100.0
    reason, qpos, action, rgb_w, rgb_h = legacy_record_tick(
        _cam(5, now - 0.1), _cam(7, now), leader, follower, 30.0, -1, -1, now)
    assert reason is None
    assert qpos.dtype == np.float32 and qpos.shape == (16,)
    np.testing.assert_array_equal(qpos[:7], follower.joints_deg)
    assert qpos[7] == 30.0                         # state 夹爪 = 从臂实测
    np.testing.assert_array_equal(action[:7], leader.joints_deg)
    assert action[7] == 50.0                       # action 夹爪 = 主臂
    assert not qpos[8:].any() and not action[8:].any()
    assert rgb_w[0, 0, 2] == 10 and rgb_w[0, 0, 0] == 0   # BGR -> RGB


def test_record_tick_follower_grip_fallback_and_dedup():
    from realstack.tests.legacy_ref.record_tick import legacy_record_tick
    leader, follower = _arm()
    now = 100.0
    _, qpos, _, _, _ = legacy_record_tick(_cam(5, now), _cam(7, now), leader, follower, None, -1, -1, now)
    assert qpos[7] == 50.0                         # 读不到从臂夹爪 -> 兜底主臂
    reason = legacy_record_tick(_cam(5, now), _cam(7, now), leader, follower, 1.0, 5, 7, now)[0]
    assert reason is not None                      # 两路都旧帧 -> skip
    assert legacy_record_tick(_cam(5, now), _cam(8, now), leader, follower, 1.0, 5, 7, now)[0] is None
    assert legacy_record_tick(None, _cam(8, now), leader, follower, 1.0, 5, 7, now)[0] is not None


def test_raw_episode_writer_and_norm_grip(tmp_path):
    from realstack.tests.legacy_ref.raw_episode_writer import RawEpisodeWriter, norm_grip
    assert norm_grip(None, 70, 2) is None
    assert norm_grip(36.0, None, None) == 36.0
    assert norm_grip(36.0, 70.0, 2.0) == pytest.approx(0.5)
    assert norm_grip(100.0, 70.0, 2.0) == 1.0
    w = RawEpisodeWriter(tmp_path / "episode_0")
    w.write_arm("master", 1.5, [1, 2, 3, 4, 5, 6, 7, 0.5])
    w.write_arm("master", 1.5, [9] * 8)            # 同 ts 去重
    w.write_arm("puppet", 0.0, [9] * 8)            # ts<=0 不写
    w.write_cam("cam_high", 1.6, np.zeros((4, 6, 3), np.uint8))
    assert w.counts == {"master": 1, "puppet": 0, "cam_high": 1, "cam_wrist": 0}
    rec = json.loads((tmp_path / "episode_0/arm/jointState/master/1.500000.json").read_text())
    assert rec["position"] == [1, 2, 3, 4, 5, 6, 7, 0.5] and rec["velocity"] == [0.0] * 8
    assert (tmp_path / "episode_0/camera/color/cam_high/1.600000.jpg").exists()

import pytest
from nero_data_ui.controllers.hardware_manager import HardwareManager


def test_hw_initial_state(fake_streamers):
    hm = HardwareManager(can_channel="0", cam_wrist_idx=1, cam_high_idx=0)
    assert not hm.is_connected()


def test_hw_connect_disconnect(fake_streamers):
    hm = HardwareManager(can_channel="0", cam_wrist_idx=1, cam_high_idx=0)
    assert hm.connect() is True
    assert hm.is_connected() is True
    hm.disconnect()
    assert hm.is_connected() is False


def test_hw_snapshots(fake_streamers):
    hm = HardwareManager(can_channel="0", cam_wrist_idx=1, cam_high_idx=0)
    hm.connect()
    leader = hm.get_leader_snapshot()
    follower = hm.get_follower_snapshot()
    assert leader.joints_deg == [1.0] * 7
    assert follower.joints_deg == [1.1] * 7


def test_hw_reconnect_after_failure(fake_streamers, monkeypatch):
    """connect 失败要不泄漏: streamer 没起."""
    import nero_data_ui.controllers.hardware_manager as hm_mod

    call_count = [0]

    def boom(*a, **kw):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError("can_init_failed")

        # 第二次正常
        class _R:
            class _Ctx:
                def get_comm(self):
                    class _C:
                        recv_bus = object()

                    return _C()

            _ctx = _Ctx()

            def disconnect(self):
                pass

        return _R()

    monkeypatch.setattr(hm_mod, "_create_robot", boom)
    hm = HardwareManager(can_channel="0", cam_wrist_idx=1, cam_high_idx=0)
    assert hm.connect() is False
    assert not hm.is_connected()
    # 重试 OK
    assert hm.connect() is True
    assert hm.is_connected()

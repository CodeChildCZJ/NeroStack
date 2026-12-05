

def test_count_segments_tolerates_empty_telemetry(tmp_path):
    """11-23: 启动期就失败的 run 只写了空 tick 列, 本轮汇总不能 KeyError。"""
    import numpy as np
    from realstack.apps.dagger_run import count_segments
    np.savez(tmp_path / "telemetry.npz", tick=np.zeros(0, np.int64))
    assert count_segments(tmp_path) == (0, 0.0, 0)

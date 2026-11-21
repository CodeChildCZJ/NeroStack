"""2026-11-11: 真机回放 B raw episode 工具的纯函数部分。"""
import json

import numpy as np

from realstack.apps.replay_episode import _stamp, load_puppet, resample


def test_stamp_and_load_sorted(tmp_path):
    d = tmp_path / "ep" / "arm" / "jointState" / "puppet"
    d.mkdir(parents=True)
    for k, name in enumerate(["130610.000000", "130609.900000", "130609.950000"] + [f"1306{11 + i}.000000" for i in range(8)]):
        (d / f"{name}.json").write_text(json.dumps({"position": [float(k)] * 8}), encoding="utf-8")
    assert abs(_stamp(d / "130609.950000.json") - (13 * 3600 + 6 * 60 + 9.95)) < 1e-9
    t, q = load_puppet(tmp_path / "ep")
    assert t[0] == 0 and np.all(np.diff(t) > 0)
    assert list(q[:3, 0]) == [1.0, 2.0, 0.0]  # 按时间排序, 不是按写入顺序


def test_resample_uniform_and_speed():
    t = np.array([0.0, 0.05, 0.1])
    q = np.array([[0.0] * 8, [5.0] * 8, [10.0] * 8])
    r = resample(t, q, 100.0)
    assert r.shape == (11, 8) and np.allclose(r[:, 0], np.linspace(0, 10, 11))
    assert resample(t, q, 100.0, speed=0.5).shape[0] == 21


def test_load_run_commands_from_telemetry(tmp_path):
    from realstack.apps.replay_episode import load_run_commands
    q = np.radians(np.tile(np.arange(7.0), (5, 1)) + np.arange(5)[:, None])
    np.savez(tmp_path / "telemetry.npz", safe_q=q, safe_grip=np.full(5, 0.047))
    tr = load_run_commands(tmp_path)
    assert tr.shape == (5, 8) and np.allclose(tr[:, :7], np.degrees(q), atol=1e-4) and np.allclose(tr[:, 7], 47.0)
    q[2, 1] = np.nan
    np.savez(tmp_path / "telemetry.npz", safe_q=q, safe_grip=np.full(5, 0.047))
    import pytest
    with pytest.raises(SystemExit):
        load_run_commands(tmp_path)

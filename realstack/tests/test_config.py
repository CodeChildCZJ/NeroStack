"""config 层测试。

对标: LeRobot draccus 配置测试; 差异: 无。
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from realstack.config.calib import load_cam_mapping, load_joint_limits, load_safe_home
from realstack.config.loader import CALIB_DIR, load_profile, profile_snapshot
from realstack.core.errors import ConfigError

BENCH = ["bench_pi05", "bench_pi0", "bench_oft", "bench_n15", "bench_n17", "bench_smolvla", "bench_act"]


def test_all_nine_profiles_load():
    for n in ["ref", "bench_ref"] + BENCH:
        load_profile(n)


def test_ref_values():
    p = load_profile("ref")
    assert (p.policy.port, p.control.horizon, p.policy.contract) == (9229, 10, "agilex_b8")
    assert p.control.backend == "movej" and p.policy.executor == "sync" and p.policy.shapers == []


def test_bench_horizon_8_and_ports():
    assert {n: load_profile(n).policy.port for n in BENCH} == {
        "bench_pi05": 9501, "bench_pi0": 9502, "bench_oft": 9503, "bench_n15": 9504,
        "bench_n17": 9505, "bench_smolvla": 9506, "bench_act": 9507}
    assert all(load_profile(n).control.horizon == 8 for n in BENCH + ["bench_ref"])
    assert load_profile("bench_ref").policy.port == 9229


def test_cameras_and_paths():
    p = load_profile("ref")
    assert [c.name for c in p.hardware.cameras] == ["high", "wrist"]
    assert all(c.index is None for c in p.hardware.cameras)
    assert p.hardware.cam_mapping_file.name == "cam_mapping.json"
    assert p.hardware.cam_mapping_file.is_absolute()
    assert p.safety.joint_limits_file.exists() and p.safe_home_file.exists()


def test_override_dotted():
    assert load_profile("ref", ["control.horizon=8"]).control.horizon == 8
    assert load_profile("ref", ["logging.live_viz=true"]).logging.live_viz is True


def test_bad_override_rejected():
    with pytest.raises(ConfigError):
        load_profile("ref", ["control.nope=1"])
    with pytest.raises(ConfigError):
        load_profile("ref", ["noequals"])


def test_typo_key_rejected(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("name: x\ncontorl: {hz: 30}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_profile(str(f))


def test_bad_yaml_and_missing(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_profile(str(f))
    with pytest.raises(ConfigError):
        load_profile("no_such_profile")


def test_nominal_rate_equals_8deg_per_tick():
    p = load_profile("ref")
    assert math.isclose(p.safety.max_joint_speed_rad_s / p.control.hz, 8 * math.pi / 180)


def test_joint_limits_rad():
    L = load_joint_limits(CALIB_DIR / "joint_limits.yaml")
    assert L.shape == (7, 2)
    assert np.allclose(L[3], np.deg2rad([-58, 123]))


def test_safe_home():
    q, g = load_safe_home(CALIB_DIR / "safe_home.yaml")
    assert q.shape == (7,)
    assert np.isclose(q[6], 95.9130 * math.pi / 180) and math.isclose(g, 0.4530 / 1000)


def test_cam_mapping(tmp_path):
    f = tmp_path / "cam_mapping.json"
    f.write_text(json.dumps({"cam_high": 0, "cam_wrist": 1}), encoding="utf-8")
    m = load_cam_mapping(f)
    assert m == {"cam_high": 0, "cam_wrist": 1}


def test_ref_cam_mapping_path():
    p = load_profile("ref").hardware.cam_mapping_file
    repo = Path(__file__).resolve().parents[2]
    assert Path(p).resolve() == (repo / "nero_data" / "cam_mapping.json").resolve()


def test_snapshot_json_serializable():
    d = json.loads(json.dumps(profile_snapshot(load_profile("ref"))))
    assert d["policy"]["port"] == 9229

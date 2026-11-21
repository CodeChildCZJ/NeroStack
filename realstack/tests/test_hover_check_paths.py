"""Calibration tools must resolve deployment inputs without a developer checkout."""

from pathlib import Path

import pytest

from realstack.apps.hover_check import main, parse_args


def test_missing_calibration_exits_before_loading_device_runtime(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "realstack.hw.cameras.factory", None)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        main(["--calibration-root", str(tmp_path / "missing"), "--out", str(out)])
    assert error.value.code == 2
    assert not out.exists()


def test_calibration_root_environment_and_explicit_file_overrides(tmp_path, monkeypatch):
    root = tmp_path / "deployment-calibration"
    for relative in ("artifacts_candidate/T_base_cam_high.json",
                     "artifacts_candidate/K_cam_high.json",
                     "results/chain_all_r2board_d/samples.json"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    override = tmp_path / "alternative-intrinsics.json"
    override.write_text("{}")
    monkeypatch.setenv("NERO_CALIBRATION_ROOT", str(root))
    args = parse_args(["--K-high", str(override)])
    assert Path(args.T_high) == root / "artifacts_candidate/T_base_cam_high.json"
    assert Path(args.K_high) == override
    assert Path(args.seeds) == root / "results/chain_all_r2board_d/samples.json"

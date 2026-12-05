"""Tests for cam-map setup CLI, portable env overrides, and exposed calibration/setup subcommands."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from realstack.apps import cam_map, cli
from realstack.config.calib import load_cam_mapping
from realstack.config.loader import load_profile
from realstack.core.errors import ConfigError


def test_cam_map_set_writes_valid_json(tmp_path):
    out = tmp_path / "nero_data" / "cam_mapping.json"
    rc = cam_map.main(["--set", "high=0", "wrist=2", "--out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8")) == {"cam_high": 0, "cam_wrist": 2}
    assert load_cam_mapping(out) == {"cam_high": 0, "cam_wrist": 2}


def test_cam_map_scan_reports_found_cameras(tmp_path, capsys):
    out = tmp_path / "cam_mapping.json"
    rc = cam_map.main(
        ["--scan", "--out", str(out)],
        scanner=lambda max_i: [{"index": 0, "width": 640, "height": 480, "ok": True}],
        orbbec_scanner=lambda: ["SN001", "SN002"],
    )
    assert rc == 0
    text = capsys.readouterr().out
    assert "SN001" in text
    assert "index 0: 640x480" in text


def test_missing_cam_mapping_error_includes_cam_map_hint(tmp_path):
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(ConfigError, match="realstack cam-map"):
        load_cam_mapping(missing)


def test_env_overrides_for_policy_and_cam_mapping(tmp_path, monkeypatch):
    mapping = tmp_path / "my_cams.json"
    mapping.write_text('{"cam_high": 1, "cam_wrist": 0}\n', encoding="utf-8")
    monkeypatch.setenv("NERO_CAM_MAPPING_FILE", str(mapping))
    monkeypatch.setenv("NERO_POLICY_HOST", "192.0.2.42")
    monkeypatch.setenv("NERO_POLICY_PORT", "9999")

    # Inference profile picks up host, port, and cam mapping from env
    p_main = load_profile("main")
    assert p_main.policy.host == "192.0.2.42"
    assert p_main.policy.port == 9999
    assert p_main.hardware.cam_mapping_file == mapping.resolve()

    # Explicit CLI --set override still wins over env
    p_cli = load_profile("main", ["policy.host=127.0.0.1", "policy.port=9238"])
    assert p_cli.policy.host == "127.0.0.1"
    assert p_cli.policy.port == 9238

    # Collect profile (port=0) does NOT get NERO_POLICY_PORT injected, but does get cam mapping
    p_col = load_profile("collect_software_fast")
    assert p_col.policy.port == 0
    assert p_col.hardware.cam_mapping_file == mapping.resolve()


@pytest.mark.parametrize(
    "subcmd",
    ["cam-map", "can-enum", "fw-limits", "calib-preview", "calib-auto", "calib-chain", "hover-check", "dagger-export"],
)
def test_setup_and_calibration_subcommands_expose_help(subcmd):
    result = subprocess.run(
        [sys.executable, "-m", "realstack", subcmd, "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in (result.stdout or "").lower()


def test_probe_no_cameras_flag_skips_camera_open():
    from types import SimpleNamespace
    import numpy as np
    from realstack.apps.ops import probe_main
    from realstack.core.types import ArmState, Stamped

    class _FakeReadOnlyArm:
        def connect_readonly(self):
            pass

        def release(self):
            pass

        def read(self):
            return ArmState(q=np.zeros(7), gripper=0.01, status={"arm_status": 0})

        def read_raw_status(self):
            return {"arm_status": 0}

    called = {"cam": False}

    def _boom_cam(_profile):
        called["cam"] = True
        raise AssertionError("camera factory must not be called with --no-cameras")

    rc = probe_main(["--no-cameras"], arm_factory=lambda _p: _FakeReadOnlyArm(), camera_factory=_boom_cam)
    assert rc == 0
    assert not called["cam"]

# nero_data_ui/tests/test_app_state.py
import json
from pathlib import Path
import pytest
from nero_data_ui.app.state import AppState


def test_app_state_defaults():
    s = AppState()
    assert s.fps_default == 30
    assert s.can_channel == "0"
    assert s.recording_warn_low_fps is True
    assert s.auto_discard_short is False
    assert s.theme == "dark"
    assert s.language == "zh"


def test_app_state_save_load(tmp_path):
    cfg = tmp_path / "config.json"
    s1 = AppState(config_path=cfg)
    s1.fps_default = 50
    s1.task = "pick the cube"
    s1.dataset_dir = tmp_path / "data"
    s1.save()
    assert cfg.exists()

    s2 = AppState(config_path=cfg)
    s2.load()
    assert s2.fps_default == 50
    assert s2.task == "pick the cube"
    assert s2.dataset_dir == tmp_path / "data"


def test_app_state_signal_emitted(qtbot):
    s = AppState()
    with qtbot.waitSignal(s.task_changed, timeout=500) as blocker:
        s.set_task("new task")
    assert blocker.args == ["new task"]

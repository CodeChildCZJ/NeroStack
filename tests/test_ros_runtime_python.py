"""ROS uses system Python, including when pip installed adapters as editable."""

import os
from pathlib import Path
import subprocess
import sys


def test_runtime_bootstrap_processes_editable_install_records(tmp_path):
    runtime_site = tmp_path / "runtime-site"
    runtime_site.mkdir()
    source = tmp_path / "editable-source"
    source.mkdir()
    (source / "nero_bootstrap_probe.py").write_text("VALUE = 73\n")
    (runtime_site / "editable-probe.pth").write_text(str(source) + "\n")
    bootstrap = Path(__file__).resolve().parents[1] / "deploy/nero_ros2/python_site"
    env = dict(os.environ, NERO_RUNTIME_SITE=str(runtime_site), PYTHONPATH=str(bootstrap))
    result = subprocess.run(
        [sys.executable, "-c", "import nero_bootstrap_probe as p; assert p.VALUE == 73"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr

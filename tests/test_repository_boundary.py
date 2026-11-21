"""Check the public runtime without the private Agent or optional device stacks."""

import ast
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_public_runtime_has_no_absolute_private_imports():
    bad = []
    for folder in ("realstack", "nero_runtime", "ros2"):
        for path in (ROOT / folder).rglob("*.py"):
            if "tests" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    if name.split(".")[0] in {"loom", "rpent", "robots"}:
                        bad.append(f"{path.relative_to(ROOT)}: {name}")
    assert not bad, "\n".join(bad)


def test_imports_do_not_load_agent_ros_or_device_sdks(tmp_path):
    script = """
import importlib
import importlib.abc
import sys
class NoOptionalRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'loom', 'rpent', 'robots', 'rclpy', 'pyAgxArm',
            'pyorbbecsdk', 'cv_bridge', 'sensor_msgs', 'moveit_msgs',
        }:
            raise AssertionError('unexpected runtime import: ' + fullname)
sys.meta_path.insert(0, NoOptionalRuntime())
for name in (
    'calibration', 'camera_calibration', 'contracts', 'errors',
    'ros_env', 'ros_motion', 'ros_vla_execute', 'ros_vla_pipeline',
    'ros_vla_planner', 'ros_vla_session', 'ros_vla_stream',
    'scene', 'scene_clouds', 'task_evidence',
):
    importlib.import_module('nero_runtime.' + name)
from realstack.config.loader import load_profile
assert load_profile('bench_ref').control.hz > 0
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr

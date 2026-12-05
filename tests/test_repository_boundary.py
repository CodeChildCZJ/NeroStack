"""Check the public runtime boundaries, internal layering, and portability."""

import ast
import re
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _top_level_imports(path: Path) -> list[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.append(node.module or "")
    return names


def test_public_runtime_has_no_absolute_private_imports():
    bad = []
    for folder in ("realstack", "nero_runtime", "ros2"):
        for path in (ROOT / folder).rglob("*.py"):
            if "tests" in path.parts:
                continue
            for name in _top_level_imports(path):
                if name.split(".")[0] in {"loom", "rpent", "robots"}:
                    bad.append(f"{path.relative_to(ROOT)}: {name}")
    assert not bad, "\n".join(bad)


def test_internal_package_direction_is_unidirectional():
    """Enforce ros2 -> nero_runtime -> realstack without reverse coupling."""
    bad = []
    for path in (ROOT / "realstack").rglob("*.py"):
        if "tests" in path.parts:
            continue
        for name in _top_level_imports(path):
            if name.split(".")[0] in {"nero_runtime", "nero_loom", "ros2"}:
                bad.append(f"{path.relative_to(ROOT)}: {name}")
    for path in (ROOT / "nero_runtime").rglob("*.py"):
        if "tests" in path.parts:
            continue
        for name in _top_level_imports(path):
            if name.split(".")[0] in {
                "nero_loom",
                "ros2",
                "nero_data_ui",
                "data_pipeline",
                "experiments",
                "nero_rlt",
            }:
                bad.append(f"{path.relative_to(ROOT)}: {name}")
    assert not bad, "\n".join(bad)


def test_public_runtime_has_no_hardcoded_host_paths_or_lan_ips():
    pattern = re.compile(
        r"G:\\VLA|G:/VLA|/home2/czj|/home/czj|10\.82\.1\.|real_machine_wt_|Loom_wt_nero|D:/anaconda"
    )
    bad = []
    for folder in ("realstack", "nero_runtime", "ros2", "deploy"):
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or "tests" in path.parts or "__pycache__" in path.parts:
                continue
            if path.suffix not in {".py", ".sh", ".ps1", ".yaml", ".yml", ".json"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    bad.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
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
            'nero_loom', 'nero_rlt',
        }:
            raise AssertionError('unexpected runtime import: ' + fullname)
sys.meta_path.insert(0, NoOptionalRuntime())
for name in (
    'calibration', 'camera_calibration', 'contracts', 'errors',
    'ros_env', 'ros_motion', 'ros_vla_execute', 'ros_vla_pipeline',
    'ros_vla_planner', 'ros_vla_session', 'ros_vla_stream',
    'scene', 'scene_clouds', 'task_evidence', 'vendor_limits',
):
    importlib.import_module('nero_runtime.' + name)
from realstack.config.loader import load_profile
assert load_profile('bench_ref').control.hz > 0
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_rlt_subcommand_fails_cleanly_without_hardcoded_sibling_checkout(tmp_path):
    script = """
import importlib.abc
import os
import sys
os.environ.pop('NERO_RLT_ROOT', None)
class BlockNeroRlt(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'nero_rlt':
            raise ModuleNotFoundError("No module named 'nero_rlt'", name='nero_rlt')
sys.meta_path.insert(0, BlockNeroRlt())
from realstack.apps.cli import main
rc = main(['rlt-collect', '--help'])
assert rc == 2
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert result.returncode == 0, result.stderr

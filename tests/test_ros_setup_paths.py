"""Resolve a relocated ROS installation without launching any ROS processes."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "deploy/nero_ros2/ros_setup.sh"


def bash_binary():
    if os.name == "nt":
        git = shutil.which("git")
        if git:
            candidate = Path(git).resolve().parents[1] / "bin/bash.exe"
            if candidate.is_file():
                return str(candidate)
        pytest.skip("Git Bash is required; do not start WSL for offline tests")
    return shutil.which("bash") or pytest.skip("bash is unavailable")


def run_helper(env, *args):
    command = 'set -eu; source "$1"; nero_source_ros_base; printf "%s\\n" "$ROS_SETUP_MARKER" "$NERO_ROS_PREFIX"'
    return subprocess.run(
        [bash_binary(), "--noprofile", "--norc", "-c", command, "test", str(HELPER), *args],
        env=env, capture_output=True, text=True, timeout=15,
    )


@pytest.mark.parametrize("setting", ["NERO_ROS_PREFIX", "NERO_ROS_SETUP"])
def test_ros_setup_supports_relocated_prefix_with_spaces(tmp_path, setting):
    prefix = tmp_path / "custom ROS install"
    prefix.mkdir()
    setup = prefix / "setup.bash"
    setup.write_text("export ROS_SETUP_MARKER=relocated\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in {"NERO_ROS_PREFIX", "NERO_ROS_SETUP"}}
    env[setting] = str(prefix if setting == "NERO_ROS_PREFIX" else setup)
    result = run_helper(env)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "relocated"
    # Git Bash renders Windows drives as /c/...; compare via its own pwd.
    expected = subprocess.run(
        [bash_binary(), "--noprofile", "--norc", "-c", 'cd "$1"; pwd', "test", str(prefix)],
        capture_output=True, text=True, check=True, timeout=15,
    ).stdout.strip()
    assert lines[1] == expected


def test_explicit_missing_ros_setup_does_not_fall_back(tmp_path):
    env = dict(os.environ, NERO_ROS_SETUP=str(tmp_path / "missing/setup.bash"))
    result = run_helper(env)
    assert result.returncode != 0
    assert "ROS setup is missing" in result.stderr
    assert "relocated" not in result.stdout


def test_deployment_scripts_have_valid_shell_syntax():
    for script in (ROOT / "deploy/nero_ros2").rglob("*.sh"):
        result = subprocess.run(
            [bash_binary(), "--noprofile", "--norc", "-n", str(script)],
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, f"{script.name}: {result.stderr}"

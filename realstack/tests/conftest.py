"""pytest 共享配置。

对标: pytest conftest fixtures; 差异: 无。
"""
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def traj_dir() -> Path:
    """真实 traj 数据目录 (ruling R3): env REALSTACK_TRAJ_DIR, 默认 <repo>/vla/runs/traj。"""
    return Path(os.environ.get("REALSTACK_TRAJ_DIR", REPO / "vla" / "runs" / "traj"))


@pytest.fixture(scope="session")
def traj_dir_fixture() -> Path:
    return traj_dir()


@pytest.fixture(autouse=True)
def _isolate_camera_service(monkeypatch):
    """测试不许看到真的常驻相机服务 (czj 上机时它开着): 共享内存 / 服务锁前缀换成本测试进程独有的,
    camera_source=auto 的探测就只会看到测试自己建的段。子进程继承环境变量, 同样隔离。"""
    from realstack.hw.cameras.shm import PREFIX_ENV
    monkeypatch.setenv(PREFIX_ENV, f"rstest{os.getpid()}_")


@pytest.fixture(autouse=True)
def _isolate_can_channel_cache(tmp_path, monkeypatch):
    """测试不许写真实的 ~/.realstack/can_channels.json (11-11: 一个测试把它写成了 "1")。"""
    import realstack.hw.nero.can_detect as cd
    monkeypatch.setattr(cd, "CACHE_FILE", tmp_path / "can_channels.json")

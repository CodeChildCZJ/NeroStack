"""单测 DatasetService:无 mp4 的 fake LeRobot dataset."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from nero_data_ui.controllers.dataset_service import DatasetService, EpisodeInfo


@pytest.fixture
def fake_dataset(tmp_path):
    """构造一个 minimal LeRobot dataset(parquet only,无 mp4,服务能加载)."""
    ds = tmp_path / "test_ds"
    (ds / "data" / "chunk-000").mkdir(parents=True)
    (ds / "meta").mkdir(parents=True)

    # info.json
    info = {
        "fps": 30,
        "total_episodes": 2,
        "total_frames": 300,
        "robot_type": "nero_dual_arm",
        "features": {},
    }
    with open(ds / "meta" / "info.json", "w") as f:
        json.dump(info, f)

    # episodes.jsonl
    with open(ds / "meta" / "episodes.jsonl", "w") as f:
        f.write(json.dumps({"episode_index": 0, "tasks": ["pick the cube"], "length": 150}) + "\n")
        f.write(json.dumps({"episode_index": 1, "tasks": ["pick the cube"], "length": 150}) + "\n")

    # 假 parquet
    for ep in [0, 1]:
        T = 150
        state = np.zeros((T, 16), dtype=np.float32)
        action = np.zeros((T, 16), dtype=np.float32)
        state[:, 0] = np.linspace(0, 10, T)
        action[:, 0] = np.linspace(0, 10, T) + 0.5
        ts = np.arange(T, dtype=np.float32) / 30.0
        df = pd.DataFrame({
            "observation.state": list(state),
            "action": list(action),
            "timestamp": ts,
            "frame_index": np.arange(T, dtype=np.int64),
            "episode_index": np.full(T, ep, dtype=np.int64),
            # LeRobot global 累计 index:ep0 = [0..149], ep1 = [150..299]
            "index": np.arange(ep * T, (ep + 1) * T, dtype=np.int64),
            "task_index": np.zeros(T, dtype=np.int64),
        })
        df.to_parquet(ds / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
    return ds


def test_list_episodes_default_alias(fake_dataset):
    svc = DatasetService()
    eps = svc.list_episodes(fake_dataset)
    assert len(eps) == 2
    assert all(isinstance(e, EpisodeInfo) for e in eps)
    assert eps[0].ep_idx == 0
    assert eps[0].n_frames == 150
    assert eps[0].task == "pick the cube"
    # 默认 alias 包含 task slug
    assert "pick" in eps[0].alias.lower() or "ep" in eps[0].alias.lower()
    # 自动生成 aliases.json
    assert (fake_dataset / "nero_meta" / "aliases.json").exists()


def test_set_alias_uniqueness(fake_dataset):
    svc = DatasetService()
    svc.list_episodes(fake_dataset)
    svc.set_alias(fake_dataset, 0, "my_ep")
    assert svc.get_alias(fake_dataset, 0) == "my_ep"
    # 撞名拒绝
    with pytest.raises(ValueError):
        svc.set_alias(fake_dataset, 1, "my_ep")


def test_get_summary(fake_dataset):
    svc = DatasetService()
    summary = svc.get_summary(fake_dataset)
    assert summary["n_episodes"] == 2
    assert summary["total_frames"] == 300
    assert "total_duration_s" in summary
    assert "issue_count" in summary


def test_delete_episode(fake_dataset):
    """删 ep#0 → ep#1 重 index 成 ep#0;meta/info.json/episodes.jsonl 同步更新."""
    svc = DatasetService()
    eps_before = svc.list_episodes(fake_dataset)
    assert len(eps_before) == 2
    # 给 ep1 一个独特 alias 验证 remap
    svc.set_alias(fake_dataset, 1, "alias_for_ep1")
    svc.delete_episode(fake_dataset, 0)

    # 文件系统只剩 episode_000000.parquet(原来的 ep#1 重命名)
    assert (fake_dataset / "data" / "chunk-000" / "episode_000000.parquet").exists()
    assert not (fake_dataset / "data" / "chunk-000" / "episode_000001.parquet").exists()

    # info.json 更新
    info = json.loads((fake_dataset / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 1
    assert info["total_frames"] == 150

    # episodes.jsonl 1 行,episode_index=0
    lines = [
        json.loads(l) for l in
        (fake_dataset / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()
    ]
    assert len(lines) == 1
    assert lines[0]["episode_index"] == 0

    # parquet 内 episode_index 列只含 0,index 列从 0 开始(原 ep#1 的 index=[0..149])
    import pyarrow.parquet as pq
    t = pq.read_table(fake_dataset / "data" / "chunk-000" / "episode_000000.parquet")
    assert set(t.column("episode_index").to_pylist()) == {0}
    idx = t.column("index").to_pylist()
    assert idx[0] == 0 and idx[-1] == 149

    # aliases.json:旧 ep#0 alias 没了,ep#1 alias 跟到 ep#0
    aliases_after = json.loads((fake_dataset / "nero_meta" / "aliases.json").read_text())
    assert aliases_after.get("0") == "alias_for_ep1"
    assert "1" not in aliases_after

    # list_episodes 通过 → 1 条 ep
    eps_after = svc.list_episodes(fake_dataset)
    assert len(eps_after) == 1
    assert eps_after[0].ep_idx == 0


def test_delete_locked_raises(fake_dataset):
    """.rewriting.lock 存在 → list_episodes / delete_episode 都拒绝."""
    import pytest
    from nero_data_ui.controllers.dataset_service import DatasetRewriteLockedError
    svc = DatasetService()
    (fake_dataset / ".rewriting.lock").write_text("stale lock")
    with pytest.raises(DatasetRewriteLockedError):
        svc.list_episodes(fake_dataset)
    with pytest.raises(DatasetRewriteLockedError):
        svc.delete_episode(fake_dataset, 0)


def test_make_default_alias():
    svc = DatasetService()
    alias = svc.make_default_alias("pick the red cube and place it in box", 0)
    # 格式:task_slug_YYYYMMDD-HHMMSS
    import re
    assert re.match(r"^[a-z_]+_\d{8}-\d{6}$", alias), f"bad format: {alias}"

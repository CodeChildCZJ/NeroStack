"""LeRobot dataset CRUD + alias + audit 服务(无 UI 依赖,可单测).

audit 逻辑与 data_pipeline/tools/audit_dataset.py 的 audit_episode() 保持一致
(同样的 fps/diff/duration/issue 字段);不直接 import 那个模块,因为它在 import
时会替换 sys.stdout(给 CLI 用),会破坏 pytest capture / 其它调用方的 stdout.

`delete_episode` 是**真删 + 重写 meta**(A3 plan):删一条 ep 后所有
ep_idx > deleted 的 episode 都重新 index(parquet/mp4 rename + 内部
episode_index/index 列改写 + meta/episodes.jsonl + meta/episodes_stats.jsonl
+ meta/info.json + nero_meta/aliases.json 同步更新).任意步崩 →
`.rewriting.lock` 留在 dataset 根目录,`list_episodes` 拒载并提示用户.
"""
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass
class EpisodeInfo:
    ep_idx: int                     # episode index (LeRobot 或 B 格式 episode_<i>)
    alias: str                      # 用户友好名
    task: str
    n_frames: int
    duration: float
    actual_fps: float
    qpos_action_diff_mean: float
    qpos_action_diff_max: float
    issues: list = field(default_factory=list)
    status: str = "ok"              # 'ok' / 'warning' / 'bad'
    parquet_path: Optional[Path] = None
    mp4_wrist_path: Optional[Path] = None
    mp4_high_path: Optional[Path] = None
    format: str = "lerobot"         # 'lerobot' | 'agilex_raw8'
    episode_dir: Optional[Path] = None
    is_orphan: bool = False


def _slugify(s: str, max_len: int = 20) -> str:
    """task → snake_case 取前 max_len."""
    s = (s or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = s.strip("_")
    if len(s) > max_len:
        s = s[:max_len].rstrip("_")
    return s or "ep"


def _classify(issues: list) -> str:
    """根据 issues 判定 status."""
    if not issues:
        return "ok"
    bad_keys = ("TOO_SHORT", "MISSING", "MISSING_PARQUET", "ORPHAN")
    for it in issues:
        for k in bad_keys:
            if k in it:
                return "bad"
    return "warning"


def _sorted_ts_files(directory: Path, suffix: str) -> list[tuple[float, Path]]:
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return []
    out: list[tuple[float, Path]] = []
    suf = suffix.lower()
    for ent in entries:
        name = ent.name
        if not name.lower().endswith(suf):
            continue
        stem = name[:-len(suf)]
        try:
            out.append((float(stem), Path(ent.path)))
        except ValueError:
            continue
    out.sort(key=lambda x: x[0])
    return out


# 重写未完成时留在 dataset 根目录的 lock 文件名
_REWRITE_LOCK_NAME = ".rewriting.lock"


class DatasetRewriteLockedError(RuntimeError):
    """list_episodes 检测到 .rewriting.lock → 拒载."""


class DatasetService:
    """LeRobot dataset 元数据 + alias + audit 服务."""

    # ---- alias 文件管理 ----

    def make_default_alias(self, task: str, ep_idx: int) -> str:
        """task_slug + 当前时间戳, e.g. 'pick_the_cube_20260604-143012'."""
        slug = _slugify(task)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{slug}_{ts}"

    def _aliases_path(self, dataset_dir: Path) -> Path:
        return Path(dataset_dir) / "nero_meta" / "aliases.json"

    def _load_aliases(self, dataset_dir: Path) -> dict:
        p = self._aliases_path(dataset_dir)
        if not p.exists():
            return {}
        try:
            # utf-8-sig: 容忍 BOM(用户可能手动编辑过这个文件)
            return json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            return {}

    def _save_aliases(self, dataset_dir: Path, aliases: dict) -> None:
        p = self._aliases_path(dataset_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(aliases, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get_alias(self, dataset_dir: Path, ep_idx: int) -> str:
        aliases = self._load_aliases(dataset_dir)
        return aliases.get(str(ep_idx), f"ep_{ep_idx:04d}")

    def set_alias(self, dataset_dir: Path, ep_idx: int, new_alias: str) -> None:
        if not new_alias:
            raise ValueError("alias must not be empty")
        aliases = self._load_aliases(dataset_dir)
        # 唯一性检查
        for k, v in aliases.items():
            if v == new_alias and int(k) != int(ep_idx):
                raise ValueError(
                    f"alias '{new_alias}' already used by ep #{k}"
                )
        aliases[str(ep_idx)] = new_alias
        self._save_aliases(dataset_dir, aliases)

    # ---- LeRobot meta 读取 ----

    def _read_info(self, dataset_dir: Path) -> dict:
        p = Path(dataset_dir) / "meta" / "info.json"
        if not p.exists():
            return {"fps": 30, "total_episodes": 0}
        return json.loads(p.read_text(encoding="utf-8"))

    def _read_episodes_meta(self, dataset_dir: Path) -> list:
        p = Path(dataset_dir) / "meta" / "episodes.jsonl"
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def _read_episodes_stats(self, dataset_dir: Path) -> list:
        p = Path(dataset_dir) / "meta" / "episodes_stats.jsonl"
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def _episode_paths(self, dataset_dir: Path, ep_idx: int):
        """返回 (parquet_path, mp4_wrist 或 None, mp4_high 或 None)."""
        ds = Path(dataset_dir)
        pq = ds / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        mp4w = (ds / "videos" / "chunk-000"
                / "observation.images.cam_wrist"
                / f"episode_{ep_idx:06d}.mp4")
        mp4h = (ds / "videos" / "chunk-000"
                / "observation.images.cam_high"
                / f"episode_{ep_idx:06d}.mp4")
        return pq, (mp4w if mp4w.exists() else None), (mp4h if mp4h.exists() else None)

    def _lock_path(self, dataset_dir: Path) -> Path:
        return Path(dataset_dir) / _REWRITE_LOCK_NAME

    # ---- audit ----

    def _audit_one_fallback(self, dataset_dir: Path, ep_idx: int):
        """无 cv2 / data_pipeline 不可用时的本地实现."""
        pq, _, _ = self._episode_paths(dataset_dir, ep_idx)
        if not pq.exists():
            return {
                "T": 0, "duration": 0.0, "actual_fps": 0.0,
                "qpos_action_diff_mean": 0.0, "qpos_action_diff_max": 0.0,
                "issues": ["MISSING_PARQUET"],
            }
        df = pd.read_parquet(pq)
        T = len(df)
        try:
            state = np.stack(df["observation.state"].values)
            action = np.stack(df["action"].values)
            diff = np.abs(state[:, :7] - action[:, :7])
            diff_mean = float(diff.mean())
            diff_max = float(diff.max())
        except Exception:
            diff_mean = diff_max = 0.0
        try:
            ts = df["timestamp"].values
            duration = float(ts[-1] - ts[0]) if T > 1 else 0.0
            actual_fps = (T - 1) / duration if duration > 0 else 0.0
        except Exception:
            duration = 0.0
            actual_fps = 0.0

        issues = []
        if actual_fps > 0 and actual_fps < 25:
            issues.append(f"LOW_FPS={actual_fps:.1f}")
        if duration < 3:
            issues.append(f"TOO_SHORT={duration:.1f}s")
        if duration > 60:
            issues.append(f"TOO_LONG={duration:.1f}s")
        if diff_mean > 10:
            issues.append(f"HIGH_DIFF_MEAN={diff_mean:.1f}")

        return {
            "T": T, "duration": duration, "actual_fps": actual_fps,
            "qpos_action_diff_mean": diff_mean,
            "qpos_action_diff_max": diff_max,
            "issues": issues,
        }

    def _audit_one(self, dataset_dir: Path, ep_idx: int) -> dict:
        """同 audit_dataset.audit_episode 的语义(fps/diff/duration/issues)."""
        return self._audit_one_fallback(dataset_dir, ep_idx)

    # ---- 格式检测 & B 格式 (agilex_raw8) 支持 ----

    def detect_format(self, dataset_dir: Path) -> str:
        """返回 'lerobot' | 'agilex_raw8' | 'empty'."""
        ds = Path(dataset_dir)
        if not ds.exists():
            return "empty"
        if (ds / "meta" / "info.json").exists() or (ds / "meta" / "episodes.jsonl").exists():
            return "lerobot"
        if (ds / "realstack_episodes.jsonl").exists():
            return "agilex_raw8"
        for d in ds.glob("episode_*"):
            if d.is_dir() and d.name.split("_")[-1].isdigit():
                return "agilex_raw8"
        return "empty"

    def discover_datasets(self, root: Path, max_depth: int = 3) -> list[tuple[Path, str]]:
        """递归扫描 root 下所有可预览的数据集 (B 格式 agilex_raw8 与 LeRobot)。
        返回 [(dataset_path, fmt), ...], B 格式排在前面方便优先浏览。"""
        base = Path(root)
        if not base.is_dir():
            return []
        skip_names = {"meta", "data", "videos", "nero_meta", "realstack_runs", "_work", ".git", "__pycache__"}
        found: list[tuple[Path, str]] = []

        def _walk(cur: Path, depth: int):
            fmt = self.detect_format(cur)
            if fmt in ("agilex_raw8", "lerobot"):
                found.append((cur, fmt))
                return
            if depth >= max_depth:
                return
            try:
                children = sorted((p for p in cur.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
            except OSError:
                return
            for child in children:
                name = child.name
                if name in skip_names or name.startswith("episode_") or name.startswith("."):
                    continue
                _walk(child, depth + 1)

        _walk(base, 0)
        found.sort(key=lambda item: (0 if item[1] == "agilex_raw8" else 1, str(item[0]).lower()))
        return found

    def _read_raw_sidecar(self, dataset_dir: Path) -> dict[int, dict]:
        p = Path(dataset_dir) / "realstack_episodes.jsonl"
        if not p.exists():
            return {}
        out: dict[int, dict] = {}
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                out[int(rec["episode_index"])] = rec
            except Exception:
                continue
        return out

    def _audit_raw_episode(self, ep_dir: Path, sidecar: Optional[dict]) -> dict:
        counts = sidecar.get("counts", {}) if isinstance(sidecar, dict) else {}
        meta = sidecar.get("meta", {}) if isinstance(sidecar, dict) else {}

        n_high = int(counts.get("cam_high", 0) or 0)
        n_wrist = int(counts.get("cam_wrist", 0) or 0)
        n_frames = n_high or n_wrist or int(counts.get("puppet", 0) or 0)

        duration = 0.0
        tb, te = meta.get("t_begin"), meta.get("t_end")
        if isinstance(tb, (int, float)) and isinstance(te, (int, float)) and te > tb:
            duration = float(te - tb)

        # 仅在缺少 sidecar 统计时才扫目录（如孤儿 episode），保证 60+ 条数据集秒开
        if sidecar is None or n_frames == 0 or duration <= 0.0:
            high_files = _sorted_ts_files(ep_dir / "camera" / "color" / "cam_high", ".jpg")
            wrist_files = _sorted_ts_files(ep_dir / "camera" / "color" / "cam_wrist", ".jpg")
            puppet_files = _sorted_ts_files(ep_dir / "arm" / "jointState" / "puppet", ".json")
            n_high = len(high_files)
            n_wrist = len(wrist_files)
            primary = high_files or wrist_files or puppet_files
            if n_frames == 0:
                n_frames = len(primary)
            if duration <= 0.0 and len(primary) > 1:
                duration = max(0.0, float(primary[-1][0] - primary[0][0]))

        actual_fps = ((n_frames - 1) / duration) if (n_frames > 1 and duration > 0.0) else 0.0
        diff_mean = diff_max = 0.0

        issues = []
        if sidecar is None:
            issues.append("ORPHAN")
        if n_high == 0 and n_wrist == 0:
            issues.append("MISSING_IMAGES")
        if actual_fps > 0 and actual_fps < 20:
            issues.append(f"LOW_FPS={actual_fps:.1f}")
        if duration < 3.0:
            issues.append(f"TOO_SHORT={duration:.1f}s")
        if duration > 90.0:
            issues.append(f"TOO_LONG={duration:.1f}s")

        return {
            "T": n_frames,
            "duration": duration,
            "actual_fps": actual_fps,
            "qpos_action_diff_mean": diff_mean,
            "qpos_action_diff_max": diff_max,
            "issues": issues,
        }

    def _list_raw_episodes(self, ds: Path) -> list:
        sidecars = self._read_raw_sidecar(ds)
        aliases = self._load_aliases(ds)
        new_aliases = dict(aliases)

        ep_dirs: list[tuple[int, Path]] = []
        for d in ds.glob("episode_*"):
            suf = d.name.split("_")[-1]
            if d.is_dir() and suf.isdigit():
                ep_dirs.append((int(suf), d))
        ep_dirs.sort(key=lambda x: x[0])

        result = []
        for ep_idx, ep_dir in ep_dirs:
            sc = sidecars.get(ep_idx)
            meta = sc.get("meta", {}) if isinstance(sc, dict) else {}
            task = str(meta.get("task") or "") if isinstance(meta, dict) else ""
            r = self._audit_raw_episode(ep_dir, sc)
            issues = list(r["issues"])
            status = _classify(issues)

            if str(ep_idx) not in new_aliases:
                new_aliases[str(ep_idx)] = f"episode_{ep_idx:03d}"
            alias = new_aliases.get(str(ep_idx), f"episode_{ep_idx:03d}")

            result.append(EpisodeInfo(
                ep_idx=ep_idx,
                alias=alias,
                task=task or "(未填任务)",
                n_frames=int(r["T"]),
                duration=float(r["duration"]),
                actual_fps=float(r["actual_fps"]),
                qpos_action_diff_mean=float(r["qpos_action_diff_mean"]),
                qpos_action_diff_max=float(r["qpos_action_diff_max"]),
                issues=issues,
                status=status,
                format="agilex_raw8",
                episode_dir=ep_dir,
                is_orphan=(sc is None),
            ))

        if new_aliases != aliases:
            self._save_aliases(ds, new_aliases)
        return result

    def _delete_raw_episode(self, ds: Path, ep_idx: int) -> None:
        ep_dir = ds / f"episode_{int(ep_idx)}"
        if not ep_dir.exists():
            raise ValueError(f"episode_{ep_idx} 不存在于 {ds}")
        shutil.rmtree(ep_dir)

        sidecar_path = ds / "realstack_episodes.jsonl"
        if sidecar_path.exists():
            kept = []
            for line in sidecar_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    if int(rec.get("episode_index", -1)) == int(ep_idx):
                        continue
                except Exception:
                    pass
                kept.append(s)
            sidecar_path.write_text(("\n".join(kept) + ("\n" if kept else "")), encoding="utf-8")

        aliases = self._load_aliases(ds)
        if aliases.pop(str(ep_idx), None) is not None:
            self._save_aliases(ds, aliases)

    # ---- 公共 API ----

    def list_episodes(self, dataset_dir: Path) -> list:
        ds = Path(dataset_dir)
        lock = self._lock_path(ds)
        if lock.exists():
            # 上次删除/重写未完成 — 拒载,提示用户
            try:
                content = lock.read_text(encoding="utf-8", errors="replace")[:500]
            except Exception:
                content = "(无法读取锁文件)"
            raise DatasetRewriteLockedError(
                f"dataset 上次删除/重写未完成,锁文件未释放: {lock}\n"
                f"锁文件内容:\n{content}\n"
                f"请手动检查 dataset 一致性后删除该锁文件,或从备份恢复."
            )

        if self.detect_format(ds) == "agilex_raw8":
            return self._list_raw_episodes(ds)

        eps_meta = self._read_episodes_meta(ds)
        aliases = self._load_aliases(ds)

        result = []
        new_aliases = dict(aliases)
        for em in eps_meta:
            ep_idx = int(em["episode_index"])
            tasks = em.get("tasks") or ["?"]
            task = tasks[0] if isinstance(tasks, list) and tasks else "?"

            pq, mp4w, mp4h = self._episode_paths(ds, ep_idx)
            # FIX: 已被 delete_episode 删 parquet 的 ep,从列表跳过 + 清掉残留 alias
            if not pq.exists():
                new_aliases.pop(str(ep_idx), None)
                continue

            r = self._audit_one(ds, ep_idx)
            n = int(r.get("T", 0))
            dur = float(r.get("duration", 0.0))
            afps = float(r.get("actual_fps", 0.0))
            dm = float(r.get("qpos_action_diff_mean", 0.0))
            dmx = float(r.get("qpos_action_diff_max", 0.0))
            issues = list(r.get("issues", []))
            status = _classify(issues)

            # 自动生成默认 alias(若没记录)
            if str(ep_idx) not in new_aliases:
                new_aliases[str(ep_idx)] = self.make_default_alias(task, ep_idx)
            alias = new_aliases.get(str(ep_idx), f"ep_{ep_idx:04d}")

            result.append(EpisodeInfo(
                ep_idx=ep_idx,
                alias=alias,
                task=task,
                n_frames=n,
                duration=dur,
                actual_fps=afps,
                qpos_action_diff_mean=dm,
                qpos_action_diff_max=dmx,
                issues=issues,
                status=status,
                parquet_path=pq,
                mp4_wrist_path=mp4w,
                mp4_high_path=mp4h,
            ))

        if new_aliases != aliases:
            self._save_aliases(ds, new_aliases)
        return result

    # ---- 删除内部 helper ----

    def _safe_delete_mp4s(self, mp4_paths: Iterable[Path]) -> None:
        """先 rename .deleting → unlink,避免 Windows 上 cv2 句柄占用导致半死状态.

        任何一个 mp4 rename 失败 → 抛 PermissionError,回滚已 rename 的 mp4.
        """
        paths = [Path(p) for p in mp4_paths if p is not None and Path(p).exists()]
        renamed: list[tuple[Path, Path]] = []
        try:
            for p in paths:
                tmp = p.with_suffix(p.suffix + ".deleting")
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except Exception:
                        pass
                try:
                    p.rename(tmp)
                except PermissionError as e:
                    raise PermissionError(
                        f"mp4 文件被占用,无法删除: {p.name}\n"
                        f"请先停止 Replay 播放器(或切到其它 episode)再重试.\n"
                        f"原始错误: {e}"
                    ) from e
                renamed.append((tmp, p))
            for tmp, _ in renamed:
                try:
                    tmp.unlink()
                except Exception as e:
                    print(f"[delete_episode] tmp unlink failed (not fatal): {tmp} {e}",
                          file=sys.stderr)
        except PermissionError:
            # 回滚已 rename 的 mp4
            for tmp, orig in renamed:
                if tmp.exists() and not orig.exists():
                    try:
                        tmp.rename(orig)
                    except Exception as e:
                        print(f"[delete_episode] rollback rename failed: {tmp} -> {orig} {e}",
                              file=sys.stderr)
            raise

    def _rewrite_parquet_index(
        self,
        old_pq: Path,
        new_pq: Path,
        new_episode_index: int,
        frame_index_shift: int,
    ) -> None:
        """重写 parquet:把 episode_index 列改为 new_episode_index,
        index 列每个值减 frame_index_shift(LeRobot global 累计 index).
        保留原 schema metadata(huggingface 字段)以兼容 LeRobotDataset 加载."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(old_pq)
        n = len(table)

        # 取原 fields 以保留 metadata
        schema = table.schema

        ep_idx_field_pos = schema.get_field_index("episode_index")
        if ep_idx_field_pos < 0:
            raise RuntimeError(f"parquet {old_pq} 缺 episode_index 列")
        new_ep_arr = pa.array([int(new_episode_index)] * n, type=pa.int64())
        table = table.set_column(
            ep_idx_field_pos,
            schema.field(ep_idx_field_pos),
            new_ep_arr,
        )

        if frame_index_shift != 0:
            idx_field_pos = schema.get_field_index("index")
            if idx_field_pos < 0:
                raise RuntimeError(f"parquet {old_pq} 缺 index 列")
            old_index = table.column(idx_field_pos).to_pylist()
            new_index_arr = pa.array(
                [int(v) - int(frame_index_shift) for v in old_index],
                type=pa.int64(),
            )
            table = table.set_column(
                idx_field_pos,
                schema.field(idx_field_pos),
                new_index_arr,
            )

        # 写到新路径(若 new == old 也允许 — 仅 episode_index 列变化)
        new_pq.parent.mkdir(parents=True, exist_ok=True)
        # 用临时文件 + replace,避免半写入
        tmp_path = new_pq.with_suffix(new_pq.suffix + ".tmp")
        if tmp_path.exists():
            tmp_path.unlink()
        pq.write_table(table, tmp_path)
        if new_pq.exists():
            new_pq.unlink()
        tmp_path.rename(new_pq)

    def _shift_inner_stats_int(self, inner: dict, shift: int) -> dict:
        """把 stats 的 {min,max,mean} 列表整体偏移 shift(用于 index/episode_index)."""
        out = dict(inner)
        for k in ("min", "max", "mean"):
            if k in out and isinstance(out[k], list):
                out[k] = [
                    (v - shift) if isinstance(v, (int, float)) else v
                    for v in out[k]
                ]
        return out

    def _set_inner_stats_constant_int(self, inner: dict, value: int) -> dict:
        """把 stats 的 {min,max,mean} 列表整体设为常量 value,std 设 0."""
        out = dict(inner)
        for k in ("min", "max", "mean"):
            if k in out and isinstance(out[k], list):
                out[k] = [value for _ in out[k]]
        if "std" in out and isinstance(out["std"], list):
            out["std"] = [0.0 for _ in out["std"]]
        return out

    # ---- 真删 + 重写 ----

    def delete_episode(self, dataset_dir: Path, ep_idx: int) -> None:
        """**真删一条 ep + 重写 meta + 重 index 后续 ep**.

        流程:
          1. 写 .rewriting.lock(含时间戳 + ep_idx)
          2. 删 ep_idx 的 mp4(先 rename .deleting,确保 cv2 句柄释放)
          3. 删 ep_idx 的 parquet,pop alias
          4. for old_idx in (ep_idx+1 .. total-1):
             - 重写 parquet(episode_index = new_idx, index -= deleted_frames),rename 到新路径
             - rename 两路 mp4 到新 idx
             - alias map 重映射
          5. 重写 meta/episodes.jsonl(去 ep_idx + 后续 idx -= 1)
          6. 重写 meta/episodes_stats.jsonl(同上 + 内部 episode_index/index 列偏移)
          7. 重写 meta/info.json(total_episodes / total_frames / total_videos / splits)
          8. 删 meta/stats.json(若存在 — 旧聚合失效,需 finalize 重算)
          9. 删 .rewriting.lock

        任意步崩 → .rewriting.lock 留下 → list_episodes 拒载并提示用户.

        ⚠️ caller 必须先释放 cv2.VideoCapture(browser._on_delete 已处理).
        """
        ds = Path(dataset_dir)
        lock = self._lock_path(ds)
        if lock.exists():
            raise DatasetRewriteLockedError(
                f"dataset 上次删除/重写未完成,锁文件存在: {lock}.\n"
                f"请先手动检查并删除该锁文件."
            )

        if self.detect_format(ds) == "agilex_raw8":
            self._delete_raw_episode(ds, ep_idx)
            return

        # 读 meta
        info = self._read_info(ds)
        eps_meta = self._read_episodes_meta(ds)
        eps_stats = self._read_episodes_stats(ds)

        # 定位被删 ep 的 length(frames 数)
        ep_meta_to_delete = next(
            (e for e in eps_meta if int(e["episode_index"]) == int(ep_idx)),
            None,
        )
        if ep_meta_to_delete is None:
            raise FileNotFoundError(
                f"meta/episodes.jsonl 中不存在 episode_index={ep_idx}"
            )
        deleted_frames = int(ep_meta_to_delete.get("length", 0))

        total_before = int(info.get("total_episodes", len(eps_meta)))

        # 写锁
        lock_content = {
            "timestamp": datetime.now().isoformat(),
            "ep_to_delete": int(ep_idx),
            "total_episodes_before": total_before,
            "deleted_frames": deleted_frames,
            "dataset_dir": str(ds),
        }
        lock.write_text(
            json.dumps(lock_content, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 整个流程包在 try 里,失败 → lock 保留
        # 1. 删 ep_idx 的 mp4(用 _safe_delete_mp4s 处理 Windows 占用)
        pq_path, mp4w, mp4h = self._episode_paths(ds, ep_idx)
        self._safe_delete_mp4s([m for m in (mp4w, mp4h) if m is not None])

        # 2. 删 ep_idx 的 parquet
        if pq_path is not None and pq_path.exists():
            pq_path.unlink()

        # 3. 处理 aliases:pop ep_idx 的,并准备 remap 后续
        aliases = self._load_aliases(ds)
        aliases.pop(str(ep_idx), None)

        # 4. 后续 ep 重 index(old_idx > ep_idx → new_idx = old_idx - 1)
        following = sorted(
            [e for e in eps_meta if int(e["episode_index"]) > int(ep_idx)],
            key=lambda x: int(x["episode_index"]),
        )
        # 注意:必须按 old_idx 升序处理,否则 ep_2 rename 成 ep_1 时若 ep_1 还没被删,会撞
        # (但 ep_1 = ep_idx 已经删了,所以从 ep_idx+1 开始升序处理,逐个 -1 是安全的)
        for old_meta in following:
            old_idx = int(old_meta["episode_index"])
            new_idx = old_idx - 1

            # parquet 重写(列改写 + rename)
            old_pq = ds / "data" / "chunk-000" / f"episode_{old_idx:06d}.parquet"
            new_pq = ds / "data" / "chunk-000" / f"episode_{new_idx:06d}.parquet"
            if old_pq.exists():
                self._rewrite_parquet_index(
                    old_pq=old_pq,
                    new_pq=new_pq,
                    new_episode_index=new_idx,
                    frame_index_shift=deleted_frames,
                )
                if old_pq.exists() and old_pq != new_pq:
                    old_pq.unlink()

            # mp4 rename
            for cam in ("cam_wrist", "cam_high"):
                cam_dir = ds / "videos" / "chunk-000" / f"observation.images.{cam}"
                old_mp4 = cam_dir / f"episode_{old_idx:06d}.mp4"
                new_mp4 = cam_dir / f"episode_{new_idx:06d}.mp4"
                if old_mp4.exists():
                    if new_mp4.exists():
                        # 极端情况:之前部分失败留下了同名 — 清掉
                        try:
                            new_mp4.unlink()
                        except Exception:
                            pass
                    old_mp4.rename(new_mp4)

            # alias remap
            if str(old_idx) in aliases:
                aliases[str(new_idx)] = aliases.pop(str(old_idx))

        # 写 aliases.json
        self._save_aliases(ds, aliases)

        # 5. 重写 meta/episodes.jsonl
        new_eps_meta = []
        for em in eps_meta:
            oi = int(em["episode_index"])
            if oi == int(ep_idx):
                continue
            ne = dict(em)
            ne["episode_index"] = oi if oi < int(ep_idx) else oi - 1
            new_eps_meta.append(ne)
        new_eps_meta.sort(key=lambda x: int(x["episode_index"]))
        eps_jsonl = ds / "meta" / "episodes.jsonl"
        with eps_jsonl.open("w", encoding="utf-8") as f:
            for em in new_eps_meta:
                f.write(json.dumps(em, ensure_ascii=False) + "\n")

        # 6. 重写 meta/episodes_stats.jsonl
        if eps_stats:
            new_eps_stats = []
            for es in eps_stats:
                oi = int(es["episode_index"])
                if oi == int(ep_idx):
                    continue
                ni = oi if oi < int(ep_idx) else oi - 1
                new_es = dict(es)
                new_es["episode_index"] = ni
                stats = dict(es.get("stats", {}))
                # episode_index 内部 stats:常量 = ni
                if "episode_index" in stats:
                    stats["episode_index"] = self._set_inner_stats_constant_int(
                        stats["episode_index"], ni
                    )
                # index 内部 stats:若 oi > ep_idx,整体减 deleted_frames
                if oi > int(ep_idx) and "index" in stats:
                    stats["index"] = self._shift_inner_stats_int(
                        stats["index"], deleted_frames
                    )
                new_es["stats"] = stats
                new_eps_stats.append(new_es)
            new_eps_stats.sort(key=lambda x: int(x["episode_index"]))
            stats_jsonl = ds / "meta" / "episodes_stats.jsonl"
            with stats_jsonl.open("w", encoding="utf-8") as f:
                for es in new_eps_stats:
                    f.write(json.dumps(es, ensure_ascii=False) + "\n")

        # 7. 重写 meta/info.json
        new_total_eps = max(0, total_before - 1)
        info["total_episodes"] = new_total_eps
        info["total_frames"] = max(0, int(info.get("total_frames", 0)) - deleted_frames)
        info["total_videos"] = max(0, int(info.get("total_videos", 0)) - 2)
        if isinstance(info.get("splits"), dict) and "train" in info["splits"]:
            info["splits"]["train"] = f"0:{new_total_eps}"
        with (ds / "meta" / "info.json").open("w", encoding="utf-8") as f:
            json.dump(info, f, indent=4, ensure_ascii=False)

        # 8. 删 stats.json(聚合失效,finalize 时重算)
        stats_json = ds / "meta" / "stats.json"
        if stats_json.exists():
            try:
                stats_json.unlink()
            except Exception:
                pass

        # 9. 删 lock
        lock.unlink()

    @staticmethod
    def summarize_episodes(eps: list) -> dict:
        total_frames = sum(e.n_frames for e in eps)
        total_duration = sum(e.duration for e in eps)
        issue_count = sum(1 for e in eps if e.status != "ok")
        return {
            "n_episodes": len(eps),
            "n_ok": sum(1 for e in eps if e.status == "ok"),
            "n_warning": sum(1 for e in eps if e.status == "warning"),
            "n_bad": sum(1 for e in eps if e.status == "bad"),
            "total_frames": total_frames,
            "total_duration_s": total_duration,
            "issue_count": issue_count,
        }

    def get_summary(self, dataset_dir: Path) -> dict:
        return self.summarize_episodes(self.list_episodes(dataset_dir))

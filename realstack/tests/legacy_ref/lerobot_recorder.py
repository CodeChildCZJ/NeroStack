# 冻结参照 (只读, 永不修改)。
# 来源: data_pipeline/core/recorder.py @ commit 3f3693e532ad6b5c2bb10b70e4dcd397fc079df5,
#       取自 HEAD 树 (git show 3f3693e:<path>), 非工作区。
#       该文件在 3f3693e 与 HEAD 0aa802a 之间无改动; 主工作区版本与之一致。
# 对标: data_pipeline/core/recorder.py::LeRobotRecorder / EpisodeBuffer (原样)。
# 差异: 仅在顶部加了本注释块 (8 行); 源文件没有 data_pipeline 包内 import, import 改写 0 行。
#       其后逐字节等于源 blob。
# 注意: import 本模块即全局 monkey-patch lerobot encode_video_frames (h264/crf23), 与旧采集一致。
"""LeRobotDataset 直接写盘 recorder(替代 hdf5 + 后期 convert).

设计要点:
  * LeRobotDataset.create() 用 features dict 显式声明 16 维 state/action + 两路 video.
  * add_frame 把 image 写成 png 到 root/images/{key}/episode_NNNNNN/frame_NNNNNN.png(磁盘缓冲).
  * save_episode() 调 encode_video_frames(png -> mp4),写 parquet,删 png 临时目录.
  * 默认 vcodec 是 libsvtav1(svt-av1)— Windows pyav 17 上偶尔不稳;
    我们在 import 时把 lerobot.common.datasets.video_utils.encode_video_frames
    monkey-patch 成默认 libx264 / crf23 / g=None,并同步把
    lerobot.common.datasets.lerobot_dataset 模块里的引用也换掉(已 `from ... import encode_video_frames`).
  * Backspace = LeRobotDataset.clear_episode_buffer() 已是 native API,
    底层做 rmtree(temp png dir) 并重置 buffer dict.
  * BGR -> RGB 由主循环 collect.py 负责(LeRobot 期望 RGB uint8 HWC).

任何 episode 内只能有 1 个 task 字符串(LeRobot v2.1 允许多 task,但我们简化).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# 诊断源(保留,只在 UI 显示,不落盘)
# ---------------------------------------------------------------------------
DIAG_SRCS = ("leader_joints", "leader_gripper", "follower_joints", "cam_wrist", "cam_high")


# ---------------------------------------------------------------------------
# 16 维布局 motor 名称(单臂模式 follower 占前 8,后 8 填 0)
# ---------------------------------------------------------------------------
MOTORS_16 = [
    "right_j1", "right_j2", "right_j3", "right_j4",
    "right_j5", "right_j6", "right_j7", "right_gripper",
    "left_j1",  "left_j2",  "left_j3",  "left_j4",
    "left_j5",  "left_j6",  "left_j7",  "left_gripper",
]


# ---------------------------------------------------------------------------
# Codec patch: 默认 svtav1 -> libx264 (Windows pyav 17 上 svtav1 偶发崩)
# 必须在 import LeRobotDataset 之前完成
# ---------------------------------------------------------------------------
def _patch_codec_to_libx264(crf: int = 23):
    """Monkey-patch encode_video_frames 的默认 vcodec/crf/g.

    LeRobot 内部从未传 vcodec 参数,直接调
        encode_video_frames(img_dir, video_path, self.fps, overwrite=True)
    所以改默认 kwargs 就足够.
    """
    from lerobot.common.datasets import video_utils as _vu
    from lerobot.common.datasets import lerobot_dataset as _ld

    _orig = _vu.encode_video_frames

    def _patched(imgs_dir, video_path, fps,
                 vcodec: str = "h264",
                 pix_fmt: str = "yuv420p",
                 g=None,                      # h264 不用 svtav1 的 g=2
                 crf: int = crf,
                 fast_decode: int = 0,
                 log_level=None,
                 overwrite: bool = False):
        # h264 不接受 svtav1-params;只透传它认识的参数
        return _orig(
            imgs_dir=imgs_dir,
            video_path=video_path,
            fps=fps,
            vcodec=vcodec,
            pix_fmt=pix_fmt,
            g=g,
            crf=crf,
            fast_decode=fast_decode,
            log_level=log_level if log_level is not None else _vu.av.logging.ERROR,
            overwrite=overwrite,
        )

    _vu.encode_video_frames = _patched
    # lerobot_dataset.py 第 71 行 `from ... import encode_video_frames`
    # 已绑定旧引用,必须同步替换
    _ld.encode_video_frames = _patched


_patch_codec_to_libx264(crf=23)


# Patch 完后再 import (顺序敏感)
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


# ---------------------------------------------------------------------------
# Episode 缓冲(内存只攒 state/action/timestamp/diag;图像直接交给 LeRobot 落 png)
# ---------------------------------------------------------------------------
@dataclass
class EpisodeBuffer:
    """轻量 wrapper:实际数据存 LeRobotDataset.episode_buffer.

    本类只保留:
      * frame_count   — 已 add_frame 的帧数(同 ds.episode_buffer["size"])
      * start_ts      — 第一帧 monotonic 时间
      * last_ts       — 最后一帧 monotonic 时间
      * diag_age_ms   — 每帧每源的 age,仅供 UI / debug
    """
    frame_count: int = 0
    start_ts: float = 0.0
    last_ts: float = 0.0
    diag_age_ms: Dict[str, List[float]] = field(
        default_factory=lambda: {s: [] for s in DIAG_SRCS}
    )

    def __len__(self) -> int:
        return self.frame_count

    def note_frame(self, ts: float, diag_ages: Dict[str, float]):
        if self.frame_count == 0:
            self.start_ts = ts
        self.last_ts = ts
        self.frame_count += 1
        for s in DIAG_SRCS:
            self.diag_age_ms[s].append(diag_ages.get(s, -1.0))

    def clear(self):
        self.frame_count = 0
        self.start_ts = 0.0
        self.last_ts = 0.0
        for s in DIAG_SRCS:
            self.diag_age_ms[s].clear()

    def duration_s(self) -> float:
        if self.frame_count < 2:
            return 0.0
        return float(self.last_ts - self.start_ts)

    def actual_fps(self) -> float:
        d = self.duration_s()
        if d <= 0:
            return 0.0
        return (self.frame_count - 1) / d


# ---------------------------------------------------------------------------
# LeRobot recorder
# ---------------------------------------------------------------------------
class LeRobotRecorder:
    """直接写 LeRobotDataset(mp4 + parquet)."""

    def __init__(
        self,
        dataset_dir: str,
        task: str,
        fps: int = 30,
        cam_h: int = 480,
        cam_w: int = 640,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.task = task
        self.fps = int(fps)
        self.cam_h = cam_h
        self.cam_w = cam_w

        # repo_id 只是 LeRobot 元数据里的字符串(我们不 push),用 dataset 目录名即可
        self.repo_id = f"local/{self.dataset_dir.name}"

        self.features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (16,),
                "names": MOTORS_16,
            },
            "action": {
                "dtype": "float32",
                "shape": (16,),
                "names": MOTORS_16,
            },
            "observation.images.cam_wrist": {
                "dtype": "video",
                "shape": (cam_h, cam_w, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.images.cam_high": {
                "dtype": "video",
                "shape": (cam_h, cam_w, 3),
                "names": ["height", "width", "channels"],
            },
        }

        self.ds: Optional[LeRobotDataset] = None
        self._init_dataset()

    # ---- dataset bring-up ----
    def _init_dataset(self):
        info_json = self.dataset_dir / "meta" / "info.json"
        # P0-A: 之前判断 "info.json 存在 → resume",但 LeRobot create 会在
        # 第一帧落盘前就写 info.json(total_episodes=0)。用户在 UI 里建了
        # dataset_dir、试录一次没采就关、下次 START 又进来 — 看上去是 resume,
        # 实际上没有任何 episode 数据。LeRobotDataset(...) 构造时会调
        # LeRobotDatasetMetadata.load_metadata() → load_episodes_stats(),
        # 缺 episodes_stats.jsonl 触发 pull_from_repo → 401(repo_id=local/xxx
        # 不在 hub) → 抛 RepositoryNotFoundError。
        # 修复:只要 total_episodes == 0(无论 info.json 在不在),都按"新建"处理。
        if info_json.exists() and self._read_total_episodes(info_json) > 0:
            # Resume:加载现有 dataset(并保持 codec patch 生效)
            print(f"[Recorder] resume existing dataset at {self.dataset_dir}")
            self.ds = LeRobotDataset(repo_id=self.repo_id, root=self.dataset_dir)
            # 校验 features schema 兼容(单臂模式 16 维)
            existing = self.ds.features.get("observation.state")
            if existing is not None:
                got_shape = tuple(existing["shape"])
                if got_shape != (16,):
                    raise RuntimeError(
                        f"现有 dataset 的 observation.state shape={got_shape} != (16,);"
                        f"换个空目录或删掉 {self.dataset_dir}"
                    )
            # 重置 episode buffer(确保从空开始,避免上次中途崩留下脏数据)
            self.ds.episode_buffer = self.ds.create_episode_buffer()
            # 关键!resume 走 LeRobotDataset(...) 构造器不会初始化 image_writer,
            # 导致 add_frame 同步 PIL.save PNG → ~78ms/帧。手动启动 async writer。
            self.ds.start_image_writer(num_processes=0, num_threads=4)
        else:
            # 新建 / 0-episode 的空架子:走 create 路径。
            # info.json 存在但 0 ep → 当作"用户在原地继续采"处理,删掉旧空架子
            # 重新 create(不改用户选择的 dataset_dir,绝不加 timestamp 后缀)。
            if info_json.exists():
                print(f"[Recorder] dataset_dir 已存在但 0 episode,清空后重建: {self.dataset_dir}")
                import shutil
                # 把整个目录清掉(只有 meta/ + 可能空的 images/),再让 create 重建
                # rmtree 失败(Windows 文件占用)→ 让 create 自己 FileExistsError 出来
                try:
                    shutil.rmtree(self.dataset_dir)
                except OSError as e:
                    raise RuntimeError(
                        f"无法清理已有空 dataset 目录 {self.dataset_dir}: {e!r};"
                        f"请手动删除该目录后重试"
                    ) from e
            else:
                print(f"[Recorder] create new dataset at {self.dataset_dir}")
                # LeRobotDatasetMetadata.create 内部 root.mkdir(exist_ok=False) —
                # 用户可能预先 mkdir 了空目录,得删掉,否则 create 会 FileExistsError.
                self.dataset_dir.mkdir(parents=True, exist_ok=True)
                try:
                    self.dataset_dir.rmdir()   # 仅空目录可删
                except OSError:
                    pass
            self.ds = LeRobotDataset.create(
                repo_id=self.repo_id,
                fps=self.fps,
                root=self.dataset_dir,
                features=self.features,
                use_videos=True,
                # 异步线程写 png — 主循环 add_frame 不会被 PIL.save 阻塞.
                image_writer_threads=4,
            )

    @staticmethod
    def _read_total_episodes(info_json: Path) -> int:
        """读 meta/info.json 的 total_episodes 字段,失败返回 0(走新建路径)。"""
        try:
            import json
            with open(info_json, encoding="utf-8") as f:
                return int(json.load(f).get("total_episodes", 0))
        except Exception as e:
            print(f"[Recorder._read_total_episodes warn] {e!r}, 当作 0 处理")
            return 0

    # ---- properties ----
    @property
    def next_idx(self) -> int:
        return int(self.ds.meta.total_episodes) if self.ds is not None else 0

    # ---- per-frame ----
    def add_frame(
        self,
        qpos_16: np.ndarray,
        action_16: np.ndarray,
        rgb_wrist: np.ndarray,
        rgb_high: np.ndarray,
    ):
        """qpos_16/action_16: float32 (16,);rgb_*: uint8 HWC RGB."""
        frame = {
            "task": self.task,
            "observation.state": np.asarray(qpos_16, dtype=np.float32),
            "action": np.asarray(action_16, dtype=np.float32),
            "observation.images.cam_wrist": rgb_wrist,
            "observation.images.cam_high": rgb_high,
        }
        self.ds.add_frame(frame)

    # ---- episode boundary ----
    def save(self, buf: EpisodeBuffer) -> str:
        """Encode mp4 + write parquet.返回 episode_index 对应的 parquet 路径."""
        if len(buf) == 0:
            raise ValueError("empty episode buffer")
        ep_idx = self.next_idx
        t0 = time.monotonic()
        # P0-B: LeRobot save_episode 先 pop("size") / pop("task") 再做 parquet 写盘
        # / mp4 encode / check_timestamps_sync,中途任一步失败 episode_buffer 永远
        # 停在被 pop 过的脏状态,下次 save 第一行 validate_episode_buffer 报
        # "size key not found in episode_buffer" — 真正首错被吞,buffer 也被毒化。
        # 修复:任何异常都 (1) 把完整 traceback 写到 stderr + crash.log,
        # (2) 强制 reset episode_buffer 让下一条 ep 至少能起 (本条数据丢)
        # (3) re-raise 让上层(_SaveThread → _on_save_fail → SAVE_FAILED)走原流程。
        try:
            self.ds.save_episode()   # 不传 task,新版 API
        except Exception as e:
            self._dump_save_crash(ep_idx, e)
            # 强制重建空 episode_buffer,避免下一次 save 看到脏 buffer 报 "size key not found"
            try:
                self.ds.episode_buffer = self.ds.create_episode_buffer()
            except Exception as e2:
                print(f"[Recorder.save] 重建 episode_buffer 也失败: {e2!r}", flush=True)
            raise
        dt = time.monotonic() - t0
        parquet_path = self.dataset_dir / self.ds.meta.get_data_file_path(ep_index=ep_idx)
        print(f"[Recorder] save_episode took {dt:.2f}s -> ep{ep_idx:06d}")
        return str(parquet_path)

    def _dump_save_crash(self, ep_idx: int, exc: BaseException):
        """把 save_episode 抛出的完整 traceback 落到 stderr + crash.log,
        否则上层只能看到 repr(exc)、看不出真因(尤其首错被 buffer 毒化盖掉的场景)。"""
        import sys
        import traceback
        from datetime import datetime
        tb = traceback.format_exc()
        msg = (
            f"\n===== [Recorder.save CRASH ep{ep_idx:06d}] "
            f"{datetime.now().isoformat()} =====\n"
            f"dataset_dir: {self.dataset_dir}\n"
            f"exception: {type(exc).__name__}: {exc}\n"
            f"{tb}"
            f"===== end crash =====\n"
        )
        print(msg, file=sys.stderr, flush=True)
        try:
            crash_log = self.dataset_dir / "crash.log"
            crash_log.parent.mkdir(parents=True, exist_ok=True)
            with open(crash_log, "a", encoding="utf-8") as f:
                f.write(msg)
        except Exception as e:
            print(f"[Recorder._dump_save_crash] 写 crash.log 失败: {e!r}", flush=True)

    def finalize_stats(self) -> dict:
        """聚合 episodes_stats.jsonl → 写 meta/stats.json.

        LeRobot v2.1 save_episode 已经自动写 episodes_stats.jsonl 并实时聚合到
        self.meta.stats(纯 numpy aggregate,几毫秒),但 stats.json 文件本身不
        会落盘 —— 部分 LeRobot 训练加载路径(尤其老版本 / 某些 policy 代码)直接
        读 stats.json,缺了会现算或报错。这里把已有的聚合结果显式落盘。

        返回 {'episodes': N, 'stats_path': str, 'wrote': bool} 用于 UI 展示。
        ``wrote=False`` 表示 dataset 一帧没采,什么都没写。
        """
        from lerobot.common.datasets.compute_stats import aggregate_stats
        from lerobot.common.datasets.utils import write_stats, STATS_PATH

        if self.ds is None:
            return {"episodes": 0, "stats_path": "", "wrote": False}

        n_ep = int(self.ds.meta.total_episodes)
        stats_path = self.dataset_dir / STATS_PATH
        if n_ep == 0:
            return {"episodes": 0, "stats_path": str(stats_path), "wrote": False}

        ep_stats_list = list(self.ds.meta.episodes_stats.values())
        if not ep_stats_list:
            return {"episodes": n_ep, "stats_path": str(stats_path), "wrote": False}

        aggregated = aggregate_stats(ep_stats_list)
        # 同步 in-memory + 写盘
        self.ds.meta.stats = aggregated
        write_stats(aggregated, self.dataset_dir)
        return {"episodes": n_ep, "stats_path": str(stats_path), "wrote": True}

    def discard(self):
        """Backspace:扔掉当前 episode buffer 的所有数据(png temp 目录会被 rmtree)."""
        if self.ds is None:
            return
        # AsyncImageWriter 还可能有 pending 写盘,先等它 flush,
        # 否则 LeRobot 内部 shutil.rmtree 会撞 Windows 文件占用 / 空目录残留.
        try:
            self.ds._wait_image_writer()
        except Exception:
            pass
        try:
            self.ds.clear_episode_buffer()
        except OSError as e:
            # Windows 上偶发 rmtree race;手动兜底重置 buffer 让用户继续工作
            print(f"[discard warn] clear_episode_buffer rmtree race: {e!r}; resetting buffer dict only")
            self.ds.episode_buffer = self.ds.create_episode_buffer()


# ---------------------------------------------------------------------------
# 向后兼容:collect.py 旧代码用名字 HDF5Recorder,提供别名(行为是 LeRobot 写)
# ---------------------------------------------------------------------------
HDF5Recorder = LeRobotRecorder

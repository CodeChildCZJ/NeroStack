"""LeRobot v2.1 数据集写盘器 (16 维单臂布局, deg/mm)。

对标: data_pipeline/core/recorder.py::LeRobotRecorder (@3f3693e, 冻结副本 tests/legacy_ref/lerobot_recorder.py)
      + nero_data_ui/controllers/recorder_controller.py::_RecordThread 组 16 维 qpos/action 的规则。
差异:
  * 输入是 SI 的 CollectFrame; 只在本写盘器边界换算 (realstack.core.units, 与旧 vla 常数逐位一致):
      关节 deg = q_rad * (180/pi), 夹爪 mm = gripper_m * 1000。落盘数值单位与旧数据集相同 (deg / mm)。
  * 组帧 = 旧 _RecordThread: state[0:7] = follower deg, state[7] = follower 夹爪 mm (None → 回退 leader,
    copycat 修复); action[0:7] = leader deg, action[7] = leader 夹爪 mm; [8:16] (左臂) = 0。
    旧代码 leader 夹爪永远是数 (短帧给 −1 mm, 照写); 新 ArmState 允许 None → 抛 FrameRejected
    ("leader_gripper_missing"), 该帧什么都不写, episode 保持打开 (与 agilex_raw8 同一策略)。
  * 数值 parity 口径 (P3-R1): 合成输入 (deg/mm 由 core.units 从同一 SI 值得到) 与旧 recorder 逐元素相等;
    真机链路 (CAN int mdeg → T2 解码 rad → 这里 deg) 与旧 `mdeg*0.001` 只保证 atol=1e-9 deg / mm, 不保证字节相等。
  * 编码参数 h264 / yuv420p / g=None / crf=23 显式传给 encode_video_frames (子类覆写 encode_episode_videos),
    不依赖旧代码 import 时的全局 monkey-patch; 结果与旧 patch 下逐帧一致 (测试证明)。
    上游遇到已存在的 mp4 会跳过编码 (resume 设计); 这里**总是重编码 + overwrite** —— 否则 save 中途失败
    (如 wrist 已编码、high 失败) 后下一条同 index 的 episode 会复用旧 wrist 视频。discard /
    resume 打开时都会删掉"未提交 episode" (index == total_episodes) 的 videos/*/episode_<i>.mp4、images/ 与 parquet;
    save 失败 (未提交) 只删 mp4 / parquet, 恢复 buffer + hf_dataset + 保留 png → 可重试 (旧代码重置 buffer = 数据丢失);
    已提交后的失败当作已保存; 侧车按 index 幂等, 失败 → CommittedError (见 end())。
  * 空 episode end() → EmptyEpisodeError (先自动 discard, 可立刻 begin 复用; 旧代码抛 ValueError)。
  * 侧车写入 flush + os.fsync。
  * lerobot 只在构造时 lazy import, realstack 无 lerobot 也能导入。
  * 新增 meta/realstack_episodes.jsonl 侧车 (每 episode 一行: index/outcome/帧数/begin meta), LeRobot 不读它;
    end(outcome, extra=None): extra 并入该行 meta (T4: recorder 的跳过计数); 不给 extra 时与之前逐字节相同。
    旧 recorder 没有 outcome 概念。新增 close() (停 image writer 线程)。
  * features / repo_id / create(use_videos, image_writer_threads=4) / resume (+start_image_writer(0,4)) /
    0-episode 空架子重建 / save 失败 crash.log / discard / finalize_stats 逻辑照旧。
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from realstack.collect.base import (REASON_IMAGE_MISSING, REASON_LEADER_GRIPPER_MISSING, CollectFrame,
                                    CommittedError, EmptyEpisodeError, FrameRejected, append_sidecar_once, sidecar_indices,
                                    writer_registry)
from realstack.core.errors import ContractError
from realstack.core.units import m2mm, rad2deg

MOTORS_16 = [
    "right_j1", "right_j2", "right_j3", "right_j4",
    "right_j5", "right_j6", "right_j7", "right_gripper",
    "left_j1", "left_j2", "left_j3", "left_j4",
    "left_j5", "left_j6", "left_j7", "left_gripper",
]

SIDECAR = "meta/realstack_episodes.jsonl"

_DS_CLS = None


def _dataset_cls():
    """lazy: LeRobotDataset 子类, encode_episode_videos 显式传编码参数 (不看全局默认/patch)。"""
    global _DS_CLS
    if _DS_CLS is not None:
        return _DS_CLS
    import av
    from lerobot.common.datasets import video_utils
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    class _PinnedCodecDataset(LeRobotDataset):
        def encode_episode_videos(self, episode_index: int) -> dict:
            # = LeRobotDataset.encode_episode_videos (lerobot 0.1.0), 编码参数改显式; 且不跳过已存在 mp4
            # (上游跳过 → save 半途失败后的陈旧视频会被下一条 episode 复用), 总是 overwrite 重编码。
            video_paths = {}
            for key in self.meta.video_keys:
                video_path = self.root / self.meta.get_video_file_path(episode_index, key)
                video_paths[key] = str(video_path)
                img_dir = self._get_image_file_path(
                    episode_index=episode_index, image_key=key, frame_index=0).parent
                video_utils.encode_video_frames(
                    imgs_dir=img_dir, video_path=video_path, fps=self.fps,
                    vcodec=LeRobotWriter.VCODEC, pix_fmt=LeRobotWriter.PIX_FMT, g=LeRobotWriter.G,
                    crf=LeRobotWriter.CRF, fast_decode=LeRobotWriter.FAST_DECODE,
                    log_level=av.logging.ERROR, overwrite=True)
            return video_paths

    _DS_CLS = _PinnedCodecDataset
    return _DS_CLS


@writer_registry.register("lerobot16")
class LeRobotWriter:
    """直接写 LeRobotDataset (mp4 + parquet)。"""

    # = 旧 _patch_codec_to_libx264(crf=23) 的有效参数 (pyav "h264" 编码器 = libx264)
    VCODEC = "h264"
    PIX_FMT = "yuv420p"
    G = None
    CRF = 23
    FAST_DECODE = 0
    IMAGE_WRITER_THREADS = 4

    def __init__(self, dataset_dir: Path, task: str, fps: int = 30, cam_h: int = 480, cam_w: int = 640):
        self.dataset_dir = Path(dataset_dir)
        self.task = task
        self.fps = int(fps)
        self.cam_h = cam_h
        self.cam_w = cam_w
        self.repo_id = f"local/{self.dataset_dir.name}"
        img = {"dtype": "video", "shape": (cam_h, cam_w, 3), "names": ["height", "width", "channels"]}
        self.features = {
            "observation.state": {"dtype": "float32", "shape": (16,), "names": MOTORS_16},
            "action": {"dtype": "float32", "shape": (16,), "names": MOTORS_16},
            "observation.images.cam_wrist": dict(img),
            "observation.images.cam_high": dict(img),
        }
        self._meta: dict = {}
        self._warnings: list[str] = []
        self.ds = None
        self._init_dataset()

    # ---- dataset bring-up (= 旧 _init_dataset) ----
    def _init_dataset(self):
        cls = _dataset_cls()
        info_json = self.dataset_dir / "meta" / "info.json"
        if info_json.exists() and self._read_total_episodes(info_json) > 0:
            print(f"[LeRobotWriter] resume existing dataset at {self.dataset_dir}")
            self.ds = cls(repo_id=self.repo_id, root=self.dataset_dir)
            existing = self.ds.features.get("observation.state")
            if existing is not None and tuple(existing["shape"]) != (16,):
                raise RuntimeError(
                    f"现有 dataset 的 observation.state shape={tuple(existing['shape'])} != (16,);"
                    f"换个空目录或删掉 {self.dataset_dir}")
            self.ds.episode_buffer = self.ds.create_episode_buffer()
            self._purge_uncommitted(self.next_idx)      # 上次进程 save 半途崩溃留下的残渣
            # resume 构造器不启 image_writer → 手动启 (否则同步 PIL.save ~78ms/帧)
            self.ds.start_image_writer(num_processes=0, num_threads=self.IMAGE_WRITER_THREADS)
        else:
            if info_json.exists():
                print(f"[LeRobotWriter] dataset_dir 已存在但 0 episode, 清空后重建: {self.dataset_dir}")
                try:
                    shutil.rmtree(self.dataset_dir)
                except OSError as e:
                    raise RuntimeError(
                        f"无法清理已有空 dataset 目录 {self.dataset_dir}: {e!r}; 请手动删除该目录后重试") from e
            else:
                print(f"[LeRobotWriter] create new dataset at {self.dataset_dir}")
                self.dataset_dir.mkdir(parents=True, exist_ok=True)
                try:
                    self.dataset_dir.rmdir()      # create 要求目录不存在; 仅空目录可删
                except OSError:
                    pass
            self.ds = cls.create(
                repo_id=self.repo_id, fps=self.fps, root=self.dataset_dir, features=self.features,
                use_videos=True, image_writer_threads=self.IMAGE_WRITER_THREADS)

    @staticmethod
    def _read_total_episodes(info_json: Path) -> int:
        try:
            with open(info_json, encoding="utf-8") as f:
                return int(json.load(f).get("total_episodes", 0))
        except Exception as e:
            print(f"[LeRobotWriter._read_total_episodes warn] {e!r}, 当作 0 处理")
            return 0

    @property
    def next_idx(self) -> int:
        return int(self.ds.meta.total_episodes) if self.ds is not None else 0

    def _purge_uncommitted(self, ep_idx: int) -> None:
        """删掉未提交 episode (ep_idx 必须 == total_episodes) 的 mp4 / png 目录 / parquet; 已提交的绝不碰。"""
        if self.ds is None or ep_idx != int(self.ds.meta.total_episodes):
            return
        meta = self.ds.meta
        for key in meta.video_keys:
            p = self.dataset_dir / meta.get_video_file_path(ep_idx, key)
            if p.is_file():
                p.unlink()
        for key in meta.camera_keys:
            d = self.ds._get_image_file_path(episode_index=ep_idx, image_key=key, frame_index=0).parent
            if d.is_dir():
                shutil.rmtree(d)
        pq = self.dataset_dir / meta.get_data_file_path(ep_index=ep_idx)
        if pq.is_file():
            pq.unlink()

    def _buffer_size(self) -> int:
        buf = self.ds.episode_buffer if self.ds is not None else None
        return int(buf.get("size", 0)) if buf else 0

    # ---- EpisodeWriter ----
    def begin(self, meta: dict) -> None:
        if self._buffer_size() > 0:
            raise ContractError("LeRobotWriter.begin: 上一条 episode 还有未保存/未丢弃的帧")
        if self.next_idx in sidecar_indices(self.dataset_dir / SIDECAR):
            # 与 agilex 同款守卫: info.json 未记上但侧车已有该 index (meta 写盘半途失败后重启) →
            # 新 episode 会被侧车幂等追加静默跳过并继承旧 outcome = 标签污染。拒绝, 需人工核对。
            raise ContractError(f"LeRobotWriter.begin: 侧车已登记 episode {self.next_idx} 但数据集未提交该 index, "
                                "疑似上次保存半途失败, 请人工核对 meta/ 后再采")
        self._meta = dict(meta or {})

    @staticmethod
    def to_16(frame: CollectFrame) -> tuple[np.ndarray, np.ndarray]:
        """SI CollectFrame → (state16, action16) float32, deg/mm (= 旧 _RecordThread 组帧)。"""
        if frame.leader.gripper is None:
            raise FrameRejected(REASON_LEADER_GRIPPER_MISSING, "action[7] 无来源")
        fg = frame.follower.gripper if frame.follower.gripper is not None else frame.leader.gripper
        qpos = np.zeros(16, dtype=np.float32)
        qpos[0:7] = rad2deg(frame.follower.q)
        qpos[7] = float(m2mm(fg))
        action = np.zeros(16, dtype=np.float32)
        action[0:7] = rad2deg(frame.leader.q)
        action[7] = float(m2mm(frame.leader.gripper))
        return qpos, action

    def add(self, frame: CollectFrame) -> None:
        if frame.high_rgb is None or frame.wrist_rgb is None:
            raise FrameRejected(REASON_IMAGE_MISSING, "lerobot16 两路图像都必须有")
        qpos, action = self.to_16(frame)
        self.ds.add_frame({
            "task": self.task,
            "observation.state": qpos,
            "action": action,
            "observation.images.cam_wrist": frame.wrist_rgb,
            "observation.images.cam_high": frame.high_rgb,
        })

    def end(self, outcome: str, extra: dict | None = None) -> Path:
        """= 旧 save(): encode mp4 + 写 parquet, 返回该 episode 的 parquet 路径。
        extra (T4 追加, 可选): 并入侧车该行的 meta (同名键覆盖 begin meta), 如 recorder 的 skip_counts。
        空 episode → 自动 discard 后抛 EmptyEpisodeError。
        save_episode 失败 (T4 fix):
          * 未提交 (meta.total_episodes 仍 == ep_idx): 恢复 save 前的 episode_buffer 深拷贝 (上游 save_episode 会就地
            pop size/task、改 episode_index、stack 列表) 与 hf_dataset 引用 (_save_episode_table 会 concat 进去),
            只删本 index 的半成品 mp4 / parquet, **保留 images/ png 与 begin meta**, re-raise → 可重试 end()。
          * 已提交 (total_episodes > ep_idx, 如提交后的 timestamps/文件数检查失败): 当作已保存 —— 重置 buffer,
            记 warning (pop_warnings()), 照常写侧车并返回路径。
        侧车按 episode_index 幂等追加, 失败重试一次; 仍失败 → CommittedError(path) (episode 已保存)。"""
        n = self._buffer_size()
        if n == 0:
            self.discard()
            raise EmptyEpisodeError("empty episode buffer")
        ep_idx = self.next_idx
        t0 = time.monotonic()
        buf_snapshot = copy.deepcopy(self.ds.episode_buffer)
        hf_snapshot = self.ds.hf_dataset
        try:
            self.ds.save_episode()
        except Exception as e:
            self._dump_save_crash(ep_idx, e)
            if int(self.ds.meta.total_episodes) == ep_idx:       # 未提交: 恢复, 可重试
                self.ds.episode_buffer = buf_snapshot
                self.ds.hf_dataset = hf_snapshot
                try:
                    self._purge_partial_outputs(ep_idx)
                except Exception as e3:
                    print(f"[LeRobotWriter.end] 清理半成品 mp4/parquet 失败: {e3!r}", flush=True)
                raise
            # 已提交: 提交后的检查/清理失败 → 数据已在盘上, 当作已保存
            msg = f"ep{ep_idx:06d} 已提交, 但 save_episode 提交后一步失败: {e!r}"
            print(f"[LeRobotWriter.end WARN] {msg}", file=sys.stderr, flush=True)
            self._warnings.append(msg)
            try:
                self.ds.episode_buffer = self.ds.create_episode_buffer()
            except Exception as e2:
                print(f"[LeRobotWriter.end] 重建 episode_buffer 失败: {e2!r}", flush=True)
            for key in self.ds.meta.camera_keys:      # 上游成功路径会删 images/; 这里尽力删本 episode 的 png
                d = self.ds._get_image_file_path(episode_index=ep_idx, image_key=key, frame_index=0).parent
                shutil.rmtree(d, ignore_errors=True)
        parquet_path = self.dataset_dir / self.ds.meta.get_data_file_path(ep_index=ep_idx)
        rec = {"episode_index": ep_idx, "outcome": outcome, "num_frames": n,
               "meta": {**self._meta, **(extra or {})}}
        self._meta = {}
        try:
            self._append_sidecar(rec)
        except Exception as e:
            raise CommittedError(parquet_path, repr(e)) from e
        print(f"[LeRobotWriter] save_episode took {time.monotonic() - t0:.2f}s -> ep{ep_idx:06d}")
        return parquet_path

    def pop_warnings(self) -> list[str]:
        """(T4) 取走并清空 end() 积累的警告 (如"已提交但提交后检查失败"), recorder 转成事件。"""
        w, self._warnings = self._warnings, []
        return w

    def _append_sidecar(self, rec: dict) -> None:
        append_sidecar_once(self.dataset_dir / SIDECAR, rec, retries=1)

    def _purge_partial_outputs(self, ep_idx: int) -> None:
        """未提交 episode 的半成品 mp4 / parquet (不碰 images/ png, 重试要用)。已提交的绝不碰。"""
        if self.ds is None or ep_idx != int(self.ds.meta.total_episodes):
            return
        meta = self.ds.meta
        for key in meta.video_keys:
            p = self.dataset_dir / meta.get_video_file_path(ep_idx, key)
            if p.is_file():
                p.unlink()
        pq = self.dataset_dir / meta.get_data_file_path(ep_index=ep_idx)
        if pq.is_file():
            pq.unlink()

    def _dump_save_crash(self, ep_idx: int, exc: BaseException):
        msg = (f"\n===== [LeRobotWriter.end CRASH ep{ep_idx:06d}] {datetime.now().isoformat()} =====\n"
               f"dataset_dir: {self.dataset_dir}\nexception: {type(exc).__name__}: {exc}\n"
               f"{traceback.format_exc()}===== end crash =====\n")
        print(msg, file=sys.stderr, flush=True)
        try:
            crash_log = self.dataset_dir / "crash.log"
            crash_log.parent.mkdir(parents=True, exist_ok=True)
            with open(crash_log, "a", encoding="utf-8") as f:
                f.write(msg)
        except Exception as e:
            print(f"[LeRobotWriter._dump_save_crash] 写 crash.log 失败: {e!r}", flush=True)

    def discard(self) -> None:
        """丢弃当前 episode buffer (png 临时目录 rmtree), = 旧 discard。"""
        if self.ds is None:
            return
        try:
            self.ds._wait_image_writer()
        except Exception:
            pass
        try:
            self.ds.clear_episode_buffer()
        except OSError as e:
            print(f"[LeRobotWriter.discard warn] clear_episode_buffer rmtree race: {e!r}; resetting buffer only")
            self.ds.episode_buffer = self.ds.create_episode_buffer()
        self._purge_uncommitted(self.next_idx)
        self._meta = {}

    def finalize(self) -> dict:
        """= 旧 finalize_stats: 聚合 episodes_stats → meta/stats.json; 返回 {episodes, stats_path, wrote}。"""
        from lerobot.common.datasets.compute_stats import aggregate_stats
        from lerobot.common.datasets.utils import STATS_PATH, write_stats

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
        self.ds.meta.stats = aggregated
        write_stats(aggregated, self.dataset_dir)
        return {"episodes": n_ep, "stats_path": str(stats_path), "wrote": True}

    def close(self) -> None:
        """停 image writer 线程 (不删任何数据); 之后可用新实例在同目录 resume。"""
        if self.ds is not None:
            try:
                self.ds._wait_image_writer()
            finally:
                self.ds.stop_image_writer()

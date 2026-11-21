"""采集写盘接口 (仅协议, 实现在 Plan 3)。

对标: LeRobot LeRobotDataset (start episode / add_frame / save_episode) + AgileX 官方 raw 格式写盘。
差异: 只定义 begin/add/end 三段式协议; end 返回 episode 落盘路径。
      Plan 3 T3 追加: discard / finalize, 统一单帧输入 CollectFrame (SI 单位), writer_registry。
      Plan 3 T4 追加: end(outcome, extra=None); CommittedError (已提交但侧车失败); 幂等侧车追加 append_sidecar_once。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol

import numpy as np

from realstack.core.errors import ContractError
from realstack.core.registry import Registry
from realstack.core.types import ArmState


class EpisodeWriter(Protocol):
    def begin(self, meta: dict) -> None: ...

    def add(self, tick_data: "CollectFrame") -> None: ...

    def end(self, outcome: str, extra: dict | None = None) -> Path: ...  # extra: T4 追加, 并入 episode meta

    def discard(self) -> None: ...

    def finalize(self) -> dict: ...


writer_registry = Registry("episode_writer")


class EmptyEpisodeError(ContractError):
    """end() 时 episode 一帧没写。抛出前写盘器已自动 discard 该 episode, 可立刻 begin() 复用。"""


class CommittedError(ContractError):
    """end(): episode **已提交落盘** (数据完整可用), 但收尾一步 (侧车行) 失败。.path = 已保存 episode 的路径。
    调用方须当作"已保存"处置 (提示"已保存但侧车写失败"), 不得提示丢失 / 重录。"""

    def __init__(self, path, detail: str = ""):
        self.path = Path(path)
        super().__init__(f"episode 已保存 ({self.path}) 但侧车写失败: {detail}")


def append_sidecar_once(path: Path, rec: dict, retries: int = 1) -> bool:
    """侧车 jsonl 按 episode_index 幂等追加 (已有该 index 的行 → 不再写, 返回 False), flush + fsync;
    失败重试 retries 次后抛最后一次的异常。文件末尾缺换行 (上次写到一半) 先补换行。"""
    path = Path(path)
    idx = int(rec["episode_index"])
    last: Exception | None = None
    for _ in range(1 + max(0, int(retries))):
        try:
            if idx in sidecar_indices(path):
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            needs_nl = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
            with open(path, "a", encoding="utf-8") as f:
                if needs_nl:
                    f.write("\n")
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
            return True
        except Exception as e:   # noqa: PERF203
            last = e
    raise last


def sidecar_indices(path: Path) -> set[int]:
    """侧车 jsonl 里登记过的 episode_index; 坏行跳过。"""
    path = Path(path)
    out: set[int] = set()
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.add(int(json.loads(line)["episode_index"]))
        except Exception:
            continue
    return out


class FrameRejected(ContractError):
    """add() 拒收这一帧 (什么都没写, episode 保持打开)。reason 供 T4 映射成跳过原因。"""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


REASON_LEADER_GRIPPER_MISSING = "leader_gripper_missing"
REASON_IMAGE_MISSING = "image_missing"

STAMP_KEYS = ("master", "puppet", "cam_high", "cam_wrist")
DEPTH_STAMP_KEYS = ("cam_high_depth", "cam_wrist_depth")   # 2026-11-11 加: 深度自己的采集时刻 (默认不出现)


def _check_depth(name: str, a) -> None:
    if a is None:
        return
    if not isinstance(a, np.ndarray) or a.dtype != np.uint16 or a.ndim != 2:
        raise ContractError(f"CollectFrame.{name}: expected (H,W) uint16 mm, got "
                            f"{getattr(a, 'shape', type(a))} {getattr(a, 'dtype', '')}")


def _check_rgb(name: str, a) -> None:
    if a is None:
        return
    if not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ContractError(f"CollectFrame.{name}: expected (H,W,3) uint8 RGB, got "
                            f"{getattr(a, 'shape', type(a))} {getattr(a, 'dtype', '')}")


@dataclass(frozen=True)
class CollectFrame:
    """一拍采集输入 (SI: 关节 rad, 夹爪 m; 图像 RGB uint8, 不拷贝)。

    follower = 从臂实测 (state 来源), leader = 主臂 (action 来源)。
    stamps: 可选的各路独立采集时间戳 {master, puppet, cam_high, cam_wrist} (= 旧 record_b_raw 各路 ts);
            缺省或缺某键时该路用 t。只有 agilex_raw8 用它 (文件名 + 去重); lerobot16 的 timestamp 由
            frame_index/fps 生成 (与旧 LeRobotRecorder 一致), 不看 t。
    图像 None 只被 agilex_raw8 接受 (= 旧 write_cam 跳过 None); lerobot16 拒收。
    high_depth / wrist_depth (2026-11-11 加, 默认 None = 旧行为): 对齐到该相机彩色的 (H,W) uint16 mm, 只在
    hardware.depth 开且写盘器声明 depth_cams 时由 EpisodeRecorder 填; 时刻在 stamps["cam_high_depth"/...]
    (深度帧率 < 彩色: 是"当时最新的深度", 不是与这张彩色同时刻; 写盘器按深度自己的时刻去重落盘)。
    """
    t: float
    follower: ArmState
    leader: ArmState
    high_rgb: np.ndarray | None
    wrist_rgb: np.ndarray | None
    stamps: Mapping[str, float] | None = None
    high_depth: np.ndarray | None = None
    wrist_depth: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.follower, ArmState) or not isinstance(self.leader, ArmState):
            raise ContractError("CollectFrame.follower/leader must be ArmState")
        if not np.isfinite(self.t):
            raise ContractError(f"CollectFrame.t non-finite: {self.t}")
        _check_rgb("high_rgb", self.high_rgb)
        _check_rgb("wrist_rgb", self.wrist_rgb)
        _check_depth("high_depth", self.high_depth)
        _check_depth("wrist_depth", self.wrist_depth)
        if self.stamps is not None:
            bad = set(self.stamps) - set(STAMP_KEYS) - set(DEPTH_STAMP_KEYS)
            if bad:
                raise ContractError(f"CollectFrame.stamps: unknown keys {sorted(bad)}, known "
                                    f"{STAMP_KEYS + DEPTH_STAMP_KEYS}")

    def stamp(self, key: str) -> float:
        if self.stamps is not None and key in self.stamps:
            return float(self.stamps[key])
        return float(self.t)

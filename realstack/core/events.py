"""事件、逐拍记录与日志/渲染/干预的协议 (loop 只依赖这些协议)。

对标: openpi_client runtime.Subscriber (on_episode_start/step 观察者) + LeRobot record_loop 的 dataset/rerun 解耦;
      干预协议对标 HG-DAgger 的 human-gated 接管信号。
差异: 协议集中在 core, 使 policy/loop 不依赖 eval/flywheel 实现 (spec 4 依赖规则, rulings R1/R2)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class LoopEvent:
    tick: int
    t: float
    kind: str
    data: dict


class EventSink(Protocol):
    def emit(self, ev: LoopEvent) -> None: ...


class ListSink:
    """测试用: 记录所有事件。"""

    def __init__(self):
        self.events: list[LoopEvent] = []

    def emit(self, ev: LoopEvent) -> None:
        self.events.append(ev)


@dataclass
class TickRecord:
    tick: int
    t: float
    state_q: np.ndarray
    state_grip: float | None
    model_action: np.ndarray | None
    target_q: np.ndarray
    target_grip: float | None
    safe_q: np.ndarray
    safe_grip: float | None
    source: str
    chunk_id: int
    chunk_index: int
    infer_ms: float
    loop_dt: float
    safety_mode: str
    safety_changes: list[str]
    # 每流估计采集时刻 (Clock 单调秒): "arm" / "cam_<name>"; 与相机帧 seq ("cam_<name>"); 旧调用点不给 = 空
    stamps: dict[str, float] = field(default_factory=dict)
    seqs: dict[str, int] = field(default_factory=dict)
    # Plan 3 T6: 额外逐拍列 (RunRecord 写成 extra_<k>; 标量 -> (T,), 数组 -> (T, n)); 有主臂时 leader_q / leader_grip。
    # 旧调用点不给 = 空 -> telemetry 不多任何列
    extra: dict = field(default_factory=dict)


class TickLogger(EventSink, Protocol):
    def add_frame(self, high_rgb: np.ndarray, wrist_rgb: np.ndarray) -> None: ...

    def log_tick(self, rec: TickRecord) -> None: ...

    def close(self, status: str, error: str | None = None, extra: dict | None = None) -> None:
        """extra: 额外写进运行元数据的字段 (如 final_safety_mode / worst_safety_mode)。"""
        ...


class Renderer(Protocol):
    def render(self, snap: Any, rec: TickRecord) -> None: ...


@dataclass
class InterventionEvent:
    t: float
    key: str
    action: str
    data: dict = field(default_factory=dict)


class InterventionSource(Protocol):
    def poll(self) -> list[InterventionEvent]: ...


class NullInterventionSource:
    def poll(self) -> list[InterventionEvent]:
        return []

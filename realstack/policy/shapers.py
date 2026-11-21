"""动作修饰器 (ActionShaper) 接口 + 注册表; 本计划不注册任何实现。

对标: openpi transforms 的输出侧变换链 / LeRobot processor pipeline (逐步变换 action)。
差异: 只定义协议; latch / force-close / gripper-tail / 干预 bias 在 Plan 2 移入 (旧代码散在 SafetyFilter 与 client_b 主循环里)。
"""
from __future__ import annotations

from typing import Protocol

from realstack.core.registry import Registry
from realstack.core.types import TargetSample
from realstack.perception.hub import SensorSnapshot

shaper_registry = Registry("shaper")


class ActionShaper(Protocol):
    def reset(self) -> None: ...

    def apply(self, sample: TargetSample, snap: SensorSnapshot) -> TargetSample: ...

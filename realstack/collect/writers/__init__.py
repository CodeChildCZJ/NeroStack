"""realstack.collect.writers: 采集写盘器实现; 导入即注册 "lerobot16" / "agilex_raw8"。

对标: LeRobot / AgileX 官方采集写盘。
差异: 两个模块都只在实例化/写盘时才 import lerobot / cv2, 无这些依赖时 realstack 仍可导入。
"""
from realstack.collect.writers import agilex_raw, lerobot  # noqa: F401

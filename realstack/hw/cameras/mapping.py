"""相机名 -> 设备 index 解析。

对标: LeRobot cameras/opencv 的 index_or_path 配置 + 旧 nero_data/cam_mapping.json (cam_high/cam_wrist)。
差异: 显式 CameraCfg.index 优先于映射文件; 两者都没有 -> ConfigError (启动期硬失败, 不猜 index)。
"""
from __future__ import annotations

from realstack.config.calib import load_cam_mapping
from realstack.config.schema import HardwareCfg
from realstack.core.errors import ConfigError


def resolve_camera_indices(cfg: HardwareCfg) -> dict[str, int]:
    raw: dict[str, int] | None = None
    out: dict[str, int] = {}
    for cc in cfg.cameras:
        if cc.index is not None:
            out[cc.name] = int(cc.index)
            continue
        if raw is None:
            if cfg.cam_mapping_file is None:
                raise ConfigError(f"相机 '{cc.name}' 未给 index 且无 cam_mapping_file")
            raw = load_cam_mapping(cfg.cam_mapping_file)
        key = f"cam_{cc.name}"
        if key not in raw:
            raise ConfigError(f"相机映射文件缺少 '{key}' (相机 '{cc.name}'), 有: {sorted(raw)}")
        out[cc.name] = raw[key]
    return out

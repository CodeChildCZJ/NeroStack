"""相机名 -> 设备 index 解析（支持按 Orbbec 硬件序列号 / device_id 自适应找相机）。

对标: LeRobot cameras/opencv 的 index_or_path 配置 + 旧 nero_data/cam_mapping.json (cam_high/cam_wrist)。
差异:
  * 显式 CameraCfg.index 优先于映射文件; 两者都没有 -> ConfigError (启动期硬失败, 不猜 index)。
  * cam_mapping.json 若记录了 serials / device_ids, 或调用方传 adaptive=True (真机 OpenCVCamera 打开时),
    会自动按硬件序列号找回对应 Orbbec 相机，跳过笔记本自带摄像头 (Integrated Camera)。
"""
from __future__ import annotations

import logging
from typing import Iterable, Optional

from realstack.config.calib import load_cam_mapping_full
from realstack.config.schema import HardwareCfg
from realstack.core.errors import ConfigError

log = logging.getLogger(__name__)


def resolve_camera_indices(
    cfg: HardwareCfg,
    *,
    adaptive: Optional[bool] = None,
    devices: Optional[Iterable] = None,
) -> dict[str, int]:
    raw_idx: dict[str, int] | None = None
    raw_ser: dict[str, str] = {}
    raw_did: dict[str, str] = {}
    out: dict[str, int] = {}
    from_file_roles: list[str] = []

    for cc in cfg.cameras:
        if cc.index is not None:
            out[cc.name] = int(cc.index)
            continue
        if raw_idx is None:
            if cfg.cam_mapping_file is None:
                raise ConfigError(f"相机 '{cc.name}' 未给 index 且无 cam_mapping_file")
            raw_idx, raw_ser, raw_did = load_cam_mapping_full(cfg.cam_mapping_file)
        key = f"cam_{cc.name}"
        if key not in raw_idx:
            raise ConfigError(f"相机映射文件缺少 '{key}' (相机 '{cc.name}'), 有: {sorted(raw_idx)}")
        out[cc.name] = raw_idx[key]
        from_file_roles.append(cc.name)

    # adaptive=True (真机打开相机时) 或映射文件显式记录了 serials/device_ids 时启用自适应
    use_adaptive = bool(adaptive) if adaptive is not None else bool(raw_ser or raw_did or devices is not None)
    if use_adaptive and from_file_roles:
        from realstack.hw.cameras.device_info import resolve_adaptive_indices
        adapted, notes = resolve_adaptive_indices(
            from_file_roles,
            saved_indices=raw_idx,
            saved_serials=raw_ser,
            saved_device_ids=raw_did,
            devices=devices,
        )
        for r, idx in adapted.items():
            out[r] = idx
        for n in notes:
            log.info("[cam-auto] %s", n)
    return out

"""枚举本机视频输入设备名称 / USB 序列号，并自适应解析两台 Orbbec 相机编号。

设计目标:
  1. Windows 下通过 QtMultimedia 拿到 OpenCV 同序的视频设备列表 + 友好名 + device_id;
     再通过 cfgmgr32.dll (零依赖, <1ms) 查父级 USB Composite Device 的硬件序列号 (如 CH2SA33006E)。
  2. cam_mapping.json 在保留 cam_high / cam_wrist 整数编号的同时, 可选保存 serials / device_ids:
     换 USB 口、重启、笔记本自带摄像头 (Integrated Camera) 抢占 index=0 时,
     优先按序列号/device_id 自适应找回对应物理相机, 否则自动跳过内置摄像头绑定两台 Orbbec。
"""
from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Iterable, Optional


_BUILTIN_KEYWORDS = (
    "integrated camera",
    "integrated webcam",
    "hd webcam",
    "usb2.0 hd uvc webcam",
    "usb2.0 uvc hd webcam",
    "lenovo easycamera",
    "hp wide vision",
    "hp truevision",
    "surface camera",
    "facetime",
    "front camera",
    "ir camera",
    "bisoncam",
    "chicony",
    "laptop",
)

_ORBBEC_KEYWORDS = (
    "orbbec",
    "dabai",
    "astra",
    "femto",
)


@dataclass(frozen=True)
class VideoDeviceInfo:
    index: int
    name: str
    device_id: str = ""
    serial: str = ""
    is_builtin: bool = False
    is_orbbec: bool = False


def is_orbbec_camera(name: str, device_id: str = "") -> bool:
    low = f"{name} {device_id}".lower()
    if "vid_2bc5" in low:
        return True
    return any(k in low for k in _ORBBEC_KEYWORDS)


def is_builtin_webcam(name: str, device_id: str = "") -> bool:
    if is_orbbec_camera(name, device_id):
        return False
    low = f"{name} {device_id}".lower()
    if "realsense" in low or "intel(r) realsense" in low:
        return False
    return any(k in low for k in _BUILTIN_KEYWORDS)


def _win_parent_usb_serial(device_id: str) -> str:
    """从 Windows DirectShow/MM device_id 经 cfgmgr32 查父 USB Composite 的序列号 (如 CH2SA33006E)。"""
    if sys.platform != "win32" or not device_id:
        return ""
    try:
        body = device_id[4:] if device_id.startswith("\\\\?\\") else device_id
        parts = body.split("#")
        if len(parts) < 3:
            return ""
        inst = "\\".join(parts[:3])
        cfg = ctypes.windll.cfgmgr32
        devinst = ctypes.c_uint32(0)
        if cfg.CM_Locate_DevNodeW(ctypes.byref(devinst), inst, 0) != 0:
            return ""
        parent = ctypes.c_uint32(0)
        if cfg.CM_Get_Parent(ctypes.byref(parent), devinst, 0) != 0:
            return ""
        buf = ctypes.create_unicode_buffer(512)
        if cfg.CM_Get_Device_IDW(parent, buf, 512, 0) != 0:
            return ""
        p_parts = buf.value.split("\\")
        if len(p_parts) >= 3 and "&" not in p_parts[-1]:
            return p_parts[-1].strip()
    except Exception:
        return ""
    return ""


def list_video_devices() -> list[VideoDeviceInfo]:
    """枚举当前系统视频输入设备 (按系统索引 0, 1, 2...)。无 PyQt6 / 无头环境返回 []。"""
    try:
        from PyQt6.QtCore import QCoreApplication
        from PyQt6.QtMultimedia import QMediaDevices

        created = False
        app = QCoreApplication.instance()
        if app is None:
            app = QCoreApplication([])
            created = True
        devs = QMediaDevices.videoInputs()
        out: list[VideoDeviceInfo] = []
        for idx, dev in enumerate(devs):
            name = str(dev.description() or "").strip()
            dev_id = bytes(dev.id()).decode("utf-8", errors="replace").strip()
            serial = _win_parent_usb_serial(dev_id)
            out.append(VideoDeviceInfo(
                index=idx,
                name=name,
                device_id=dev_id,
                serial=serial,
                is_builtin=is_builtin_webcam(name, dev_id),
                is_orbbec=is_orbbec_camera(name, dev_id),
            ))
        if created:
            del app
        return out
    except Exception:
        return []


def resolve_adaptive_indices(
    roles: Iterable[str],
    *,
    saved_indices: Optional[dict[str, int]] = None,
    saved_serials: Optional[dict[str, str]] = None,
    saved_device_ids: Optional[dict[str, str]] = None,
    devices: Optional[Iterable[VideoDeviceInfo]] = None,
) -> tuple[dict[str, int], list[str]]:
    """按硬件序列号 / device_id / Orbbec 自动跳过内置摄像头，自适应解析各角色当前 OpenCV index。

    参数 roles 例: ("high", "wrist")。
    saved_* 的键同时兼容 "high" 和 "cam_high"。
    返回 (resolved_indices_by_role, info_notes)。
    """
    role_list = [r[4:] if r.startswith("cam_") else r for r in roles]
    devs = list(list_video_devices() if devices is None else devices)
    idx_map = dict(saved_indices or {})
    ser_map = dict(saved_serials or {})
    did_map = dict(saved_device_ids or {})

    def _get(m: dict, role: str):
        if role in m:
            return m[role]
        return m.get(f"cam_{role}")

    if not devs:
        # 无系统设备表 (Linux 无头 / 测试环境): 保持原整数映射
        out = {}
        for r in role_list:
            v = _get(idx_map, r)
            if v is not None:
                out[r] = int(v)
        return out, []

    by_idx = {d.index: d for d in devs}
    by_serial = {d.serial.upper(): d for d in devs if d.serial and not d.is_builtin}
    by_did = {d.device_id.lower(): d for d in devs if d.device_id and not d.is_builtin}
    orbbecs = sorted((d for d in devs if d.is_orbbec), key=lambda d: (d.serial or "", d.index))

    resolved: dict[str, int] = {}
    used: set[int] = set()
    notes: list[str] = []

    # 1. 优先按已保存的硬件序列号或 device_id 精确找回物理相机 (换口/重启不漂移)
    for r in role_list:
        s = _get(ser_map, r)
        if s and str(s).upper() in by_serial:
            d = by_serial[str(s).upper()]
            if d.index not in used:
                resolved[r] = d.index
                used.add(d.index)
                old_i = _get(idx_map, r)
                if old_i is not None and int(old_i) != d.index:
                    notes.append(f"{r}: 按序列号 {d.serial} 自适应 index {old_i} → {d.index}")
                continue
        did = _get(did_map, r)
        if did and str(did).lower() in by_did:
            d = by_did[str(did).lower()]
            if d.index not in used:
                resolved[r] = d.index
                used.add(d.index)
                old_i = _get(idx_map, r)
                if old_i is not None and int(old_i) != d.index:
                    notes.append(f"{r}: 按设备 ID 自适应 index {old_i} → {d.index}")

    # 2. 其余角色: 若保存的 index 指向在线非内置外接相机且未冲突，保留原 index
    for r in role_list:
        if r in resolved:
            continue
        old_i = _get(idx_map, r)
        if old_i is not None:
            d = by_idx.get(int(old_i))
            if d is not None and not d.is_builtin and d.index not in used:
                resolved[r] = d.index
                used.add(d.index)

    # 3. 仍未匹配 (例如原 index 落到笔记本内置摄像头或越界): 从剩余在线 Orbbec 自动分配
    free_orbbecs = [d for d in orbbecs if d.index not in used]
    for r in role_list:
        if r in resolved:
            continue
        if free_orbbecs:
            d = free_orbbecs.pop(0)
            old_i = _get(idx_map, r)
            resolved[r] = d.index
            used.add(d.index)
            sn_tag = f" (SN={d.serial})" if d.serial else ""
            if old_i is not None:
                notes.append(f"{r}: 跳过原 index={old_i}，自动匹配 Orbbec index={d.index}{sn_tag}")
            else:
                notes.append(f"{r}: 自动匹配 Orbbec index={d.index}{sn_tag}")
        else:
            # 没有可用 Orbbec 了: 退回旧 index 交由外层防呆提醒
            old_i = _get(idx_map, r)
            if old_i is not None:
                resolved[r] = int(old_i)

    return resolved, notes


def check_camera_mapping_safety(
    high_idx: int,
    wrist_idx: int,
    devices: Optional[Iterable[VideoDeviceInfo]] = None,
) -> list[str]:
    """检查当前映射的 high_idx / wrist_idx 是否误指向笔记本自带摄像头。"""
    devs = list(list_video_devices() if devices is None else devices)
    if not devs:
        return []
    by_idx = {d.index: d for d in devs}
    orbbecs = [d for d in devs if d.is_orbbec]
    warnings: list[str] = []

    for role, idx in (("固定高位相机 cam_high", int(high_idx)), ("腕部相机 cam_wrist", int(wrist_idx))):
        dev = by_idx.get(idx)
        if dev is not None and dev.is_builtin:
            warnings.append(f"{role} (index={idx}) 当前指向笔记本自带摄像头「{dev.name}」！")

    if warnings:
        dev_summary = "\n".join(
            f"  • index={d.index}: {d.name}"
            + (f"  [Orbbec, SN={d.serial}]" if (d.is_orbbec and d.serial)
               else ("  [Orbbec]" if d.is_orbbec else ("  [笔记本内置]" if d.is_builtin else "")))
            for d in devs
        )
        warnings.append(f"当前系统识别到的摄像头 ({len(orbbecs)} 台 Orbbec):\n{dev_summary}")
        if len(orbbecs) < 2:
            warnings.append(
                f"提示: 系统目前只识别到 {len(orbbecs)} 台 Orbbec，另一台可能 USB 线没插通或接口接触不良；"
                "请重插另一台 Orbbec 的 USB 线（换一个 USB 口再试）。"
            )
        else:
            idxs = [d.index for d in orbbecs[:2]]
            warnings.append(
                f"提示: 两台 Orbbec 当前在 index={idxs[0]} 和 {idxs[1]}，"
                "请到「工具 → 相机标定」重新指定 W/H，或运行 `realstack cam-map --auto-orbbec`。"
            )
    return warnings

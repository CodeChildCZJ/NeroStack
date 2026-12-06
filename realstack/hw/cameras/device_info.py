"""枚举本机视频输入设备名称并识别笔记本自带摄像头 vs Orbbec 外接相机。

用途:
  * Windows 下 OpenCV 按数字 index 打开相机, 一旦有一台 Orbbec 没插稳或插拔顺序变化,
    index=0 往往会变成笔记本自带的 `Integrated Camera`, 静默把人像当成固定视角 (`cam_high`)。
  * 本模块通过 QtMultimedia (若可用) 拿到系统实际设备顺序、友好名称与 USB VID/PID,
    供 `realstack cam-map` 和 `nero_data_ui` 做名称展示、自动跳过内置摄像头与开录前防呆提醒。
"""
from __future__ import annotations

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


def list_video_devices() -> list[VideoDeviceInfo]:
    """枚举当前系统视频输入设备 (按系统索引 0, 1, 2...)。无 PyQt6 / 无头环境返回 []。"""
    try:
        from PyQt6.QtCore import QCoreApplication
        from PyQt6.QtMultimedia import QMediaDevices

        # 避免无 QCoreApplication 时 Qt 打印警告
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
            out.append(VideoDeviceInfo(
                index=idx,
                name=name,
                device_id=dev_id,
                is_builtin=is_builtin_webcam(name, dev_id),
                is_orbbec=is_orbbec_camera(name, dev_id),
            ))
        if created:
            del app
        return out
    except Exception:
        return []


def check_camera_mapping_safety(
    high_idx: int,
    wrist_idx: int,
    devices: Optional[Iterable[VideoDeviceInfo]] = None,
) -> list[str]:
    """检查当前映射的 high_idx / wrist_idx 是否误指向笔记本自带摄像头。

    返回可读中文告警列表 (空列表 = 没发现明显误绑)。
    """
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
            + ("  [Orbbec 外接相机]" if d.is_orbbec else ("  [笔记本内置]" if d.is_builtin else ""))
            for d in devs
        )
        warnings.append(f"当前系统识别到的摄像头 ({len(orbbecs)} 台 Orbbec):\n{dev_summary}")
        if len(orbbecs) < 2:
            warnings.append(
                f"提示: 系统目前只识别到 {len(orbbecs)} 台 Orbbec，另一台可能 USB 松动或未认出；"
                "请重插那台 Orbbec 的 USB 线（有时需 2-3 次）。"
            )
        else:
            idxs = [d.index for d in orbbecs[:2]]
            warnings.append(
                f"提示: 两台 Orbbec 当前在 index={idxs[0]} 和 {idxs[1]}，"
                "请到「工具 → 相机标定」重新指定 W/H，或运行 `realstack cam-map --auto-orbbec`。"
            )
    return warnings

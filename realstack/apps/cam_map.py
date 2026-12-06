"""相机映射自检与写入工具: `python -m realstack cam-map [--scan | --set high=0 wrist=1]`。

新机器初次部署时不再手写 nero_data/cam_mapping.json:
  1. `python -m realstack cam-map --scan`   枚举本机可用相机 index 与分辨率 (+ Orbbec 序列号)
  2. `python -m realstack cam-map --set high=0 wrist=1`   写入 cam_mapping.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def default_cam_mapping_path() -> Path:
    """默认映射文件位置: NERO_CAM_MAPPING_FILE > checkout nero_data/cam_mapping.json > cwd/nero_data/cam_mapping.json。"""
    env = os.environ.get("NERO_CAM_MAPPING_FILE")
    if env:
        return Path(env).expanduser()
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "pyproject.toml").is_file() or (pkg_root / ".git").exists():
        return pkg_root / "nero_data" / "cam_mapping.json"
    return Path.cwd() / "nero_data" / "cam_mapping.json"


def parse_assignments(items: list[str]) -> dict[str, int]:
    """['high=0', 'wrist=1'] 或 ['cam_high=0'] -> {'cam_high': 0, 'cam_wrist': 1}。"""
    out: dict[str, int] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"格式应为 name=index (如 high=0), 得到: {raw!r}")
        name, _, idx_str = raw.partition("=")
        name = name.strip()
        if not name:
            raise ValueError(f"相机名为空: {raw!r}")
        key = name if name.startswith("cam_") else f"cam_{name}"
        try:
            idx = int(idx_str.strip())
        except ValueError as e:
            raise ValueError(f"相机 index 必须是整数: {raw!r}") from e
        if idx < 0:
            raise ValueError(f"相机 index 不能为负: {raw!r}")
        out[key] = idx
    return out


def scan_opencv_cameras(max_index: int = 6) -> list[dict]:
    """只读探测 0..max_index-1 的 OpenCV 摄像头。"""
    import cv2  # noqa: PLC0415

    found = []
    backend = getattr(cv2, "CAP_DSHOW", 0) if os.name == "nt" else getattr(cv2, "CAP_ANY", 0)
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                found.append({"index": idx, "width": int(w), "height": int(h), "ok": True})
            else:
                found.append({"index": idx, "width": 0, "height": 0, "ok": False})
        finally:
            cap.release()
    return found


def scan_orbbec_serials() -> list[str] | None:
    """若装了 pyorbbecsdk 返回设备序列号列表; 未安装返回 None。"""
    try:
        from pyorbbecsdk import Context  # noqa: PLC0415
    except ImportError:
        return None
    try:
        dl = Context().query_devices()
        return [dl.get_device_serial_number_by_index(i) for i in range(dl.get_count())]
    except Exception:
        return []


def write_cam_mapping(path: Path, mapping: dict[str, int], *, devices=None) -> Path:
    """写入 cam_mapping.json；若能查到对应 Orbbec 硬件序列号 / device_id 一并写入，供后续换口自适应。"""
    payload: dict = dict(mapping)
    try:
        from realstack.hw.cameras.device_info import list_video_devices
        devs = list(list_video_devices() if devices is None else devices)
        by_idx = {d.index: d for d in devs}
        serials: dict[str, str] = {}
        device_ids: dict[str, str] = {}
        for k, idx in mapping.items():
            d = by_idx.get(int(idx))
            if d is None or d.is_builtin:
                continue
            if d.serial:
                serials[k] = d.serial
            if d.device_id:
                device_ids[k] = d.device_id
        if serials:
            payload["serials"] = serials
        if device_ids:
            payload["device_ids"] = device_ids
    except Exception:
        pass
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None, *, scanner=None, orbbec_scanner=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m realstack cam-map",
        description="枚举本机摄像头并读写 cam_mapping.json (供新机快速绑定 cam_high / cam_wrist)",
    )
    ap.add_argument("--scan", action="store_true", help="只读枚举可用摄像头 index 和分辨率 (默认动作)")
    ap.add_argument("--max-index", type=int, default=6, help="扫描最大 index (默认 6)")
    ap.add_argument("--set", dest="assign", nargs="+", metavar="NAME=IDX",
                    help="写入相机映射, 如 --set high=0 wrist=1")
    ap.add_argument("--auto-orbbec", action="store_true",
                    help="自动跳过笔记本内置摄像头, 绑定检测到的两台 Orbbec 相机到 high/wrist")
    ap.add_argument("--out", default=None, help="目标 cam_mapping.json 路径 (默认 NERO_CAM_MAPPING_FILE 或 nero_data/cam_mapping.json)")
    a = ap.parse_args(argv)

    target = Path(a.out) if a.out else default_cam_mapping_path()

    if a.auto_orbbec:
        from realstack.hw.cameras.device_info import list_video_devices
        devs = list_video_devices()
        orbbecs = [d for d in devs if d.is_orbbec]
        if len(orbbecs) < 2:
            print(f"[cam-map] 自动绑定失败: 当前系统只识别到 {len(orbbecs)} 台 Orbbec 相机 (需要 2 台)。", file=sys.stderr)
            for d in devs:
                tag = "Orbbec" if d.is_orbbec else ("笔记本内置" if d.is_builtin else "其它")
                print(f"  index {d.index}: {d.name} [{tag}]", file=sys.stderr)
            return 1
        mapping = {"cam_high": orbbecs[0].index, "cam_wrist": orbbecs[1].index}
        saved = write_cam_mapping(target, mapping)
        print(f"[cam-map] 已自动跳过内置摄像头并写入 {saved}: {mapping}")
        print("[cam-map] 若 high/wrist 画面反了, 请交换两个编号: python -m realstack cam-map --set high=... wrist=...")
        return 0

    if a.assign:
        try:
            mapping = parse_assignments(a.assign)
        except ValueError as e:
            print(f"[cam-map] 参数错误: {e}", file=sys.stderr)
            return 2
        saved = write_cam_mapping(target, mapping)
        print(f"[cam-map] 已写入 {saved}: {mapping}")
        print("[cam-map] 下一步: python -m realstack probe 验证两路画面 (或设 NERO_CAM_MAPPING_FILE 指向此文件)")
        return 0

    # 默认执行只读扫描
    print(f"[cam-map] 目标映射文件: {target} ({'已存在' if target.is_file() else '尚未生成'})")
    if target.is_file():
        try:
            print(f"[cam-map] 当前内容: {json.loads(target.read_text(encoding='utf-8'))}")
        except Exception as e:
            print(f"[cam-map] 当前文件无法解析: {e}")
    ob_fn = scan_orbbec_serials if orbbec_scanner is None else orbbec_scanner
    serials = ob_fn()
    if serials is not None:
        print(f"[cam-map] Orbbec SDK 检测到 {len(serials)} 台设备: {serials}")
    from realstack.hw.cameras.device_info import list_video_devices
    dev_by_idx = {d.index: d for d in list_video_devices()}
    sc_fn = scan_opencv_cameras if scanner is None else scanner
    cams = sc_fn(a.max_index)
    if not cams:
        print("[cam-map] 未检测到可用 OpenCV 摄像头 (若 cam-service 正在运行, 请先关闭再扫描)")
        return 1
    for c in cams:
        status = f"{c['width']}x{c['height']}" if c["ok"] else "打开但读帧失败"
        dev = dev_by_idx.get(c["index"])
        extra = ""
        if dev is not None:
            if dev.is_orbbec:
                tag = f"Orbbec, SN={dev.serial}" if dev.serial else "Orbbec"
            elif dev.is_builtin:
                tag = "笔记本内置-勿选"
            else:
                tag = f"外接, SN={dev.serial}" if dev.serial else "外接"
            extra = f"  ({dev.name} [{tag}])"
        print(f"  index {c['index']}: {status}{extra}")
    print("[cam-map] 写入示例: python -m realstack cam-map --set high=1 wrist=2  (或 --auto-orbbec)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

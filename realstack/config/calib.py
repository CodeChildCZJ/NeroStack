"""标定文件加载 (人读单位 -> SI)。

对标: ros2_control joint_limits.yaml / MoveIt joint_limits 配置。
差异: 文件里写 deg/mm 便于人读, 加载时统一换 SI (rad / m)。
"""
import json
from pathlib import Path

import numpy as np
import yaml

from realstack.core.errors import ConfigError
from realstack.core.units import DEG2RAD, MM2M


def _yaml(path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"无法读取标定文件 {path}: {e}") from e
    if not isinstance(d, dict):
        raise ConfigError(f"标定文件 {path} 顶层必须是映射")
    return d


def load_joint_limits(path) -> np.ndarray:
    """-> (7,2) rad。"""
    d = _yaml(path)
    if d.get("unit") != "deg":
        raise ConfigError(f"{path}: unit 必须是 deg")
    L = np.asarray(d.get("limits"), dtype=float)
    if L.shape != (7, 2):
        raise ConfigError(f"{path}: limits 形状应为 (7,2), 得到 {L.shape}")
    return L * DEG2RAD


def load_safe_home(path):
    """-> ((7,) rad, 夹爪 m)。"""
    d = _yaml(path)
    if d.get("unit") != "deg_mm":
        raise ConfigError(f"{path}: unit 必须是 deg_mm")
    p = np.asarray(d.get("pose"), dtype=float)
    if p.shape != (8,):
        raise ConfigError(f"{path}: pose 应为 8 维, 得到 {p.shape}")
    return p[:7] * DEG2RAD, float(p[7] * MM2M)


JOINT_ZERO_OFFSETS_FILE = __import__("pathlib").Path(__file__).resolve().parents[1] / "calib" / "joint_zero_offsets.yaml"


def load_joint_zero_offsets(path=JOINT_ZERO_OFFSETS_FILE) -> np.ndarray:
    """D57 joint zero offsets -> (7,) rad, true_angle = reading + offset. GEOMETRY ONLY (FK/IK/TF):
    never add these to joint readings, commands, recorded data or VLA inputs/outputs."""
    d = _yaml(path)
    if d.get("unit") != "deg":
        raise ConfigError(f"{path}: unit 必须是 deg")
    names = d.get("joint_names")
    if names != [f"joint{i}" for i in range(1, 8)]:
        raise ConfigError(f"{path}: joint_names 必须是 joint1..joint7, 得到 {names}")
    o = np.asarray(d.get("offset_deg"), dtype=float)
    if o.shape != (7,) or not np.all(np.isfinite(o)) or np.max(np.abs(o)) > 5.0:
        raise ConfigError(f"{path}: offset_deg 应为 7 个有限值且 |δ| <= 5 deg, 得到 {o}")
    return o * DEG2RAD


def load_cam_mapping_full(path) -> tuple[dict[str, int], dict[str, str], dict[str, str]]:
    """读取 cam_mapping.json -> (indices, serials, device_ids)。
    兼容旧格式 (仅 cam_high/cam_wrist 整数) 与新格式 (附带可选 serials / device_ids 供自适应找相机)。"""
    try:
        with open(path, encoding="utf-8-sig") as f:
            d = json.load(f)
    except FileNotFoundError as e:
        raise ConfigError(
            f"找不到相机映射文件 {path}。"
            "新机器请先运行: python -m realstack cam-map --scan 查看编号，"
            "再用 python -m realstack cam-map --set high=1 wrist=2 生成（或设置 NERO_CAM_MAPPING_FILE）"
        ) from e
    except (OSError, ValueError) as e:
        raise ConfigError(f"无法读取相机映射 {path}: {e}") from e
    if not isinstance(d, dict):
        raise ConfigError(f"相机映射 {path} 顶层必须是 JSON 对象")
    indices: dict[str, int] = {}
    serials: dict[str, str] = {}
    device_ids: dict[str, str] = {}
    for k, v in d.items():
        if k == "serials" and isinstance(v, dict):
            serials = {str(sk): str(sv) for sk, sv in v.items() if sv}
        elif k == "device_ids" and isinstance(v, dict):
            device_ids = {str(dk): str(dv) for dk, dv in v.items() if dv}
        else:
            indices[str(k)] = int(v)
    return indices, serials, device_ids


def load_cam_mapping(path) -> dict:
    indices, _, _ = load_cam_mapping_full(path)
    return indices


_LAT_KEYS = ("median_ms", "p90_ms", "n", "index", "width", "height", "measured_at")


def save_camera_latency(path, by_camera: dict) -> None:
    """相机名 -> {median_ms, p90_ms, n, index, width, height, measured_at}。"""
    for name, d in by_camera.items():
        missing = [k for k in _LAT_KEYS if k not in d]
        if missing:
            raise ConfigError(f"相机延迟条目 '{name}' 缺字段 {missing}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"cameras": {k: dict(v) for k, v in by_camera.items()}}, f, allow_unicode=True,
                       sort_keys=True)


def load_camera_latency(path) -> dict:
    d = _yaml(path).get("cameras")
    if not isinstance(d, dict):
        raise ConfigError(f"{path}: 缺少 cameras 映射")
    for name, e in d.items():
        if not isinstance(e, dict) or any(k not in e for k in _LAT_KEYS):
            raise ConfigError(f"{path}: 相机 '{name}' 条目不完整, 需要 {list(_LAT_KEYS)}")
    return d

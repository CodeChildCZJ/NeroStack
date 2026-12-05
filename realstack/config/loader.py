"""Profile 加载器: 名字/路径 -> Profile, 点路径覆盖, 快照。

对标: LeRobot draccus 配置 + CLI 覆盖 / Hydra 的 key=value override。
差异: 值按 YAML 解析; 相对路径相对 profile 文件解析; pydantic/YAML 错误统一包装为 ConfigError。
"""
import os
from pathlib import Path

import yaml
from pydantic import ValidationError

from realstack.config.schema import Profile
from realstack.core.errors import ConfigError

PKG = Path(__file__).resolve().parents[1]
PROFILE_DIR = PKG / "profiles"
CALIB_DIR = PKG / "calib"
# 11-11 czj: 运维 / 采集命令 (probe / home / recover / collect / latency-probe / gravity-check / zero-g) 不写 --profile
# 时都用这一个 = 现在唯一的接线方式 (双 USB-CAN 软件跟随, 100 Hz)。推理 run 仍默认 ref (要 server)。
DEFAULT_PROFILE = "collect_software_fast"

_PATH_KEYS = [("hardware", "cam_mapping_file"), ("hardware", "camera_latency_file"),
              ("safety", "joint_limits_file"), ("logging", "root"), (None, "safe_home_file"),
              ("control.streaming", "sag_comp_file")]


def _resolve_profile_path(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") or p.exists():
        cand = p
    else:
        cand = PROFILE_DIR / f"{name_or_path}.yaml"
    if not cand.is_file():
        raise ConfigError(f"找不到 profile: {name_or_path} (查找 {cand})")
    return cand


def _apply_override(d: dict, ov: str) -> None:
    if "=" not in ov:
        raise ConfigError(f"覆盖项格式应为 a.b=value, 得到: {ov!r}")
    key, _, raw = ov.partition("=")
    try:
        val = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise ConfigError(f"覆盖项值无法解析 {ov!r}: {e}") from e
    parts = key.strip().split(".")
    cur = d
    for k in parts[:-1]:
        nxt = cur.setdefault(k, {})
        if not isinstance(nxt, dict):
            raise ConfigError(f"覆盖路径 {key} 经过非映射节点 {k}")
        cur = nxt
    cur[parts[-1]] = val  # 未知键由 extra=forbid 拒绝


def _env_overrides(d: dict, explicit_overrides) -> list[str]:
    """便携环境变量覆写 (优先级低于命令行 --set, 高于 profile 默认值)。"""
    explicit_keys = {ov.partition("=")[0].strip() for ov in explicit_overrides if "=" in ov}
    out: list[str] = []
    cam_map = os.environ.get("NERO_CAM_MAPPING_FILE")
    if cam_map and "hardware.cam_mapping_file" not in explicit_keys:
        out.append(f"hardware.cam_mapping_file={cam_map}")
    policy_host = os.environ.get("NERO_POLICY_HOST")
    if policy_host and "policy.host" not in explicit_keys:
        out.append(f"policy.host={policy_host}")
    policy_port = os.environ.get("NERO_POLICY_PORT")
    cur_port = (d.get("policy") or {}).get("port", 0) if isinstance(d.get("policy"), dict) else 0
    if policy_port and cur_port != 0 and "policy.port" not in explicit_keys:
        out.append(f"policy.port={policy_port}")
    return out


def load_profile(name_or_path: str, overrides=()) -> Profile:
    path = _resolve_profile_path(name_or_path)
    try:
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"无法解析 profile {path}: {e}") from e
    if not isinstance(d, dict):
        raise ConfigError(f"profile {path} 顶层必须是映射")
    for ov in _env_overrides(d, overrides):
        _apply_override(d, ov)
    for ov in overrides:
        _apply_override(d, ov)
    base = path.resolve().parent
    for sec, key in _PATH_KEYS:
        node = d
        for part in ([] if sec is None else sec.split(".")):  # "control.streaming" = 嵌套段
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict) and isinstance(node.get(key), (str, Path)):
            p = Path(node[key])
            node[key] = str(p if p.is_absolute() else (base / p).resolve())
    try:
        return Profile.model_validate(d)
    except ValidationError as e:
        raise ConfigError(f"profile {path} 校验失败:\n{e}") from e


def profile_snapshot(p: Profile) -> dict:
    """可 JSON 序列化的配置快照 (给 RunRecord)。"""
    return p.model_dump(mode="json")

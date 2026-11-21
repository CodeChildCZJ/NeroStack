"""硬件后端选择: legacy (旧 HardwareManager / RecorderController) | realstack (realstack 硬件层 + 采集写盘器; 11-11 起源码运行默认)。

对标: LeRobot / ros2_control 的"按配置选插件实现" (registry + 配置键), 这里只有两个固定实现, 不做注册表。
差异:
  * 优先级 (ruling P3-R5): 环境变量 NERO_UI_BACKEND > 冻结 exe 身份 (realstack exe 永远 realstack, 旧 exe 永远
    legacy) > ~/.nero_data_ui/config.json (或 NERO_CONFIG 指向的文件) 的 "hardware_backend" (**只对源码运行生效**)
    > 源码运行默认 "realstack" (11-11 起; 之前是 "legacy")。两个 exe 共用一个 config.json, 所以 exe 不看它 —— 否则在一个 exe 的设置里改后端会改掉另一个。
  * exe 身份: 冻结 exe 的文件名含 "realstack" (nero_data_collector_realstack.exe) → "realstack", 其它冻结 exe →
    "legacy"。不用 runtime hook, 少一个随包文件。
  * 非法值不抛: 打一行警告后跳到下一优先级 (UI 启动不能因为拼错一个配置值就起不来)。
  * 两个类按需 import: 选 legacy 时不 import realstack, 选 realstack 时才 import realstack 适配层。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ENV_VAR = "NERO_UI_BACKEND"
CONFIG_KEY = "hardware_backend"
LEGACY = "legacy"
REALSTACK = "realstack"
BACKENDS = (LEGACY, REALSTACK)


def _config_path() -> Path:
    """= nero_data_ui.app.state._default_config_path (调用时求值, 测试可改 NERO_CONFIG)。"""
    env = os.environ.get("NERO_CONFIG")
    if env:
        return Path(env)
    return Path.home() / ".nero_data_ui" / "config.json"


def _norm(v, where: str) -> str | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    if not s:
        return None
    if s not in BACKENDS:
        print(f"[backend_select WARN] {where}={v!r} 不是 {BACKENDS} 之一, 忽略", file=sys.stderr)
        return None
    return s


def frozen_backend() -> str | None:
    """冻结 exe 的固定后端 (realstack exe → realstack, 其它 exe → legacy); 源码运行 → None。"""
    if not getattr(sys, "frozen", False):
        return None
    return REALSTACK if REALSTACK in Path(sys.executable).stem.lower() else LEGACY


def build_default() -> str:
    """不看环境变量 / config 时的后端: exe 身份, 源码运行 → realstack (11-11 czj: 只用源码 + 软件跟随, 不再设 env)。"""
    return frozen_backend() or REALSTACK


def config_backend(config_path: Path | None = None) -> str | None:
    """config.json 里的 hardware_backend (无文件 / 无键 / 坏文件 → None)。"""
    p = Path(config_path) if config_path is not None else _config_path()
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8-sig") as f:
            d = json.load(f)
    except Exception as e:  # noqa: BLE001 — 坏配置不阻止 UI 启动
        print(f"[backend_select WARN] 读 {p} 失败: {e!r}", file=sys.stderr)
        return None
    return _norm(d.get(CONFIG_KEY) if isinstance(d, dict) else None, f"{p}:{CONFIG_KEY}")


def env_backend() -> str | None:
    return _norm(os.environ.get(ENV_VAR), ENV_VAR)


def resolve_backend(config_path: Path | None = None) -> str:
    return env_backend() or frozen_backend() or config_backend(config_path) or build_default()


def config_applies() -> bool:
    """config.json 的 hardware_backend 是否生效 (只有源码运行且没设环境变量时)。设置页据此决定是否只读。"""
    return env_backend() is None and frozen_backend() is None


def hardware_manager_cls(config_path: Path | None = None):
    if resolve_backend(config_path) == REALSTACK:
        from nero_data_ui.controllers.hardware_manager_realstack import RealstackHardwareManager
        return RealstackHardwareManager
    from nero_data_ui.controllers.hardware_manager import HardwareManager
    return HardwareManager


def recorder_controller_cls(config_path: Path | None = None):
    if resolve_backend(config_path) == REALSTACK:
        from nero_data_ui.controllers.recorder_controller_realstack import RealstackRecorderController
        return RealstackRecorderController
    from nero_data_ui.controllers.recorder_controller import RecorderController
    return RecorderController

"""USB-CAN 通道自动识别 (Windows agx_cando): 连接前只读扫描各适配器, 按帧 ID 判断哪个是从臂 / 主臂总线。

对标: python-can `detect_available_configs` + candump 计数; lerobot_robot_nero_dual 的 probe (识别一根总线上有几条臂)。
差异: 2026-11-10 上机实测 —— 两个适配器时 Windows 按枚举序编号 (channel 0/1 重插会换), 新 exe 默认 channel "0"
      连到了主臂那根 (Follower joints silent)。所以 agx_cando 下配置的通道只当"偏好": 扫描确认它有从臂反馈
      (0x251-0x257), 没有就换到有的那根并告警; "auto" = 直接扫描。socketcan (Linux can0/can1 名字稳定) 不扫描。
      扫描 = 每个通道 recv ~0.4 s, 关 loopback (= pyAgxArm CanComm), 不发任何帧; 被占用 (本进程 SDK 已开) 的通道打不开就跳过。
"""
from __future__ import annotations

import collections
import logging
import json
import time
from pathlib import Path
from typing import Callable

from realstack.core.errors import ConfigError, HardwareError

FOLLOWER_FB = range(0x251, 0x258)
LEADER_CTRL = (0x155, 0x156, 0x157, 0x158, 0x159, 0x170)
SCAN_S = 0.4
QUICK_S = 0.08          # 快速核对: 从臂反馈 ~1 kHz、主臂控制帧 ~1.5 kHz, 80 ms 足够看清
QUICK_MIN_FOLLOWER = 20
CACHE_FILE = Path.home() / ".realstack" / "can_channels.json"   # 上次识别结果 (只当首选候选, 每次都核对)
MAX_CHANNELS = 4
# 最近一次 resolve_* 的结果 {"follower": ch, "leader": ch} (只给显示用, 如 nero_data_ui Health 页; 不参与任何判断)
LAST_RESOLVED: dict[str, str] = {}


def _default_open(iface: str, ch: str):
    import can  # noqa: PLC0415
    return can.Bus(interface=iface, channel=ch, bitrate=1_000_000, receive_own_messages=False, local_loopback=False)


def scan(iface: str = "agx_cando", listen_s: float = SCAN_S, opener: Callable | None = None,
         max_channels: int = MAX_CHANNELS) -> dict[str, dict]:
    """-> {channel: {"follower": n, "leader": n, "other": n}}; 打不开的通道不在结果里 (越界 / 被占用)。"""
    opener = opener or _default_open
    # python-can 在打开失败 / 越界的通道对象析构时打 "AgxCandoBus was not properly shut down" (无害, 11-11 czj 以为是故障)
    lg = logging.getLogger("can")
    old_level = lg.level
    lg.setLevel(logging.ERROR)
    try:
        return _scan(iface, listen_s, opener, max_channels)
    finally:
        lg.setLevel(old_level)


def _scan(iface: str, listen_s: float, opener: Callable, max_channels: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(max_channels):
        ch = str(i)
        try:
            bus = opener(iface, ch)
        except Exception as e:  # noqa: BLE001 — 越界 ("out of range") 说明后面也没有了
            if "out of range" in str(e):
                break
            continue
        cnt: collections.Counter = collections.Counter()
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < listen_s:
                m = bus.recv(0.05)
                if m is None:
                    continue
                a = int(m.arbitration_id)
                cnt["follower" if a in FOLLOWER_FB else "leader" if a in LEADER_CTRL else "other"] += 1
        finally:
            try:
                bus.shutdown()
            except Exception:  # noqa: BLE001
                pass
        out[ch] = {"follower": cnt["follower"], "leader": cnt["leader"], "other": cnt["other"]}
    return out


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _save_cache(role: str, ch: str) -> None:
    try:
        d = _load_cache()
        d[role] = ch
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(d), encoding="utf-8")
    except Exception:  # noqa: BLE001 — 缓存只是加速, 写不了不影响
        pass


def quick_follower_check(iface: str, ch: str, opener: Callable | None = None) -> bool:
    """只听一个通道 QUICK_S: 有从臂反馈且没有主臂控制帧 -> True (11-11: 全扫两根 0.8 s 是 home 的大头)。"""
    lg = logging.getLogger("can")
    old_level = lg.level
    lg.setLevel(logging.ERROR)
    try:
        res = _scan_one(iface, ch, QUICK_S, opener or _default_open)
    finally:
        lg.setLevel(old_level)
    return res is not None and res["follower"] >= QUICK_MIN_FOLLOWER and res["leader"] == 0


def _scan_one(iface: str, ch: str, listen_s: float, opener: Callable) -> dict | None:
    try:
        bus = opener(iface, ch)
    except Exception:  # noqa: BLE001
        return None
    cnt: collections.Counter = collections.Counter()
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < listen_s:
            m = bus.recv(0.02)
            if m is None:
                continue
            a = int(m.arbitration_id)
            cnt["follower" if a in FOLLOWER_FB else "leader" if a in LEADER_CTRL else "other"] += 1
    finally:
        try:
            bus.shutdown()
        except Exception:  # noqa: BLE001
            pass
    return {"follower": cnt["follower"], "leader": cnt["leader"], "other": cnt["other"]}


def _fmt(res: dict) -> str:
    return ", ".join(f"ch{c}: 从臂{v['follower']} 主臂{v['leader']}" for c, v in res.items()) or "无可用通道"


def resolve_follower_channel(iface: str, preferred: str, scanner: Callable[[], dict] | None = None,
                             warn: Callable[[str], None] = print, leader_bus: bool = False) -> str:
    """从臂总线通道。非 agx_cando: 原样返回 (auto 报错)。agx_cando: 偏好通道有从臂反馈 -> 用它; 否则唯一有从臂反馈的那根;
    多根都有 -> 优先没有主臂帧的 (双适配器接法), 仍不唯一 -> 报错; 一根都没有 -> HardwareError。
    leader_bus=True (主臂单独一根总线, 2026-11-19 主臂镜像): 主臂切到受控模式时也发 0x251-0x257、不发主臂控制帧, 总线上
    和从臂一模一样 -> 不走 "沿用上次通道" 快速核对 (通道号重插会互换, 快速核对会把受控模式的主臂认成从臂), 每次全扫;
    并且必须恰好一根有主臂控制帧, 否则报错 (主臂停在受控模式 -> 先恢复主臂模式, 绝不猜)。"""
    if iface != "agx_cando":
        if preferred == "auto":
            raise ConfigError(f"can_channel=auto 只支持 agx_cando (Windows); {iface} 请显式给通道名 (如 can0)")
        LAST_RESOLVED["follower"] = preferred
        return preferred
    if scanner is None and not leader_bus:  # 真硬件: 先快速核对上次识别到的通道 (或配置偏好), 对了就不全扫
        first = _load_cache().get("follower") or (preferred if preferred != "auto" else None)
        if first is not None and quick_follower_check(iface, str(first)):
            LAST_RESOLVED["follower"] = str(first)
            return str(first)
    res = (scanner or (lambda: scan(iface)))()
    if leader_bus and len([c for c, v in res.items() if v["leader"] > 0 and v["follower"] == 0]) != 1:
        raise HardwareError(f"启用了主臂单独总线, 但没有恰好一根只有主臂控制帧的通道 ({_fmt(res)}): 主臂可能停在受控模式 "
                            "(此时它和从臂在总线上一模一样, 无法区分) -> 先把主臂恢复成主臂模式再启动; 或主臂没上电")
    cand = [c for c, v in res.items() if v["follower"] > 0]
    if preferred in cand:
        if scanner is None:
            _save_cache("follower", preferred)
        LAST_RESOLVED["follower"] = preferred
        return preferred
    if not cand:
        raise HardwareError(f"没有任何 USB-CAN 通道上有从臂反馈 0x251-0x257 ({_fmt(res)}): 检查从臂上电 / CAN 线 / 适配器")
    if len(cand) > 1:
        clean = [c for c in cand if res[c]["leader"] == 0]
        if len(clean) != 1:
            raise HardwareError(f"多个通道都有从臂反馈, 无法判断 ({_fmt(res)}); 请显式给 hardware.can_channel")
        cand = clean
    ch = cand[0]
    if preferred != "auto":
        # 11-11: 通道号随插拔/枚举顺序变是常态, 自动识别就是为此设计 -> 不算警告
        warn(f"[realstack] 从臂在 CAN 通道 {ch} (配置偏好 {preferred}, 已自动识别; {_fmt(res)})")
    else:
        warn(f"[realstack] 从臂 CAN 通道自动识别 = {ch} ({_fmt(res)})")
    LAST_RESOLVED["follower"] = ch
    if scanner is None:
        _save_cache("follower", ch)
    return ch


def resolve_leader_channel(iface: str, preferred: str, scanner: Callable[[], dict] | None = None,
                           warn: Callable[[str], None] = print) -> str:
    """主臂单独总线通道 (standalone): 只有主臂控制帧、无从臂反馈的那根。规则同 resolve_follower_channel。"""
    if iface != "agx_cando":
        if preferred == "auto":
            raise ConfigError(f"leader.can_channel=auto 只支持 agx_cando (Windows); {iface} 请显式给通道名")
        LAST_RESOLVED["leader"] = preferred
        return preferred
    res = (scanner or (lambda: scan(iface)))()
    cand = [c for c, v in res.items() if v["leader"] > 0 and v["follower"] == 0]
    if preferred in cand:
        LAST_RESOLVED["leader"] = preferred
        return preferred
    if len(cand) != 1:
        raise HardwareError(f"找不到唯一的主臂单独总线 (只有主臂控制帧、无从臂反馈) ({_fmt(res)})")
    if preferred != "auto":
        warn(f"[realstack] 警告: 配置的主臂通道 {preferred} 不是主臂单独总线, 自动改用通道 {cand[0]} ({_fmt(res)})")
    else:
        warn(f"[realstack] 主臂 CAN 通道自动识别 = {cand[0]} ({_fmt(res)})")
    LAST_RESOLVED["leader"] = cand[0]
    return cand[0]

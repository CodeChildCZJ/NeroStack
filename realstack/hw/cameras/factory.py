"""相机统一工厂: 按 hardware.camera_source 决定直连相机 (opencv) 还是从常驻相机服务取帧 (service)。

对标: LeRobot make_cameras_from_configs (按配置构造一组相机) + ROS 2 image_transport 的透明传输选择
     (订阅端拿到的都是 Image, 不关心底下是 raw 还是共享内存)。
差异: auto (默认) = 运行时探测: profile 里每个相机的共享内存段都在、心跳新鲜 (< 1 s) 且没标记退出 -> 服务;
     一个都没有 -> 直连 (= 加服务之前的旧行为); 只有一部分 -> CameraError (不混用: 服务占着的设备直连必然打不开,
     混用只会把错误推迟到 open, 且让人以为是相机坏了);
     direct / service 强制 (service 没服务 -> 之后 open 时 CameraError);
     调用方显式给 kind (如 arm=fake 时 "fake") 则不探测、不打印, 原样走注册表 (保持各处 fake / 测试钩子);
     选中真相机来源时打印一行 `[cam] 相机来源: ...`, 启动日志里一眼能看出帧是谁给的。
"""
from __future__ import annotations

from typing import Callable

from realstack.config.schema import CameraCfg, HardwareCfg
from realstack.core.clock import Clock
from realstack.core.errors import CameraError, ConfigError
from realstack.hw.base import Camera, camera_registry
from realstack.hw.cameras.shm import HEARTBEAT_STALE_S, probe_segment, segment_alive, segment_name

SOURCES = ("auto", "direct", "service")


def probe_service(names, *, prefix: str | None = None, stale_s: float = HEARTBEAT_STALE_S) -> dict[str, int | None]:
    """-> 相机名 -> 活服务 pid (没有活服务 = None)。"""
    out: dict[str, int | None] = {}
    for n in names:
        info = probe_segment(n, prefix=prefix)
        out[n] = info.pid if segment_alive(info, stale_s=stale_s) else None
    return out


def resolve_camera_source(names, source: str = "auto", *, prefix: str | None = None) -> tuple[str, int | None, str]:
    """-> ("direct" | "service", 服务 pid 或 None, 给人看的一行说明)。"""
    names = list(names)
    if source not in SOURCES:
        raise ConfigError(f"hardware.camera_source 应为 {'/'.join(SOURCES)}, 得到 {source!r}")
    if source == "direct":
        return "direct", None, "直连 (camera_source=direct)"
    live = probe_service(names, prefix=prefix)
    pids = sorted({p for p in live.values() if p is not None})
    pid = pids[0] if pids else None
    if source == "service":
        if pid is None:
            return "service", None, "服务 (camera_source=service; 现在没探测到活服务, open 时会报错)"
        return "service", pid, f"服务 (pid {pid})"
    have = [n for n, p in live.items() if p is not None]
    if not have:
        return "direct", None, "直连 (没有相机服务在跑)"
    if len(have) < len(names):
        miss = [n for n in names if n not in have]
        raise CameraError(f"相机服务 (pid {pid}) 只提供了 {have}, 缺 {miss} (共享内存 "
                          f"{[segment_name(n, prefix) for n in miss]}): 用同一 profile 重起 cam-service, 或 "
                          "--set hardware.camera_source=direct (先关掉服务)")
    return "service", pid, f"服务 (pid {pid})"


def make_camera(cc: CameraCfg, clock: Clock, *, hw: HardwareCfg | None = None, source: str | None = None,
                kind: str | None = None, say: Callable[[str], None] | None = print,
                prefix: str | None = None) -> Camera:
    """单个相机 (nero_data_ui firmware_linkage 路径按 UI 给的 index 建 / latency-probe 只开一路)。
    source=None -> hw.camera_source (无 hw 时 auto)。"""
    return make_cameras(hw or HardwareCfg(cameras=[cc]), clock, kind=kind, say=say, prefix=prefix,
                        source=source, only=[cc])[cc.name]


def make_cameras(hw: HardwareCfg, clock: Clock, *, kind: str | None = None, say: Callable[[str], None] | None = print,
                 prefix: str | None = None, source: str | None = None,
                 only: list[CameraCfg] | None = None) -> dict[str, Camera]:
    """hw.cameras (或 only 给的子集) -> {名字: Camera} (未 open)。kind 显式给 -> 直接用该注册名 (不探测);
    否则按 source (默认 hw.camera_source) 选 "opencv" / "service"。"""
    import realstack.hw.cameras.opencv_cam  # noqa: F401  注册 "opencv"
    import realstack.hw.cameras.orbbec_cam  # noqa: F401  注册 "orbbec_v1" (不 import SDK)
    import realstack.hw.cameras.service_cam  # noqa: F401  注册 "service"
    ccs = list(hw.cameras if only is None else only)
    if not ccs:
        return {}
    kinds: dict[str, str]
    if kind is None:
        src, _pid, desc = resolve_camera_source([cc.name for cc in ccs], source or hw.camera_source, prefix=prefix)
        # 直连时, hardware.depth 里的相机走 Orbbec SDK v1 (彩色+深度, 按序列号; 只在 orbbec_v1 环境可用),
        # 其余 opencv。depth 关 (默认) -> 全 opencv = 旧行为
        kinds = {cc.name: "service" if src == "service" else
                 ("orbbec_v1" if hw.depth_enabled_for(cc.name) else "opencv") for cc in ccs}
        if say is not None:
            sdk = [n for n, k in kinds.items() if k == "orbbec_v1"]
            say(f"[cam] 相机来源: {desc}" + (f"; {sdk} 走 Orbbec SDK v1 (彩色+深度)" if sdk else ""))
    else:
        kinds = {cc.name: kind for cc in ccs}

    def _extra(k: str) -> dict:
        return {"prefix": prefix} if (k == "service" and prefix is not None) else {}
    return {cc.name: camera_registry.create(kinds[cc.name], name=cc.name, clock=clock, cfg=cc, hw=hw,
                                            **_extra(kinds[cc.name])) for cc in ccs}

"""realstack cam-service: 常驻相机服务 —— 一个进程独占全部相机, 帧写进共享内存给其他进程用, 带常驻预览窗口。

对标: ROS 2 usb_cam / v4l2_camera 节点 + image_transport 共享内存 (相机节点常驻, 其他节点订阅, 节点间零拷贝);
     LeRobot cameras/opencv (抓帧线程); 预览排版同 eval/viz.py LiveViz (左 high 右 wrist 并排原尺寸 + 底部状态栏)。
差异: Windows DirectShow 同一相机同一时刻只能一个进程打开 -> 服务独占设备, 客户端 (run / collect / probe /
     latency-probe / nero_data_ui) 在 hardware.camera_source=auto 时自动改从共享内存取帧 (hw/cameras/service_cam.py),
     open 从 ~3 s (DShow 协商 + 30 帧预热) 降到毫秒级, 且可以多个程序同时看同一相机;
     抓帧原样复用 OpenCVCamera (预热 / 断连自重连 / t_capture = grab 时刻), 经它的 on_frame 回调在抓帧线程里直接写
     共享内存 (不引入轮询延迟); 另有泵线程每 0.1 s 刷心跳 + 同步相机断连状态 + 兜底轮询 (源不支持回调时, 如测试里的
     FakeCamera); 共享内存帧尺寸取相机实际出的第一帧 (相机不认 width/height 设置时客户端会按自己的 CameraCfg fail fast);
     同一时刻只允许一个服务 (ServiceLock 文件锁, 进程死了 OS 自动释放); 预览窗口自己画 (不依赖 TickRecord), 只用 ASCII
     (cv2.putText 画不了中文), 窗口在主线程, 写帧不在主线程 (拖动窗口时 GUI 卡住也不影响客户端取帧);
     Ctrl+C / 关窗口 / q / ESC = 退出: 先标记共享内存 closed (客户端立刻 disconnected=True), 再关相机, 再放锁。
     深度 (2026-11-11 加, 默认关; docs/orbbec_depth_design.md): hardware.depth.enabled 时, depth.cameras 里的相机
     改用 OrbbecV1Camera (SDK v1 出彩色 + D2C 对齐深度, 按序列号; 这几路 OpenCV 不开), 必须在 orbbec_v1 环境里跑;
     每路另建深度段 `<前缀><名>__depth` ((H,W,1) uint16 mm, 深度自己的 seq / t_capture, 深度回调直接写, 泵线程兜底
     轮询 + 心跳) 与内参文件 `<前缀><名>__meta.json`; 彩色段与旧版完全一样 (老客户端照常读)。depth 关 = 旧行为。
"""
from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from realstack.config.loader import DEFAULT_PROFILE, load_profile
from realstack.config.schema import CameraCfg, HardwareCfg
from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import CameraError, ConfigError
from realstack.hw.cameras.shm import (HEARTBEAT_PERIOD_S, N_SLOTS_DEFAULT, ServiceLock, ShmFrameWriter,
                                      depth_segment_camera, remove_meta, segment_name, shm_prefix, write_meta)

log = logging.getLogger(__name__)

WINDOW = "realstack cam-service"
BAR_H = 56
PREVIEW_HZ = 30.0

# source_factory(cc, hw, clock, on_frame) -> Camera (未 open)。on_frame(rgb, t_capture, seq) 可以不用 (泵线程兜底轮询)
SourceFactory = Callable[[CameraCfg, HardwareCfg, Clock, Callable[[np.ndarray, float, int], None]], object]


class ServiceAlreadyRunning(CameraError):
    pass


def _opencv_source(cc: CameraCfg, hw: HardwareCfg, clock: Clock, on_frame) -> object:
    """默认源: OpenCV; hardware.depth 里的相机 -> Orbbec SDK v1 (彩色 + 深度)。depth 关 = 全 OpenCV (旧行为)。"""
    if hw.depth_enabled_for(cc.name):
        from realstack.hw.cameras.orbbec_cam import OrbbecV1Camera
        return OrbbecV1Camera(name=cc.name, cfg=cc, clock=clock, hw=hw, on_frame=on_frame)
    from realstack.hw.cameras.opencv_cam import OpenCVCamera
    return OpenCVCamera(name=cc.name, cfg=cc, clock=clock, hw=hw, on_frame=on_frame)


@dataclass
class CamStat:
    name: str
    seq: int = 0
    fps: float = 0.0
    disconnected: bool = False
    has_frame: bool = False
    shape: tuple[int, int, int] | None = None
    frames_written: int = 0
    has_depth: bool = False      # 深度 (hardware.depth) 才有, 默认 False = 旧预览
    depth_seq: int = 0
    depth_fps: float = 0.0


class _FpsMeter:
    """近 window_s 秒内 seq 增量 / 时长。"""

    def __init__(self, window_s: float = 1.0):
        self.window_s = window_s
        self._pts: deque = deque()

    def add(self, t: float, seq: int) -> float:
        self._pts.append((t, seq))
        while len(self._pts) > 2 and t - self._pts[0][0] > self.window_s:
            self._pts.popleft()
        (t0, s0), (t1, s1) = self._pts[0], self._pts[-1]
        return (s1 - s0) / (t1 - t0) if t1 > t0 else 0.0


class CameraService:
    """服务本体 (与 CLI / 窗口无关, 便于测试): start() = 拿锁 + 并行开相机 + 建共享内存 + 起泵线程; stop() 全部释放。"""

    def __init__(self, hw: HardwareCfg, clock: Clock | None = None, *, source_factory: SourceFactory | None = None,
                 prefix: str | None = None, n_slots: int = N_SLOTS_DEFAULT,
                 heartbeat_period_s: float = HEARTBEAT_PERIOD_S, poll_s: float | None = None,
                 say: Callable[[str], None] | None = print, opening_msg: str | None = None):
        if not hw.cameras:
            raise ConfigError("profile 里没有相机 (hardware.cameras 为空), 相机服务无事可做")
        self.hw = hw
        self.clock = clock or MonotonicClock()
        self.prefix = prefix or shm_prefix()
        self.n_slots = int(n_slots)
        self.heartbeat_period_s = float(heartbeat_period_s)
        self.poll_s = float(poll_s if poll_s is not None else heartbeat_period_s)
        self._factory = source_factory or _opencv_source
        self._say = say or (lambda s: None)
        self._opening_msg = opening_msg  # 拿到锁之后、开相机之前打印 (如真相机的 index)
        self._lock = ServiceLock(self.prefix)
        self.sources: dict[str, object] = {}
        self.writers: dict[str, ShmFrameWriter] = {}
        self.depth_writers: dict[str, ShmFrameWriter] = {}   # 只有 hardware.depth 的相机
        self._stats = {cc.name: CamStat(cc.name) for cc in hw.cameras}
        self._fps = {cc.name: _FpsMeter() for cc in hw.cameras}
        self._dfps = {cc.name: _FpsMeter() for cc in hw.cameras}
        self._stop = threading.Event()
        self._pump: threading.Thread | None = None
        self._started = False
        self.pid = os.getpid()

    # ---- lifecycle ----
    def start(self) -> "CameraService":
        if self._started:
            return self
        if not self._lock.acquire():
            holder = self._lock.holder_pid()
            raise ServiceAlreadyRunning(f"已有相机服务在跑 (pid {holder if holder else '?'}; 锁 {self._lock.path}), "
                                        "不起第二个; 先关掉那个 (它的预览窗口按 q, 或 Ctrl+C)")
        try:
            self._open_sources()
            for cc in self.hw.cameras:
                self._make_writer(cc)
        except BaseException:
            self._teardown()
            raise
        self._started = True
        self._stop.clear()
        self._pump = threading.Thread(target=self._pump_loop, daemon=True, name="CamService.pump")
        self._pump.start()
        return self

    def _open_sources(self) -> None:
        if self._opening_msg:
            self._say(self._opening_msg)
        for cc in self.hw.cameras:
            src = self._factory(cc, self.hw, self.clock,
                                lambda rgb, t, seq, n=cc.name: self._on_frame(n, rgb, t, seq))
            self.sources[cc.name] = src
            if self.hw.depth_enabled_for(cc.name):
                if not callable(getattr(src, "read_depth", None)):
                    raise ConfigError(f"hardware.depth 要相机 {cc.name} 出深度, 但它的源 {type(src).__name__} 没有 "
                                      "read_depth (不是 Orbbec 源)")
                hook = getattr(src, "set_depth_callback", None)
                if hook is not None:  # 深度帧到了在后端取帧线程里直接写共享内存 (不等泵线程)
                    hook(lambda mm, t, seq, n=cc.name: self._on_depth(n, mm, t, seq))
        errs: list[BaseException] = []

        def _open(c):
            try:
                c.open()
            except BaseException as e:  # noqa: BLE001 — 线程里收集, 主线程再抛
                errs.append(e)
        threads = [threading.Thread(target=_open, args=(c,), daemon=True, name=f"open[{n}]")
                   for n, c in self.sources.items()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errs:
            raise errs[0]

    def _make_writer(self, cc: CameraCfg) -> None:
        src = self.sources[cc.name]
        st = src.read()  # open() 已等到首帧 (OpenCVCamera 语义); 拿实际尺寸建段
        rgb = np.asarray(st.value.rgb)
        h, w, c = rgb.shape
        if (h, w) != (cc.height, cc.width):
            self._say(f"[cam-service] 警告: 相机 {cc.name} 实际出 {w}x{h}, 配置是 {cc.width}x{cc.height} "
                      "(相机不认分辨率设置?); 按配置取帧的客户端会 fail fast")
        wr = ShmFrameWriter(cc.name, h, w, c, n_slots=self.n_slots, prefix=self.prefix)
        if wr.took_over:
            self._say(f"[cam-service] 接管了旧的共享内存 {wr.name} (上一个服务已退出但还有客户端挂着; seq 续接)")
        self.writers[cc.name] = wr
        wr.write(rgb, st.t_capture, st.seq)
        self._note(cc.name, st.seq, rgb.shape, wr)
        if self.hw.depth_enabled_for(cc.name):
            self._make_depth_writer(cc, src, (h, w))

    def _make_depth_writer(self, cc: CameraCfg, src, hw_shape: tuple[int, int]) -> None:
        """深度段 (H,W,1) uint16 mm + 内参文件。源 open() 已等到首帧深度 (OrbbecV1Camera 语义)。"""
        ds = src.read_depth()
        mm = np.asarray(ds.value.depth_mm)
        if mm.shape != hw_shape:
            raise CameraError(f"相机 {cc.name}: 深度 {mm.shape[1]}x{mm.shape[0]} 与彩色 {hw_shape[1]}x{hw_shape[0]} "
                              "不同 (没对齐到彩色)")
        dw = ShmFrameWriter(depth_segment_camera(cc.name), mm.shape[0], mm.shape[1], 1, n_slots=self.n_slots,
                            prefix=self.prefix, dtype=np.uint16)
        self.depth_writers[cc.name] = dw
        dw.write(mm[..., None], ds.t_capture, ds.seq)
        meta_fn = getattr(src, "camera_meta", None)
        meta = (meta_fn() if meta_fn is not None else None) or {"K": None, "K_note": "源没给内参"}
        write_meta(cc.name, dw.instance, meta, self.prefix)
        self._note_depth(cc.name, ds.seq)

    def stop(self) -> None:
        self._stop.set()
        if self._pump is not None:
            self._pump.join(timeout=2.0)
            self._pump = None
        self._teardown()
        self._started = False

    def _teardown(self) -> None:
        for wr in [*self.writers.values(), *self.depth_writers.values()]:  # 先标 closed: 客户端立刻 disconnected
            try:
                wr.close()
            except Exception:  # noqa: BLE001
                log.exception("关闭共享内存 %s 失败", wr.name)
        for name in list(self.depth_writers):
            remove_meta(name, self.prefix)
        self.writers.clear()
        self.depth_writers.clear()
        for name, c in list(self.sources.items()):
            try:
                c.close()
            except Exception:  # noqa: BLE001
                log.exception("关闭相机 %s 失败", name)
        self.sources.clear()
        self._lock.release()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    # ---- 写帧 ----
    def _on_frame(self, name: str, rgb: np.ndarray, t: float, seq: int) -> None:
        """抓帧线程回调: 直接写共享内存 (写者已建好之后)。"""
        wr = self.writers.get(name)
        if wr is not None:
            wr.write(rgb, t, seq)

    def _on_depth(self, name: str, mm: np.ndarray, t: float, seq: int) -> None:
        """深度回调 (后端取帧线程): 直接写深度段 (写者已建好之后)。"""
        dw = self.depth_writers.get(name)
        if dw is not None:
            dw.write(np.asarray(mm)[..., None], t, seq)

    def _note(self, name: str, seq: int, shape, wr: ShmFrameWriter) -> None:
        s = self._stats[name]
        s.seq, s.has_frame, s.shape, s.frames_written = int(seq), True, tuple(shape), wr.frames_written

    def _note_depth(self, name: str, seq: int) -> None:
        s = self._stats[name]
        s.has_depth, s.depth_seq = True, int(seq)

    def _pump_loop(self) -> None:
        """每 poll_s: 兜底轮询新帧 (按 seq 去重, 与回调不重复写) + 刷心跳 + 同步相机断连状态。"""
        while not self._stop.wait(self.poll_s):
            for name, src in list(self.sources.items()):
                wr = self.writers.get(name)
                if wr is None:
                    continue
                try:
                    st = src.read()
                    wr.write(st.value.rgb, st.t_capture, st.seq)
                    self._note(name, st.seq, st.value.rgb.shape, wr)
                    self._stats[name].fps = self._fps[name].add(self.clock.now(), st.seq)
                except CameraError:
                    pass
                except Exception:  # noqa: BLE001 — 泵线程不能死 (心跳停了客户端全断)
                    log.exception("相机服务泵线程: %s 写帧异常", name)
                disc = bool(getattr(src, "disconnected", False))
                if disc != self._stats[name].disconnected:
                    self._say(f"[cam-service] 相机 {name} " + ("断连 (客户端拿到的是最后一帧, 不再前进)" if disc
                                                             else "恢复"))
                self._stats[name].disconnected = disc
                wr.beat(src_disconnected=disc)
                dw = self.depth_writers.get(name)
                if dw is not None:
                    self._pump_depth(name, src, dw, disc)

    def _pump_depth(self, name: str, src, dw: ShmFrameWriter, disc: bool) -> None:
        """深度兜底轮询 (源没有深度回调时, 如测试的 FakeDepthCamera; 按 seq 去重) + 深度段心跳。"""
        try:
            ds = src.read_depth()
            dw.write(np.asarray(ds.value.depth_mm)[..., None], ds.t_capture, ds.seq)  # 回调已写过同 seq -> 跳过
            self._note_depth(name, ds.seq)
            self._stats[name].depth_fps = self._dfps[name].add(self.clock.now(), ds.seq)
        except CameraError:
            pass
        except Exception:  # noqa: BLE001
            log.exception("相机服务泵线程: %s 写深度异常", name)
        dw.beat(src_disconnected=disc)

    # ---- 给预览 ----
    def stats(self) -> list[CamStat]:
        return [CamStat(**vars(self._stats[cc.name])) for cc in self.hw.cameras]

    def latest_rgb(self, name: str) -> np.ndarray | None:
        src = self.sources.get(name)
        if src is None:
            return None
        try:
            return np.asarray(src.read().value.rgb)
        except CameraError:
            return None


# =========================================================================== 预览窗口
def compose_preview(tiles: list[tuple[str, np.ndarray | None, tuple[int, int]]], stats: list[CamStat],
                    footer: str) -> np.ndarray:
    """tiles: [(相机名, RGB 或 None, (h, w) 无帧时的占位尺寸)] 左到右并排原尺寸; 底部每相机一段状态 + 一行 footer。
    -> BGR canvas (无副作用, 便于测试)。"""
    import cv2
    sizes = [(img.shape[0], img.shape[1]) if img is not None else hw for _, img, hw in tiles]
    W = max(1, sum(w for _, w in sizes))
    H = max([h for h, _ in sizes] + [1])
    canvas = np.zeros((H + BAR_H, W, 3), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    by_name = {s.name: s for s in stats}
    x0 = 0
    for (name, img, _), (h, w) in zip(tiles, sizes):
        if img is not None:
            canvas[0:h, x0:x0 + w] = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
            cv2.putText(canvas, name, (x0 + 8, 22), font, 0.6, (255, 255, 255), 2)
        else:
            cv2.putText(canvas, f"{name}: no frame", (x0 + 20, max(30, h // 2)), font, 0.8, (0, 0, 255), 2)
        s = by_name.get(name)
        if s is not None:
            if s.disconnected:
                state, col = "DISCONNECTED", (80, 80, 255)
            elif not s.has_frame:
                state, col = "NO FRAME", (0, 200, 255)
            else:
                state, col = "OK", (120, 255, 120)
            depth = f"  depth {s.depth_fps:4.1f} fps" if s.has_depth else ""
            cv2.putText(canvas, f"{name}  {s.fps:4.1f} fps  seq {s.seq}{depth}  {state}", (x0 + 10, H + 22), font, 0.55,
                        col, 1)
        x0 += w
    cv2.putText(canvas, footer, (10, H + 46), font, 0.45, (200, 200, 200), 1)
    return canvas


class _CvDisplay:
    """cv2 窗口: show(canvas) -> False = 用户要退出 (q / ESC / 点了关窗口)。"""

    def __init__(self, hz: float = PREVIEW_HZ):
        import cv2
        self.cv2 = cv2
        self.period_ms = max(1, int(1000 / max(hz, 1.0)))
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    def show(self, canvas: np.ndarray) -> bool:
        cv2 = self.cv2
        cv2.imshow(WINDOW, canvas)
        k = cv2.waitKey(self.period_ms) & 0xFF
        if k in (ord("q"), ord("Q"), 27):
            return False
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def close(self) -> None:
        try:
            self.cv2.destroyWindow(WINDOW)
        except Exception:  # noqa: BLE001
            pass


def _footer(svc: CameraService) -> str:
    return (f"realstack cam-service  pid {svc.pid}  shm {svc.prefix}<name>  "
            "clients: camera_source=auto picks this up  |  q / ESC / close window = quit")


def run_view(svc: CameraService, display, should_stop: Callable[[], bool]) -> None:
    """主线程预览循环: 直到用户关窗口 / q / ESC, 或 should_stop()。"""
    sizes = {cc.name: (cc.height, cc.width) for cc in svc.hw.cameras}
    while not should_stop():
        tiles = [(cc.name, svc.latest_rgb(cc.name), sizes[cc.name]) for cc in svc.hw.cameras]
        if not display.show(compose_preview(tiles, svc.stats(), _footer(svc))):
            return


# =========================================================================== CLI
def cam_service_main(argv: list[str] | None = None, *, source_factory: SourceFactory | None = None,
                     clock: Clock | None = None, stop_event: threading.Event | None = None,
                     display_factory: Callable[[], object] | None = None,
                     on_ready: Callable[[CameraService], None] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="realstack cam-service",
                                 description="常驻相机服务: 独占 profile 里的全部相机, 帧写共享内存 (其他 realstack "
                                             "程序 camera_source=auto 时自动从这里取), 默认开预览窗口")
    ap.add_argument("--profile", default=DEFAULT_PROFILE, help=f"profile 名或 yaml 路径 (默认 {DEFAULT_PROFILE})")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V",
                    help="点路径覆盖 profile, 如 --set hardware.cam_mapping_file=...")
    ap.add_argument("--no-view", action="store_true", help="不开预览窗口 (只跑服务; Ctrl+C 退出)")
    ap.add_argument("--slots", type=int, default=N_SLOTS_DEFAULT, help=f"每相机共享内存槽数 (>= 3, 默认 {N_SLOTS_DEFAULT})")
    ap.add_argument("--hz", type=float, default=PREVIEW_HZ, help=f"预览刷新频率 (默认 {PREVIEW_HZ:g} = 相机帧率)")
    a = ap.parse_args(argv)
    profile = load_profile(a.profile, [kv for grp in a.overrides for kv in grp])
    hw = profile.hardware
    stop_event = stop_event or threading.Event()
    try:
        msg = None
        if source_factory is None:  # 真相机: 打印将要打开的 index (映射错了一眼能看出来); 映射缺失在这里就报
            from realstack.hw.cameras.mapping import resolve_camera_indices
            uvc = [cc for cc in hw.cameras if not hw.depth_enabled_for(cc.name)]  # 深度相机按序列号, 不查 index
            idx = resolve_camera_indices(hw.model_copy(update={"cameras": uvc})) if uvc else {}
            msg = ("[cam-service] 打开相机: " + ", ".join(
                f"{cc.name}=index {idx[cc.name]}" if cc.name in idx
                else f"{cc.name}=Orbbec SDK v1 序列号 {hw.depth.serials.get(cc.name)} (彩色+深度)" for cc in hw.cameras)
                   + " (DShow 协商 + 预热, 约 3 s)")
        svc = CameraService(hw, clock or MonotonicClock(), source_factory=source_factory, n_slots=a.slots,
                            opening_msg=msg)
        svc.start()
    except ServiceAlreadyRunning as e:
        print(f"[cam-service] {e}")
        return 2
    except KeyboardInterrupt:  # 开相机途中 Ctrl+C: start() 已自行释放
        print("[cam-service] 启动中 Ctrl+C, 已释放")
        return 130
    except (CameraError, ConfigError, ValueError) as e:
        print(f"[cam-service] 启动失败: {e}")
        return 1
    print(f"[cam-service] 就绪 (pid {svc.pid}): " + ", ".join(
        f"{s.name} {s.shape[1]}x{s.shape[0]} -> {segment_name(s.name, svc.prefix)}" for s in svc.stats() if s.shape)
        + "; 其他程序 (run / collect / probe / UI) 默认 camera_source=auto 会自动从这里取帧")
    if on_ready is not None:
        on_ready(svc)
    display = None
    try:
        if a.no_view:
            print("[cam-service] 无预览窗口; Ctrl+C 退出")
            while not stop_event.is_set():
                time.sleep(0.2)  # Windows 上 time.sleep 可被 Ctrl+C 打断 (Event.wait 不行)
        else:
            display = (display_factory or (lambda: _CvDisplay(a.hz)))()
            print("[cam-service] 预览窗口: q / ESC / 关窗口 = 退出 (Ctrl+C 也行)")
            run_view(svc, display, stop_event.is_set)
    except KeyboardInterrupt:
        print("[cam-service] Ctrl+C")
    finally:
        if display is not None:
            display.close()
        svc.stop()
        print("[cam-service] 已退出: 相机 / 共享内存 / 锁已释放")
    return 0

"""Orbbec 相机 (OrbbecSDK v1 / pyorbbecsdk 1.x): 同一设备出 彩色 RGB + 深度 (uint16 mm) + 出厂内参 / 外参。

对标: pyorbbecsdk v1.3.4 examples/depth_color_sync_align_viewer.py (Config.enable_stream 彩色+深度,
     set_align_mode, wait_for_frames 轮询) + multi_device.py (每设备一个 Pipeline, frameset 里分别取 color / depth);
     绑定源码 src/pyorbbecsdk/{pipeline,device,types}.cpp (wait_for_frames 带 gil_scoped_release, stop 不带;
     Device.get_calibration_camera_param_list -> CameraParamList.get_count / get_camera_param);
     语义对齐 OpenCVCamera (hw/cameras/opencv_cam.py): 后台出帧 + 每帧 t_capture + 断连后 read() 仍返回最后一帧。
差异:
  * 2026-11-11 加, 只在 hardware.depth.enabled 且该相机在 hardware.depth.cameras 里时用 (默认不用);
    DaBai DCW (USB PID 0659, OpenNI 协议) 的深度只有 SDK v1 支持 (pyorbbecsdk2 / SDK v2 不认), 而 new_machine
    环境装的是 pyorbbecsdk2 (同名模块 pyorbbecsdk) —— 所以 import 前先按发行包名/版本拒绝 v2, 且 import 只发生在
    open() 里 (本模块在没有 SDK 的环境也能 import, 注册名 "orbbec_v1" 照常可见)。
  * 设备按序列号找 (hardware.depth.serials), 不按 OpenCV index; 彩色也从 SDK 拿 (DCW 彩色同一时刻只能一个消费者:
    这路相机 OpenCV/DSHOW 不再打开)。
  * 取帧 = 自己的守护线程轮询 pipe.wait_for_frames(100 ms), **不用** SDK 帧回调 pipe.start(config, cb)
    (2026-11-12 上机: 回调模式下 open 失败走 _stop_pipeline -> pipe.stop() 永久卡死 —— pybind 的 stop() 持 GIL
    等 SDK 回调线程结束, 回调线程卡在我们的 Python 处理函数里等 GIL; faulthandler 两个栈分别在
    depth_to_mm <- _handle <- _on_frameset 和 _stop_pipeline)。wait_for_frames 在绑定里释放 GIL;
    _stop_pipeline 先置停止事件 + join 取帧线程 (<= 2 s), **然后**才 pipe.stop()。上机独立轮询脚本两台反复起停不卡。
  * 彩色 30 fps 与深度是两条独立的"最新帧": frameset 里彩色到了就发布 (绝不等深度), 深度到了单独发布;
    不默认开 frame_sync (可能把彩色拖到深度帧率)。
  * 时间戳: 彩色 t_capture = 取帧线程拿到 frameset 的时刻 (clock.now(), 同 OpenCV 的 grab 时刻语义, perf_counter 时基);
    深度 t_capture = 同一 frameset 里彩色的 t_capture - (彩色设备时间戳 - 深度设备时间戳) (同一设备时钟, 只用差值,
    |差| > 0.5 s 视为不可信退回收到时刻); 同一设备帧在多个 frameset 里重复出现时按设备时间戳去重。
  * 深度 profile: DCW 深度格式只有 Y11 / Y12 (**没有 Y16**), 依次试 Y11 -> Y12 -> Y16; 不配 = 640x480@30。
    上机 profile 表: 640x480@30, 1024x768@5/10, 640x360@30, 512x384, 480x360, 320x240 ... (没有 640x400)。
    彩色 640x480@30 RGB (设备还有 MJPG/NV12/YUYV/BGRA; RGB 实测可用, 帧格式 RGB888)。
  * 对齐 (hardware.depth.align): none (默认) = 不让 SDK 对齐, 发布深度传感器原始帧, meta depth_aligned_to="depth";
    hw = 硬件 D2C, DCW 只支持 16:9 彩色 (640x360 一类) —— 4:3 彩色下 SDK 打 "Get supported D2C profile is null!"
    且深度**没对齐** (却照样 640x480, 尺寸检查看不出来), 所以 hw + 非 16:9 彩色在 open() 起流前就 CameraError;
    sw = 软件 D2C (保留, 未上机验证)。hw / sw: 首帧后深度尺寸必须 == 彩色 (不静默缩放)。
  * 内参: pipe.get_camera_param() 在 DCW 上是 NaN -> 改读出厂标定列表 device.get_calibration_camera_param_list()
    (DCW 9 条; 每条 rgb/depth 内参 + 畸变 + transform rot 3x3 / transform 3 (mm); RGB 内参各条相同, 640x360)。
    见 calib_to_meta: depth_K 取深度内参分辨率 == 运行中深度 profile 的那条; color_K_native_16x9; T_color_depth
    (4x4, 米); 640x480 彩色的 K 暂为 None (4:3 是 16:9 的水平裁剪, 待上机核对)。fx<=0 / 非有限 -> 跳过该条。
  * 深度单位: SDK 原始值 * get_depth_scale() = mm, 统一存 uint16 mm (0 = 无效)。
  * open(): 等首个彩色帧 (<= first_frame_timeout_s) 和首个深度帧 (<= first_depth_timeout_s); 之后看门狗:
    彩色 > frame_timeout_s 没来 -> disconnected=True, 每 reconnect_interval 重建 pipeline。
  * sdk 参数可注入 (测试用假 SDK, 见 tests/test_orbbec_depth.py), 缺省 = load_sdk()。
"""
from __future__ import annotations

import logging
import math
import threading
from typing import Any, Callable

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import CameraError
from realstack.core.types import DepthImage, Image, Stamped
from realstack.hw.base import camera_registry
from realstack.hw.cameras.depth_register import DCW_640x480_IN_640x360, color_k_4x3_measured

log = logging.getLogger(__name__)

FIRST_FRAME_TIMEOUT_S = 3.0
FIRST_DEPTH_TIMEOUT_S = 5.0     # 深度起流比彩色慢, 多给点
FRAME_TIMEOUT_S = 1.0           # 彩色这么久没来 = 断连 (同 shm HEARTBEAT_STALE_S 量级)
RECONNECT_INTERVAL_S = 1.0
DEV_TS_TRUST_S = 0.5            # 彩色/深度设备时间戳差超过这个就不信
WAIT_FRAMES_MS = 100            # 取帧线程每次 wait_for_frames 的超时 = 停止响应粒度
READER_JOIN_S = 2.0             # _stop_pipeline 等取帧线程退出的上限 (之后才 pipe.stop())
DEPTH_FORMATS = ("Y11", "Y12", "Y16")  # DCW 只有 Y11/Y12; Y16 给别的型号兜底
DEFAULT_DEPTH_WH = (640, 480)
DEFAULT_DEPTH_FPS = 30

ENV_HINT = ("DaBai DCW 深度只有 OrbbecSDK v1 支持: 用 orbbec_v1 conda 环境起相机服务 "
            "(D:\\anaconda\\envs\\orbbec_v1\\python.exe -m realstack cam-service --set hardware.depth.enabled=true), "
            "其他程序照旧在 new_machine 环境从共享内存取帧; 见 docs/orbbec_depth_design.md")

DepthCallback = Callable[[np.ndarray, float, int], None]


class SdkUnavailable(CameraError):
    pass


def sdk_distribution() -> tuple[str, str] | None:
    """提供 `pyorbbecsdk` 模块的发行包 (名, 版本) —— 只读元数据, 不 import (不加载 SDK DLL)。没有 -> None。"""
    from importlib import metadata
    try:
        dists = metadata.packages_distributions().get("pyorbbecsdk", [])
    except Exception:  # noqa: BLE001
        dists = []
    for d in dists:
        try:
            return d, metadata.version(d)
        except Exception:  # noqa: BLE001
            return d, "?"
    return None


def check_sdk_v1(dist: tuple[str, str] | None) -> None:
    """拒绝 pyorbbecsdk2 / 2.x (DCW 深度不支持)。dist=None (源码编译放 PYTHONPATH, 无元数据) -> 放行。"""
    if dist is None:
        return
    name, ver = dist
    major = ver.split(".", 1)[0]
    if name.lower().replace("_", "-") == "pyorbbecsdk2" or (major.isdigit() and int(major) >= 2):
        raise SdkUnavailable(f"当前 Python 环境的 pyorbbecsdk 是 {name} {ver} (SDK v2), DaBai DCW 深度要 v1; {ENV_HINT}")


def load_sdk():
    """-> pyorbbecsdk (v1) 模块。不可用 -> SdkUnavailable (CameraError)。"""
    check_sdk_v1(sdk_distribution())
    try:
        import pyorbbecsdk as ob  # noqa: PLC0415 — 故意延迟: 本模块在无 SDK 环境也要能 import
    except Exception as e:  # noqa: BLE001 — ImportError / DLL 加载失败
        raise SdkUnavailable(f"import pyorbbecsdk 失败: {e!r}; {ENV_HINT}") from e
    return ob


# =========================================================================== 纯函数 (可单测)
def color_to_rgb(frame, ob) -> np.ndarray | None:
    """SDK 彩色帧 -> (H,W,3) uint8 RGB (连续内存); 不认识的格式 -> None。"""
    import cv2
    w, h = int(frame.get_width()), int(frame.get_height())
    fmt = frame.get_format()
    data = np.asarray(frame.get_data(), dtype=np.uint8).reshape(-1)
    F = ob.OBFormat
    if fmt == F.RGB:
        return np.ascontiguousarray(data[: h * w * 3].reshape(h, w, 3))
    if fmt == F.BGR:
        return np.ascontiguousarray(data[: h * w * 3].reshape(h, w, 3)[..., ::-1])
    if fmt == F.MJPG:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return None if bgr is None else np.ascontiguousarray(bgr[..., ::-1])
    if fmt == F.YUYV:
        return cv2.cvtColor(data[: h * w * 2].reshape(h, w, 2), cv2.COLOR_YUV2RGB_YUY2)
    if hasattr(F, "UYVY") and fmt == F.UYVY:
        return cv2.cvtColor(data[: h * w * 2].reshape(h, w, 2), cv2.COLOR_YUV2RGB_UYVY)
    return None


def depth_to_mm(frame) -> np.ndarray | None:
    """SDK 深度帧 -> (H,W) uint16 mm (原始值 * depth_scale, 四舍五入, 截到 uint16); 数据不够 W*H 个 uint16
    (例如 SDK 没把 Y11/Y12 解包) -> None。"""
    w, h = int(frame.get_width()), int(frame.get_height())
    raw = np.frombuffer(np.asarray(frame.get_data(), dtype=np.uint8).tobytes(), dtype="<u2")
    if raw.size < w * h:
        return None
    raw = raw[: w * h].reshape(h, w)
    scale = float(frame.get_depth_scale())
    if scale == 1.0:
        return raw.astype(np.uint16, copy=True)
    return np.clip(np.rint(raw.astype(np.float32) * np.float32(scale)), 0, 65535).astype(np.uint16)


def _dev_ts_us(frame) -> float | None:
    for name, mul in (("get_timestamp_us", 1.0), ("get_timestamp", 1000.0)):
        fn = getattr(frame, name, None)
        if fn is None:
            continue
        try:
            v = float(fn()) * mul
        except Exception:  # noqa: BLE001
            continue
        if v > 0:
            return v
    return None


def depth_host_time(t_color_host: float | None, color_dev_us: float | None, depth_dev_us: float | None,
                    t_arrival: float) -> float:
    """深度帧在本机 perf_counter 时基下的采集时刻 (见模块 docstring)。"""
    if t_color_host is None or color_dev_us is None or depth_dev_us is None:
        return t_arrival
    dt = (color_dev_us - depth_dev_us) * 1e-6
    if abs(dt) > DEV_TS_TRUST_S:
        return t_arrival
    return t_color_host - dt


def _intr(i) -> dict:
    return {k: float(getattr(i, k)) for k in ("fx", "fy", "cx", "cy", "width", "height")}


def _dist(d) -> dict:
    return {k: float(getattr(d, k)) for k in ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2")}


def intr_valid(i: dict | None) -> bool:
    """出厂内参可用: 全部有限, fx/fy > 0, 分辨率 > 0 (DCW 的 get_camera_param() 是 NaN; 列表里也可能有空条目)。"""
    return (i is not None and all(math.isfinite(v) for v in i.values())
            and i["fx"] > 0 and i["fy"] > 0 and i["width"] > 0 and i["height"] > 0)


def _wh(i: dict | None) -> tuple[int, int] | None:
    if i is None or not all(math.isfinite(i[k]) for k in ("width", "height")):
        return None
    return int(i["width"]), int(i["height"])


def K_of(i: dict) -> list[list[float]]:
    return [[i["fx"], 0.0, i["cx"]], [0.0, i["fy"], i["cy"]], [0.0, 0.0, 1.0]]


def scale_K(intr: dict, width: int, height: int) -> tuple[list[list[float]] | None, str]:
    """标定分辨率的内参 -> 实际出图分辨率的 3x3 K。同分辨率原样; 同宽高比按比例缩放; 宽高比不同 -> (None, 原因)。"""
    cw, ch = float(intr["width"]), float(intr["height"])
    if cw <= 0 or ch <= 0:
        return None, f"内参分辨率非法 {cw}x{ch}"
    sx, sy = width / cw, height / ch
    if abs(sx - sy) > 0.01 * max(sx, sy):
        return None, f"内参分辨率 {cw:g}x{ch:g} 与出图 {width}x{height} 宽高比不同, 不能缩放 (要上机核对)"
    K = [[intr["fx"] * sx, 0.0, intr["cx"] * sx], [0.0, intr["fy"] * sy, intr["cy"] * sy], [0.0, 0.0, 1.0]]
    return K, ("ok" if (sx, sy) == (1.0, 1.0) else f"按 {sx:g} 缩放自 {cw:g}x{ch:g}")


def T_color_depth_of(tr) -> list[list[float]] | None:
    """OBD2CTransform (深度系 -> 彩色系: p_color = rot @ p_depth + transform, transform 单位 mm) -> 4x4 (平移换成米)。
    非有限 / rot 不是旋转矩阵 (全 0 之类) -> None。"""
    try:
        R = np.asarray(tr.rot, np.float64).reshape(3, 3)
        t = getattr(tr, "transform", None)
        if t is None:
            t = tr.trans
        t = np.asarray(t, np.float64).reshape(3)
    except Exception:  # noqa: BLE001
        return None
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        return None
    if not np.allclose(R @ R.T, np.eye(3), atol=0.05) or abs(np.linalg.det(R) - 1.0) > 0.05:
        return None
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t * 1e-3
    return T.tolist()


def _try(fn, obj, attr):
    try:
        return fn(getattr(obj, attr))
    except Exception:  # noqa: BLE001
        return None


def _finite_or_none(d: dict | None) -> dict | None:
    return d if d is not None and all(math.isfinite(v) for v in d.values()) else None


def read_calibration_list(dev) -> list:
    """device.get_calibration_camera_param_list() (SDK v1 CameraParamList) -> [OBCameraParam, ...] (DCW: 9 条)。"""
    lst = dev.get_calibration_camera_param_list()
    n = int(lst.get_count()) if hasattr(lst, "get_count") else len(lst)
    return [lst.get_camera_param(i) for i in range(n)]


def calib_to_meta(params: list, color_wh: tuple[int, int], depth_profile_wh: tuple[int, int],
                  depth_aligned_to_color: bool) -> dict:
    """出厂标定列表 (OBCameraParam 若干条) -> camera_meta 的内参 / 外参部分 (可 JSON 化)。
    color_wh = 实际彩色出图; depth_profile_wh = 运行中的深度 profile 分辨率 (选深度内参用)。
      K / K_note:             实际彩色流的 3x3 (出厂 RGB 内参同宽高比才缩放, 否则 None + 原因)
      color_K_native_16x9 (+ color_intrinsic_native_16x9 / color_distortion_native_16x9): 出厂 RGB 内参原样
      depth_K / depth_K_note: 发布出去的深度图的 3x3 —— 原始深度 (align none) = 深度内参分辨率 == profile 的那条;
                              已对齐到彩色 (hw / sw) = K
      depth_intrinsic / depth_distortion / calib_index: 选中那条的原始深度内参
      T_color_depth:          4x4, 深度系 -> 彩色系, 米 (选中那条; 它无效则第一条有效的)
    无效条目 (NaN / fx<=0 / rot 非旋转) 跳过; calib_entries 记每条的分辨率与有效性, 便于上机排查。"""
    w, h = int(color_wh[0]), int(color_wh[1])
    dpw, dph = int(depth_profile_wh[0]), int(depth_profile_wh[1])
    es = [{"rgb": _try(_intr, p, "rgb_intrinsic"), "rgb_dist": _finite_or_none(_try(_dist, p, "rgb_distortion")),
           "depth": _try(_intr, p, "depth_intrinsic"),
           "depth_dist": _finite_or_none(_try(_dist, p, "depth_distortion")),
           "T": _try(T_color_depth_of, p, "transform")} for p in params]
    out: dict = {"calib_source": "device.get_calibration_camera_param_list", "calib_count": len(es),
                 "calib_entries": [{"index": k, "rgb_wh": _wh(e["rgb"]), "depth_wh": _wh(e["depth"]),
                                    "rgb_ok": intr_valid(e["rgb"]), "depth_ok": intr_valid(e["depth"]),
                                    "T_ok": e["T"] is not None} for k, e in enumerate(es)]}
    # ---- 彩色: 各条 RGB 内参相同 (DCW: 640x360), 取第一条有效的
    rgb = next((e for e in es if intr_valid(e["rgb"])), None)
    if rgb is None:
        out.update({"K": None, "K_note": "出厂标定列表里没有有效的 RGB 内参", "color_distortion": None,
                    "color_K_native_16x9": None, "color_intrinsic_native_16x9": None,
                    "color_distortion_native_16x9": None})
    else:
        ci = rgb["rgb"]
        K, note = scale_K(ci, w, h)
        cw, ch = _wh(ci)
        if K is None and (w, h) == (640, 480) and (cw, ch) == (640, 360):
            K = color_k_4x3_measured(np.asarray(K_of(ci), dtype=np.float64)).tolist()
            s_, tx_, ty_ = DCW_640x480_IN_640x360
            note = (f"measured: DCW 640x480 <- 640x360 x{s_:g} (+{tx_:g}, +{ty_:g} px), SIFT 2026-11-12 两台 rms 0.4 px; "
                    "手眼标定时用 ChArUco 复核")
        if K is None:
            why = ("4:3 is a horizontal crop of 16:9" if w * 3 == h * 4 and cw * 9 == ch * 16
                   else f"出厂 RGB 内参是 {cw}x{ch}, 宽高比不同")
            note = f"{w}x{h} color K pending verification ({why}); 出厂内参见 color_K_native_16x9"
        out.update({"K": K, "K_note": note, "color_distortion": rgb["rgb_dist"] if K is not None else None,
                    "color_K_native_16x9": K_of(ci), "color_intrinsic_native_16x9": ci,
                    "color_distortion_native_16x9": rgb["rgb_dist"]})
    # ---- 深度: 深度内参分辨率 == 运行中的深度 profile
    k_dep = next((k for k, e in enumerate(es) if intr_valid(e["depth"]) and _wh(e["depth"]) == (dpw, dph)), None)
    dep = None if k_dep is None else es[k_dep]
    out.update({"calib_index": k_dep, "depth_intrinsic": None if dep is None else dep["depth"],
                "depth_distortion": None if dep is None else dep["depth_dist"]})
    if depth_aligned_to_color:
        out.update({"depth_K": out["K"], "depth_K_note": "深度已对齐到彩色: 同彩色 K"})
    elif dep is None:
        have = sorted({_wh(e["depth"]) for e in es if intr_valid(e["depth"])})
        out.update({"depth_K": None, "depth_K_note": f"出厂标定列表里没有深度 {dpw}x{dph} 的有效内参 (有效的: {have})"})
    else:
        out.update({"depth_K": K_of(dep["depth"]), "depth_K_note": f"ok (出厂标定第 {k_dep} 条, 深度 {dpw}x{dph})"})
    # ---- 外参: 深度 -> 彩色 (物理上与分辨率无关)
    T, src = (dep["T"], k_dep) if dep is not None and dep["T"] is not None else \
        next(((e["T"], k) for k, e in enumerate(es) if e["T"] is not None), (None, None))
    out.update({"T_color_depth": T,
                "T_color_depth_note": "出厂标定列表里没有有效的 transform" if T is None
                else f"出厂标定第 {src} 条; p_color = T @ p_depth, 米"})
    return out


def _profile_dict(p) -> dict:
    out = {}
    for k in ("width", "height", "fps", "format"):
        fn = getattr(p, f"get_{k}", None)
        try:
            v = fn() if fn is not None else None
        except Exception:  # noqa: BLE001
            v = None
        out[k] = v if isinstance(v, (int, float)) or v is None else str(v)
    return out


# =========================================================================== 相机
@camera_registry.register("orbbec_v1")
class OrbbecV1Camera:
    COLOR_FORMATS = ("RGB", "MJPG", "YUYV")  # 依次试; RGB 免解码

    def __init__(self, name: str | None = None, cfg=None, clock: Clock | None = None, hw=None, *,
                 serial: str | None = None, depth_cfg=None, sdk: Any = None,
                 on_frame: Callable[[np.ndarray, float, int], None] | None = None,
                 on_depth: DepthCallback | None = None,
                 first_frame_timeout_s: float = FIRST_FRAME_TIMEOUT_S,
                 first_depth_timeout_s: float = FIRST_DEPTH_TIMEOUT_S,
                 frame_timeout_s: float = FRAME_TIMEOUT_S, reconnect_interval: float = RECONNECT_INTERVAL_S, **_):
        self.cfg = cfg
        self.name = name or cfg.name
        self.clock = clock or MonotonicClock()
        self._hw = hw
        if depth_cfg is None and hw is not None:
            depth_cfg = hw.depth
        if depth_cfg is None:
            from realstack.config.schema import DepthCfg
            depth_cfg = DepthCfg()
        self.depth_cfg = depth_cfg
        self.serial = serial or depth_cfg.serials.get(self.name)
        self._sdk = sdk
        self._on_frame = on_frame
        self._on_depth = on_depth
        self._first_frame_timeout_s = float(first_frame_timeout_s)
        self._first_depth_timeout_s = float(first_depth_timeout_s)
        self._frame_timeout_s = float(frame_timeout_s)
        self._reconnect_interval = float(reconnect_interval)
        self._lock = threading.Lock()
        self._first = threading.Event()
        self._first_depth = threading.Event()
        self._stop = threading.Event()                       # 看门狗
        self._watchdog: threading.Thread | None = None
        self._pipe = None
        self._reader: threading.Thread | None = None         # 取帧线程 (每个 pipeline 一个)
        self._reader_stop: threading.Event | None = None     # 它的停止事件
        self._profiles = None
        self._last: tuple[np.ndarray, float, int] | None = None        # (rgb, t, seq)
        self._last_depth: tuple[np.ndarray, float, int] | None = None  # (mm, t, seq)
        self._seq = 0
        self._dseq = 0
        self._last_color_dev: float | None = None
        self._last_depth_dev: float | None = None
        self._t_last_color: float | None = None
        self._meta: dict | None = None
        self.drop_count = 0
        self.depth_drop_count = 0
        self.depth_shape_mismatch = 0
        self.callback_errors = 0      # frameset 处理异常 (取帧线程里, 只计数)
        self.read_errors = 0          # wait_for_frames 抛异常
        self.on_frame_errors = 0
        self.reconnect_attempts = 0
        self.reconnect_success_count = 0
        self.disconnected = False

    def set_depth_callback(self, cb: DepthCallback | None) -> None:
        """相机服务用: 深度帧到了在取帧线程里直接推 (同 on_frame)。"""
        self._on_depth = cb

    @property
    def aligned(self) -> bool:
        """深度是否让 SDK 对齐到彩色 (align hw / sw); none = 原始深度 (深度传感器坐标系)。"""
        return self.depth_cfg.align in ("hw", "sw")

    # ---- lifecycle ----
    def _ob(self):
        if self._sdk is None:
            self._sdk = load_sdk()
        return self._sdk

    def _color_whf(self) -> tuple[int, int, int]:
        c = self.cfg
        return (int(c.width), int(c.height), int(c.fps)) if c is not None else (640, 480, 30)

    def _depth_whf(self) -> tuple[int, int, int]:
        d = self.depth_cfg
        if d.depth_width is None and d.depth_height is None:
            w, h = DEFAULT_DEPTH_WH
        else:  # 只给了一维: 另一维传 0 (SDK v1 的 ANY)
            w, h = d.depth_width or 0, d.depth_height or 0
        return int(w), int(h), int(d.depth_fps or DEFAULT_DEPTH_FPS)

    def _check_align(self) -> None:
        """align=hw 要 16:9 彩色 (DCW 硬件 D2C 的限制); 起流之前就拦 (4:3 下 SDK 不对齐也不报错, 深度尺寸照样对得上)。"""
        if self.depth_cfg.align != "hw":
            return
        w, h, _ = self._color_whf()
        if w * 9 != h * 16:
            raise CameraError(
                f"相机 '{self.name}': hardware.depth.align=hw 但彩色是 {w}x{h} (不是 16:9)。DaBai DCW 硬件 D2C 只支持 "
                "16:9 彩色 (640x360 一类); 4:3 彩色时 SDK 只打一行 'Get supported D2C profile is null!', 深度不会对齐 "
                "(尺寸却照样 640x480)。要硬件对齐就把这路彩色设成 640x360 (hardware.cameras[].width/height), "
                "否则用 align=none (默认: 原始深度 + depth_K / T_color_depth)")

    def _find_device(self, ob):
        if not self.serial:
            raise CameraError(f"相机 '{self.name}' (orbbec_v1) 没给序列号: hardware.depth.serials.{self.name}=...")
        ctx = ob.Context()
        devs = ctx.query_devices()
        n = int(devs.get_count())
        serials = []
        for i in range(n):
            try:
                s = str(devs.get_device_serial_number_by_index(i) or "")
            except Exception:  # noqa: BLE001
                s = ""
            if s == self.serial:
                return devs.get_device_by_index(i)
            if not s:
                # 2026-11-12 上机: 两台 DaBai DCW (OpenNI 协议) 时枚举出 ['CHADB420053', ''] —— 第二台的序列号
                # 要先建 device 才读得到 (SDK 日志 "SN/ID: ,"), get_device_by_serial_number 也找不到它
                try:
                    dev = devs.get_device_by_index(i)
                    s = str(dev.get_device_info().get_serial_number())
                    if s == self.serial:
                        return dev
                    del dev
                except Exception as e:  # noqa: BLE001
                    s = f"?(index {i}: {e!r:.80})"
            serials.append(s)
        raise CameraError(f"相机 '{self.name}': 找不到序列号 {self.serial} 的 Orbbec 设备 (SDK 看到 {n} 台: "
                          f"{serials}); 设备被别的进程占着 (OpenCV / 旧 cam-service) 时也会这样")

    def _color_profile(self, ob, pipe):
        plist = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        w, h, fps = self._color_whf()
        errs = []
        for f in self.COLOR_FORMATS:
            fmt = getattr(ob.OBFormat, f, None)
            if fmt is None:
                continue
            try:
                return plist.get_video_stream_profile(int(w), int(h), fmt, int(fps))
            except Exception as e:  # noqa: BLE001 — SDK 没这个 profile 抛 OBError
                errs.append(f"{f}: {e}")
        raise CameraError(f"相机 '{self.name}': SDK 没有 {w}x{h}@{fps} 的彩色 profile ({'; '.join(errs)})")

    def _depth_profile(self, ob, pipe):
        """深度 profile: 请求的 (或默认 640x480@30) 尺寸 / 帧率, 格式依次试 Y11 -> Y12 -> Y16 (DCW 没有 Y16)。"""
        plist = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        w, h, fps = self._depth_whf()
        errs = []
        for f in DEPTH_FORMATS:
            fmt = getattr(ob.OBFormat, f, None)
            if fmt is None:
                continue
            try:
                return plist.get_video_stream_profile(w, h, fmt, fps)
            except Exception as e:  # noqa: BLE001
                errs.append(f"{f}: {e}")
        raise CameraError(f"相机 '{self.name}': SDK 没有深度 profile {w}x{h}@{fps} (试了 {'/'.join(DEPTH_FORMATS)}: "
                          f"{'; '.join(errs)}); DCW 有 640x480@30、1024x768@5/10、640x360@30、512x384、480x360、"
                          "320x240 等 (Y11/Y12), 用 hardware.depth.depth_width/depth_height/depth_fps 指定")

    def _align_mode(self, ob):
        M = ob.OBAlignMode
        a = self.depth_cfg.align
        if a == "hw":
            return M.HW_MODE
        if a == "sw":
            return M.SW_MODE
        return getattr(M, "DISABLE", None)  # none: 显式关 (SDK 缺省本来也是关)

    def _start_pipeline(self) -> None:
        ob = self._ob()
        dev = self._find_device(ob)
        pipe = ob.Pipeline(dev)
        config = ob.Config()
        cp = self._color_profile(ob, pipe)
        dp = self._depth_profile(ob, pipe)
        config.enable_stream(cp)
        config.enable_stream(dp)
        mode = self._align_mode(ob)
        if mode is not None:
            config.set_align_mode(mode)
        if self.depth_cfg.frame_sync:
            pipe.enable_frame_sync()
        try:
            pipe.start(config)  # 故意不传帧回调: 回调模式下 pipe.stop() 会死锁 (见模块 docstring)
        except Exception as e:  # noqa: BLE001
            raise CameraError(f"相机 '{self.name}' (序列号 {self.serial}) pipeline.start 失败: {e!r} "
                              f"(彩色 {_profile_dict(cp)}, 深度 {_profile_dict(dp)}, 对齐 {self.depth_cfg.align})") from e
        stop = threading.Event()
        reader = threading.Thread(target=self._read_loop, args=(pipe, stop), daemon=True,
                                  name=f"Orbbec[{self.name}].reader")
        self._pipe, self._reader, self._reader_stop = pipe, reader, stop
        self._profiles = (cp, dp, dev)
        reader.start()

    def _stop_pipeline(self) -> None:
        """先停取帧线程并 join (<= READER_JOIN_S), 然后才 pipe.stop() —— 顺序不能反 (见模块 docstring)。"""
        pipe, self._pipe = self._pipe, None
        reader, self._reader = self._reader, None
        stop, self._reader_stop = self._reader_stop, None
        if stop is not None:
            stop.set()
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=READER_JOIN_S)
            if reader.is_alive():
                log.warning("相机 '%s' 取帧线程 %.1fs 内没退出 (卡在 SDK 里?), 照样 pipeline.stop", self.name,
                            READER_JOIN_S)
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:  # noqa: BLE001
                log.exception("相机 '%s' pipeline.stop 失败", self.name)

    def open(self) -> None:
        if self._watchdog is not None:
            return
        self._check_align()
        with self._lock:
            self._last = self._last_depth = None
            self._last_color_dev = self._last_depth_dev = None
        self._first.clear()
        self._first_depth.clear()
        self.disconnected = False
        self._start_pipeline()
        try:
            if not self._first.wait(self._first_frame_timeout_s):
                raise CameraError(f"相机 '{self.name}' (orbbec_v1 {self.serial}) {self._first_frame_timeout_s:.1f}s "
                                  "内没有出第一帧彩色")
            if not self._first_depth.wait(self._first_depth_timeout_s):
                raise CameraError(f"相机 '{self.name}' (orbbec_v1 {self.serial}) {self._first_depth_timeout_s:.1f}s "
                                  f"内没有出第一帧深度 (深度 profile 不被支持 / 对齐 {self.depth_cfg.align} 没生效? "
                                  f"丢弃的深度帧 {self.depth_drop_count})")
            with self._lock:
                rgb, dm = self._last[0], self._last_depth[0]
            if self.aligned and dm.shape != rgb.shape[:2]:
                raise CameraError(f"相机 '{self.name}': 对齐后深度 {dm.shape[1]}x{dm.shape[0]} != 彩色 "
                                  f"{rgb.shape[1]}x{rgb.shape[0]} (D2C 没生效; 换 depth profile 或 align=none)")
            self._meta = self._build_meta(rgb.shape[1], rgb.shape[0], dm.shape[1], dm.shape[0])
        except BaseException:
            self._stop_pipeline()
            raise
        self._stop.clear()
        self._watchdog = threading.Thread(target=self._watch, daemon=True, name=f"Orbbec[{self.name}].watchdog")
        self._watchdog.start()

    def close(self) -> None:
        self._stop.set()
        if self._watchdog is not None:
            self._watchdog.join(timeout=READER_JOIN_S + 2.0)  # 看门狗可能正在 _stop_pipeline (join 取帧线程)
            self._watchdog = None
        self._stop_pipeline()

    # ---- read ----
    def read(self) -> Stamped[Image]:
        with self._lock:
            last = self._last
        if last is None:
            raise CameraError(f"相机 '{self.name}' (orbbec_v1) 还没有任何帧")
        rgb, t, seq = last
        return Stamped(Image(rgb, self.name), t_capture=t, t_receive=self.clock.now(), seq=seq)

    def read_depth(self) -> Stamped[DepthImage]:
        """最新深度 (uint16 mm; align none = 深度传感器原始帧, hw/sw = 对齐到彩色, 见 camera_meta 的
        depth_aligned_to); 从未有 -> CameraError。深度帧率可能低于彩色: 连续调用常拿到同一 seq。"""
        with self._lock:
            last = self._last_depth
        if last is None:
            raise CameraError(f"相机 '{self.name}' (orbbec_v1) 还没有任何深度帧")
        mm, t, seq = last
        return Stamped(DepthImage(mm, self.name), t_capture=t, t_receive=self.clock.now(), seq=seq)

    def camera_meta(self) -> dict | None:
        return None if self._meta is None else dict(self._meta)

    def _build_meta(self, w: int, h: int, dw: int, dh: int) -> dict:
        cp, dp, dev = self._profiles
        aligned = self.aligned
        meta: dict = {"backend": "orbbec_v1", "camera": self.name, "serial": self.serial,
                      "align": self.depth_cfg.align, "frame_sync": bool(self.depth_cfg.frame_sync),
                      "depth_unit": "mm", "depth_scale_m": 0.001,
                      "depth_aligned_to": "color" if aligned else "depth",
                      "width": int(w), "height": int(h), "depth_width": int(dw), "depth_height": int(dh),
                      "color_profile": _profile_dict(cp), "depth_profile": _profile_dict(dp),
                      "extrinsic": None}  # 手眼标定 (T_base_cam / T_tcp_cam) 以后由标定文件填, 不在这里猜
        dist = sdk_distribution()
        meta["sdk"] = None if dist is None else f"{dist[0]} {dist[1]}"
        try:
            info = dev.get_device_info()
            meta["device"] = {"name": str(info.get_name()), "pid": int(info.get_pid()),
                              "firmware": str(info.get_firmware_version())}
        except Exception:  # noqa: BLE001
            meta["device"] = None
        pd = meta["depth_profile"]
        prof_wh = ((int(pd["width"]), int(pd["height"])) if isinstance(pd["width"], (int, float))
                   and isinstance(pd["height"], (int, float)) else (int(dw), int(dh)))
        try:
            meta.update(calib_to_meta(read_calibration_list(dev), (w, h), prof_wh, aligned))
        except Exception as e:  # noqa: BLE001 — 内参拿不到不挡出图, 但要让下游看得见
            log.warning("相机 '%s' 读出厂标定列表失败: %r", self.name, e)
            why = f"get_calibration_camera_param_list 失败: {e!r}"
            meta.update({"K": None, "K_note": why, "depth_K": None, "depth_K_note": why, "T_color_depth": None})
        return meta

    # ---- 取帧线程 ----
    def _read_loop(self, pipe, stop: threading.Event) -> None:
        """自己的取帧线程 (不是 SDK 回调线程): wait_for_frames 在绑定里释放 GIL, 超时返回 None;
        stop 置位后最多再过一个 WAIT_FRAMES_MS 就退出。"""
        while not stop.is_set():
            try:
                frames = pipe.wait_for_frames(WAIT_FRAMES_MS)
            except Exception:  # noqa: BLE001 — SDK 抛 OBError (设备掉了等): 计数, 歇一下; 断连由看门狗判
                self.read_errors += 1
                if self.read_errors == 1:
                    log.exception("相机 '%s' (orbbec_v1) wait_for_frames 异常 (之后同类只计数)", self.name)
                stop.wait(WAIT_FRAMES_MS / 1000.0)
                continue
            if frames is None or stop.is_set():
                continue
            self._on_frameset(frames)

    def _on_frameset(self, frames) -> None:
        try:
            self._handle(frames)
        except Exception:  # noqa: BLE001 — 取帧线程里抛出去就停了, 只计数
            self.callback_errors += 1
            if self.callback_errors == 1:
                log.exception("相机 '%s' (orbbec_v1) frameset 处理异常 (之后同类只计数)", self.name)

    def _handle(self, frames) -> None:
        if frames is None:
            return
        t = self.clock.now()
        ob = self._sdk
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        t_color = None
        c_dev = None
        if color is not None:
            c_dev = _dev_ts_us(color)
            if c_dev is None or c_dev != self._last_color_dev:
                rgb = color_to_rgb(color, ob)
                if rgb is None:
                    self.drop_count += 1
                else:
                    self._last_color_dev = c_dev
                    t_color = t
                    self._publish_color(rgb, t)
            else:
                t_color = self._t_last_color  # 同一彩色帧重复出现在本 frameset: 用它当初的时刻对深度
        if depth is not None:
            d_dev = _dev_ts_us(depth)
            if d_dev is not None and d_dev == self._last_depth_dev:
                return
            mm = depth_to_mm(depth)
            if mm is None:
                self.depth_drop_count += 1
                if self.depth_drop_count == 1:
                    log.warning("相机 '%s' 深度帧数据不够 W*H 个 uint16 (格式 %s, %sx%s, %d 字节): 丢弃 (之后只计数)",
                                self.name, depth.get_format(), depth.get_width(), depth.get_height(),
                                np.asarray(depth.get_data()).nbytes)
                return
            self._last_depth_dev = d_dev
            self._publish_depth(mm, depth_host_time(t_color, c_dev, d_dev, t))

    def _publish_color(self, rgb: np.ndarray, t: float) -> None:
        self._seq += 1
        with self._lock:
            self._last = (rgb, t, self._seq)
            self._t_last_color = t
        self._first.set()
        if self._on_frame is not None:
            try:
                self._on_frame(rgb, t, self._seq)
            except Exception:  # noqa: BLE001
                self.on_frame_errors += 1
                if self.on_frame_errors == 1:
                    log.exception("相机 '%s' on_frame 回调异常 (之后同类只计数)", self.name)

    def _publish_depth(self, mm: np.ndarray, t: float) -> None:
        if self.aligned:
            with self._lock:
                last = self._last
            if last is not None and mm.shape != last[0].shape[:2]:
                self.depth_shape_mismatch += 1
        self._dseq += 1
        with self._lock:
            self._last_depth = (mm, t, self._dseq)
        self._first_depth.set()
        cb = self._on_depth
        if cb is not None:
            try:
                cb(mm, t, self._dseq)
            except Exception:  # noqa: BLE001
                self.on_frame_errors += 1
                if self.on_frame_errors == 1:
                    log.exception("相机 '%s' on_depth 回调异常 (之后同类只计数)", self.name)

    # ---- 看门狗 ----
    def _watch(self) -> None:
        next_try = 0.0
        while not self._stop.wait(0.05):
            now = self.clock.now()
            with self._lock:
                t_last = self._t_last_color
            stale = t_last is None or (now - t_last) > self._frame_timeout_s
            if not stale:
                self.disconnected = False
                continue
            if not self.disconnected:
                self.disconnected = True
                next_try = now + self._reconnect_interval
                log.warning("相机 '%s' (orbbec_v1) %.1fs 没出彩色帧: 断连, 每 %.1fs 重建 pipeline", self.name,
                            self._frame_timeout_s, self._reconnect_interval)
                continue
            if now < next_try:
                continue
            # 重建后给新 pipeline 至少 frame_timeout 出帧再判下一次; disconnected 要等真来了新彩色帧才清
            next_try = now + max(self._reconnect_interval, self._frame_timeout_s)
            self.reconnect_attempts += 1
            self._stop_pipeline()
            if self._stop.is_set():  # close() 正在等我们: 别再起新 pipeline
                return
            try:
                self._start_pipeline()
            except Exception as e:  # noqa: BLE001
                log.info("相机 '%s' 重连失败: %r", self.name, e)
                continue
            self.reconnect_success_count += 1

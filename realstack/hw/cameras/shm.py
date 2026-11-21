"""相机帧共享内存通道: 常驻相机服务 (唯一写者) -> 任意多个进程 (读者), 只传"最新一帧"。

对标: ROS 2 image_transport / iceoryx (Fast-DDS 共享内存传输): 发布者写进预分配的槽, 订阅者按发布索引取, 不序列化;
     Linux 内核 seqlock (vDSO 时间页同款): 写前版本号变奇数、写完变偶数, 读者前后两次版本号相同才算拿到整帧;
     LeRobot cameras async_read: 后台只保留最新帧, 不排队。
差异: 只有"最新帧"语义 —— 无队列 / 无历史 / 无订阅登记, 写者从不等读者, 慢读者自然跳帧;
     每相机一个命名段 `<前缀><相机名>` (默认 realstack_cam_high / realstack_cam_wrist), 前缀可由环境变量
     REALSTACK_CAM_SHM_PREFIX 改 (测试用它与真服务隔离);
     防撕裂 = 多槽 (>= 3) 轮转 + "写完再发布索引" + 每槽 seqlock 双保险: 读者读的是已发布槽, 写者要再写 n-1 帧才会
     绕回这个槽; 读者慢到被绕圈 (被调度挂起几十 ms) 时 seqlock 检出并重读, 永远不会交出半帧;
     头部带写者 pid + 心跳 (time.perf_counter: Windows = QPC, Linux = CLOCK_MONOTONIC, Python >= 3.10 起都是全系统
     时基, 跨进程可比; 2026-11-11 实测父子进程差 < 1 ms), 读者靠心跳判服务死活 (不探测 pid: 进程卡死也该算死);
     写者正常退出置 closed=1, 读者不必等心跳超时;
     生命周期: Windows 命名段在最后一个句柄关闭时消失 —— 服务退出时若还有读者挂着, 段仍在, 新服务"接管"同名段
     (布局相同 + 旧写者已死 才允许; 服务进程互斥另由 ServiceLock 保证) 并续接 seq/发布计数, 读者无需重连;
     Linux 上段会残留 (/dev/shm), 写者正常退出时 unlink, 崩溃残留同样走接管; 读者 attach 不登记 resource_tracker
     (否则读者退出时会把写者的段 unlink 掉, bpo-39959);
     读者一律 copy 出来再返回, 从不把共享内存视图交给调用方 (写者会复用槽)。
     像素类型 (2026-11-11 加, Orbbec 深度): 头部最后一格 H_DTYPE (原 H_RESERVED, 旧段恒 0) = 0 uint8 / 1 uint16;
     彩色段仍写 0, 布局与旧版逐字节相同 (LAYOUT_VERSION 不变); 深度段 = `<前缀><相机名>__depth`, (H,W,1) uint16 毫米,
     只在 hardware.depth.enabled 时由服务建; 内参等静态元数据 = 临时目录下 `<前缀><相机名>__meta.json`
     (带深度段 instance, 读者据此拒绝上一个服务留下的旧文件)。
     内存序: 依赖 x86/x64 TSO (存储之间、加载之间不重排) + CPython 每次 numpy 调用是独立的 C 调用 (编译器不跨调用
     重排), 不另加屏障; ARM 未验证。
"""
from __future__ import annotations

import os
import secrets
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Callable

import numpy as np

from realstack.core.errors import CameraError

PREFIX_ENV = "REALSTACK_CAM_SHM_PREFIX"
DEFAULT_PREFIX = "realstack_cam_"

MAGIC = int.from_bytes(b"RSCAMSHM", "little")
LAYOUT_VERSION = 1
N_SLOTS_DEFAULT = 3
MIN_SLOTS = 3
HEADER_BYTES = 128
SLOT_HEADER_BYTES = 64
ALIGN = 64

HEARTBEAT_PERIOD_S = 0.1   # 服务刷心跳的周期 (没有新帧也刷)
HEARTBEAT_STALE_S = 1.0    # 心跳超过这么久没动 = 服务死了 (10 倍余量; auto 选择与 ServiceCamera.disconnected 同一阈值)
READ_RETRIES = 200         # 读者连续被写者绕圈的重试上限 (正常一次就成; 超限说明读者被挂起得离谱)

# 头部 (16 格 x 8 字节): 下标
(H_MAGIC, H_VERSION, H_NSLOTS, H_HEIGHT, H_WIDTH, H_CHANNELS, H_STRIDE, H_PID, H_HEARTBEAT, H_LATEST,
 H_LATEST_SEQ, H_CLOSED, H_INSTANCE, H_STARTED, H_SRC_DISCONNECTED, H_DTYPE) = range(16)
H_RESERVED = H_DTYPE  # 旧名 (旧段这一格恒 0 = uint8)
# 槽头 (8 格 x 8 字节): 下标。槽 = 槽头 + 像素 (H*W*C*itemsize 字节, 按 64 对齐)
S_VERSION, S_SEQ, S_TCAP = range(3)

# 像素类型码 (H_DTYPE)。0 必须是 uint8: 旧段 / 彩色段这一格是 0
DTYPE_CODES: dict[int, np.dtype] = {0: np.dtype(np.uint8), 1: np.dtype(np.uint16)}
_CODE_OF = {v: k for k, v in DTYPE_CODES.items()}
DEPTH_SUFFIX = "__depth"
META_SUFFIX = "__meta.json"

TimeFn = Callable[[], float]


def shm_prefix() -> str:
    return os.environ.get(PREFIX_ENV) or DEFAULT_PREFIX


def segment_name(camera: str, prefix: str | None = None) -> str:
    return f"{prefix or shm_prefix()}{camera}"


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def layout(height: int, width: int, channels: int, n_slots: int, itemsize: int = 1) -> tuple[int, int]:
    """-> (槽步长, 段总字节数)。itemsize = 像素类型字节数 (uint8 = 1 = 旧布局)。"""
    stride = SLOT_HEADER_BYTES + _align(height * width * channels * itemsize)
    return stride, HEADER_BYTES + n_slots * stride


def dtype_code(dtype) -> int:
    dt = np.dtype(dtype)
    if dt not in _CODE_OF:
        raise ValueError(f"共享内存帧只支持 {[str(d) for d in DTYPE_CODES.values()]}, 得到 {dt}")
    return _CODE_OF[dt]


def depth_segment_camera(camera: str) -> str:
    """深度段的"相机名" (段名 = 前缀 + 这个)。"""
    return f"{camera}{DEPTH_SUFFIX}"


def meta_path(camera: str, prefix: str | None = None) -> Path:
    return Path(tempfile.gettempdir()) / f"{prefix or shm_prefix()}{camera}{META_SUFFIX}"


def write_meta(camera: str, instance: int, meta: dict, prefix: str | None = None) -> Path:
    """服务写静态元数据 (内参 / D2C / 序列号...), 原子替换; instance = 该相机深度段的 instance。"""
    import json
    p = meta_path(camera, prefix)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"camera": camera, "instance": int(instance), "pid": os.getpid(), "meta": meta},
                              ensure_ascii=False, default=float), encoding="utf-8")
    os.replace(tmp, p)
    return p


def read_meta(camera: str, instance: int | None = None, prefix: str | None = None) -> dict | None:
    """-> 元数据 dict; 文件不存在 / 坏 / instance 对不上 (上一个服务的旧文件) -> None。"""
    import json
    try:
        d = json.loads(meta_path(camera, prefix).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or (instance is not None and int(d.get("instance", -1)) != int(instance)):
        return None
    m = d.get("meta")
    return m if isinstance(m, dict) else None


def remove_meta(camera: str, prefix: str | None = None) -> None:
    try:
        meta_path(camera, prefix).unlink()
    except OSError:
        pass


def _attach(name: str) -> shared_memory.SharedMemory:
    """打开已有段 (不存在 -> FileNotFoundError)。POSIX 上不登记 resource_tracker (见模块 docstring)。"""
    try:
        return shared_memory.SharedMemory(name=name, create=False, track=False)  # Python >= 3.13
    except TypeError:
        pass
    shm = shared_memory.SharedMemory(name=name, create=False)
    if os.name == "posix":  # pragma: no cover — Windows 上没有 resource_tracker 的共享内存登记
        try:
            from multiprocessing import resource_tracker
            resource_tracker.unregister(shm._name, "shared_memory")  # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass
    return shm


class _Segment:
    """一个命名段的类型化视图 (头部 u64/f64 + 每槽槽头 + 像素)。所有视图在 close() 里先丢, 再关句柄。"""

    def __init__(self, shm: shared_memory.SharedMemory):
        self.shm = shm
        self.u = np.ndarray((HEADER_BYTES // 8,), np.uint64, buffer=shm.buf, offset=0)
        self.f = np.ndarray((HEADER_BYTES // 8,), np.float64, buffer=shm.buf, offset=0)
        self.slot_u: list[np.ndarray] = []
        self.slot_f: list[np.ndarray] = []
        self.pix: list[np.ndarray] = []

    def map_slots(self, height: int, width: int, channels: int, n_slots: int, stride: int,
                  dtype=np.uint8) -> None:
        for i in range(n_slots):
            off = HEADER_BYTES + i * stride
            self.slot_u.append(np.ndarray((SLOT_HEADER_BYTES // 8,), np.uint64, buffer=self.shm.buf, offset=off))
            self.slot_f.append(np.ndarray((SLOT_HEADER_BYTES // 8,), np.float64, buffer=self.shm.buf, offset=off))
            self.pix.append(np.ndarray((height, width, channels), dtype, buffer=self.shm.buf,
                                       offset=off + SLOT_HEADER_BYTES))

    def dtype(self, name: str) -> np.dtype:
        code = int(self.u[H_DTYPE])
        if code not in DTYPE_CODES:
            raise CameraError(f"共享内存段 {name} 像素类型码 {code} 未知 (服务与客户端代码版本不一致)")
        return DTYPE_CODES[code]

    def geometry(self) -> tuple[int, int, int, int, int]:
        u = self.u
        return int(u[H_HEIGHT]), int(u[H_WIDTH]), int(u[H_CHANNELS]), int(u[H_NSLOTS]), int(u[H_STRIDE])

    def check(self, name: str) -> tuple[int, int, int, int, int]:
        """校验魔数 / 版本 / 尺寸自洽, -> geometry。不合法 -> CameraError。"""
        if int(self.u[H_MAGIC]) != MAGIC:
            raise CameraError(f"共享内存段 {name} 不是相机服务的段 (魔数不符, 或写者还没初始化完)")
        if int(self.u[H_VERSION]) != LAYOUT_VERSION:
            raise CameraError(f"共享内存段 {name} 布局版本 {int(self.u[H_VERSION])} != 本程序 {LAYOUT_VERSION} "
                              "(服务与客户端代码版本不一致)")
        h, w, c, n, stride = self.geometry()
        exp_stride, total = layout(h, w, c, n, self.dtype(name).itemsize)
        if n < 1 or stride != exp_stride or total > self.shm.size:
            raise CameraError(f"共享内存段 {name} 头部损坏: {h}x{w}x{c} 槽 {n} 步长 {stride} 段 {self.shm.size} B")
        return h, w, c, n, stride

    def close(self) -> None:
        self.u = self.f = None  # type: ignore[assignment]
        self.slot_u, self.slot_f, self.pix = [], [], []
        try:
            self.shm.close()
        except BufferError:  # pragma: no cover — 仍有外部视图 (不应发生: 读者只交 copy); 交给 GC
            pass


@dataclass(frozen=True)
class ShmFrame:
    rgb: np.ndarray      # (H,W,C) uint8, 读者自己的拷贝 (深度段: (H,W,1) uint16 毫米, 见 .data)
    t_capture: float     # 服务抓帧时刻 (perf_counter 时基)
    seq: int             # 服务 seq
    latest: int          # 发布计数 (读者用来判断"有没有新帧")

    @property
    def data(self) -> np.ndarray:
        return self.rgb


@dataclass(frozen=True)
class SegmentInfo:
    name: str
    pid: int
    height: int
    width: int
    channels: int
    n_slots: int
    heartbeat: float
    latest: int
    latest_seq: int
    closed: bool
    instance: int
    src_disconnected: bool


class ShmFrameWriter:
    """一个相机的写者 (只应在相机服务进程里, 且持有 ServiceLock 时创建)。write() / beat() 线程安全。

    段已存在 (Windows: 旧服务退出但还有读者挂着; Linux: 崩溃残留) -> 布局相同且旧写者已死 (closed 或心跳超时) 则接管,
    续接 seq 与发布计数 (took_over=True); 布局不同 -> CameraError (让挂着的读者先退出); 旧写者还活着 -> CameraError。"""

    def __init__(self, camera: str, height: int, width: int, channels: int = 3, *, n_slots: int = N_SLOTS_DEFAULT,
                 prefix: str | None = None, time_fn: TimeFn = time.perf_counter, dtype=np.uint8):
        self.dtype = np.dtype(dtype)
        code = dtype_code(self.dtype)
        if n_slots < MIN_SLOTS:
            raise ValueError(f"n_slots 至少 {MIN_SLOTS} (防撕裂需要写者与已发布槽之间隔一个槽), 得到 {n_slots}")
        if min(height, width, channels) < 1:
            raise ValueError(f"非法帧尺寸 {height}x{width}x{channels}")
        self.camera = camera
        self.name = segment_name(camera, prefix)
        self.shape = (int(height), int(width), int(channels))
        self.n_slots = int(n_slots)
        self._time = time_fn
        self._lock = threading.Lock()
        self._closed = False
        self.took_over = False
        self.frames_written = 0
        stride, total = layout(*self.shape, self.n_slots, self.dtype.itemsize)
        for attempt in range(3):  # 旧段可能恰好在 "已存在" 与 attach 之间消失 (最后一个读者刚退出): 重试新建
            try:
                shm = shared_memory.SharedMemory(name=self.name, create=True, size=total)
                fresh = True
                break
            except FileExistsError:
                try:
                    shm = _attach(self.name)
                    fresh = False
                    break
                except FileNotFoundError:
                    if attempt == 2:
                        raise CameraError(f"共享内存段 {self.name} 反复出现又消失, 建不起来") from None
        seg = _Segment(shm)
        try:
            if fresh:
                seg.u[:] = 0
                seg.u[H_VERSION] = LAYOUT_VERSION
                seg.u[H_NSLOTS] = self.n_slots
                seg.u[H_HEIGHT], seg.u[H_WIDTH], seg.u[H_CHANNELS] = self.shape
                seg.u[H_STRIDE] = stride
                seg.u[H_DTYPE] = code            # uint8 = 0 (= 旧段, 逐字节相同)
                count, seq_base = 0, 0
            else:
                count, seq_base = self._takeover_check(seg, stride)
            seg.map_slots(*self.shape, self.n_slots, stride, self.dtype)
            now = self._time()
            seg.u[H_PID] = os.getpid()
            seg.u[H_INSTANCE] = secrets.randbits(63)
            seg.u[H_SRC_DISCONNECTED] = 0
            seg.f[H_STARTED] = now
            seg.f[H_HEARTBEAT] = now
            seg.u[H_CLOSED] = 0
            seg.u[H_MAGIC] = MAGIC  # 最后写魔数: 读者看到魔数时头部已完整
        except BaseException:
            seg.close()
            if fresh and os.name == "posix":  # pragma: no cover
                _unlink_quiet(shm)
            raise
        self._seg = seg
        self.instance = int(seg.u[H_INSTANCE])
        self._count = count          # 已发布帧数 (= 头部 H_LATEST); 下一帧写槽 count % n_slots
        self._seq_base = seq_base    # 接管时 = 旧段最后 seq, 读者看到的 seq 保持单调
        self._last_src_seq: int | None = None

    def _takeover_check(self, seg: _Segment, stride: int) -> tuple[int, int]:
        h, w, c, n, st = seg.check(self.name)
        if (h, w, c, n) != (*self.shape, self.n_slots) or st != stride or seg.dtype(self.name) != self.dtype:
            raise CameraError(f"共享内存段 {self.name} 已存在且布局不同 (旧 {h}x{w}x{c} {seg.dtype(self.name)} 槽 {n}, "
                              f"新 {self.shape} {self.dtype} 槽 {self.n_slots}): 还有进程挂着旧段, "
                              "先关掉在用相机的程序再起服务")
        age = self._time() - float(seg.f[H_HEARTBEAT])
        if not int(seg.u[H_CLOSED]) and age < HEARTBEAT_STALE_S:
            raise CameraError(f"共享内存段 {self.name} 的写者 (pid {int(seg.u[H_PID])}) 还活着 (心跳 {age:.2f}s 前)")
        self.took_over = True
        return int(seg.u[H_LATEST]), int(seg.u[H_LATEST_SEQ])

    def write(self, rgb: np.ndarray, t_capture: float, src_seq: int) -> bool:
        """写一帧并发布。src_seq = 源相机 seq (单调); 不大于上次写入的 src_seq -> 跳过 (同一帧推送+轮询各来一次)。
        -> 是否发布了新帧。尺寸/类型不符 -> CameraError。"""
        a = np.asarray(rgb)
        if a.shape != self.shape or a.dtype != self.dtype:
            raise CameraError(f"相机 '{self.camera}' 帧 {a.shape} {a.dtype} 与共享内存布局 {self.shape} {self.dtype} 不符")
        with self._lock:
            if self._closed:
                return False
            src_seq = int(src_seq)
            if self._last_src_seq is not None and src_seq <= self._last_src_seq:
                return False
            seg = self._seg
            seq = self._seq_base + src_seq
            i = self._count % self.n_slots
            su, sf = seg.slot_u[i], seg.slot_f[i]
            v = int(su[S_VERSION])
            v += v & 1                       # 接管了一个写到一半就崩掉的段: 先把该槽版本扶正成偶数
            su[S_VERSION] = v + 1            # 奇数: 正在写, 读者别信这个槽
            su[S_SEQ] = seq
            sf[S_TCAP] = float(t_capture)
            np.copyto(seg.pix[i], a)
            su[S_VERSION] = v + 2            # 偶数: 整帧可读
            self._count += 1
            seg.u[H_LATEST] = self._count    # 写完再发布
            seg.u[H_LATEST_SEQ] = seq
            seg.f[H_HEARTBEAT] = self._time()
            self._last_src_seq = src_seq
            self.frames_written += 1
        return True

    def beat(self, src_disconnected: bool | None = None) -> None:
        """刷心跳 (没新帧也要定期调); src_disconnected: 服务这边的相机是否断连 (读者的 disconnected 也会变 True)。"""
        with self._lock:
            if self._closed:
                return
            self._seg.f[H_HEARTBEAT] = self._time()
            if src_disconnected is not None:
                self._seg.u[H_SRC_DISCONNECTED] = 1 if src_disconnected else 0

    def close(self) -> None:
        """置 closed=1 (读者立刻知道服务退出) 后关句柄; POSIX 上 unlink (Windows 段随最后一个句柄消失)。幂等。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            seg = self._seg
            try:
                seg.u[H_CLOSED] = 1
            finally:
                shm = seg.shm
                seg.close()
                if os.name == "posix":  # pragma: no cover
                    _unlink_quiet(shm)


def _unlink_quiet(shm) -> None:  # pragma: no cover — POSIX only
    try:
        shm.unlink()
    except Exception:  # noqa: BLE001
        pass


class ShmFrameReader:
    """一个相机的读者 (任意进程, 可多个)。段不存在 -> FileNotFoundError; 不是合法相机段 -> CameraError。
    read() 只在有新帧时返回拷贝, 永不撕裂 (见模块 docstring); 不线程安全 (每个使用方一个实例)。"""

    def __init__(self, camera: str, *, prefix: str | None = None, time_fn: TimeFn = time.perf_counter):
        self.camera = camera
        self.name = segment_name(camera, prefix)
        self._time = time_fn
        self.torn_retries = 0
        shm = _attach(self.name)
        seg = _Segment(shm)
        try:
            h, w, c, n, stride = seg.check(self.name)
            dt = seg.dtype(self.name)
            seg.map_slots(h, w, c, n, stride, dt)
        except BaseException:
            seg.close()
            raise
        self._seg: _Segment | None = seg
        self.dtype = dt
        self.shape = (h, w, c)
        self.n_slots = n

    def _s(self) -> _Segment:
        if self._seg is None:
            raise CameraError(f"共享内存读者 {self.name} 已关闭")
        return self._seg

    def info(self) -> SegmentInfo:
        s = self._s()
        u, f = s.u, s.f
        return SegmentInfo(name=self.name, pid=int(u[H_PID]), height=self.shape[0], width=self.shape[1],
                           channels=self.shape[2], n_slots=self.n_slots, heartbeat=float(f[H_HEARTBEAT]),
                           latest=int(u[H_LATEST]), latest_seq=int(u[H_LATEST_SEQ]), closed=bool(int(u[H_CLOSED])),
                           instance=int(u[H_INSTANCE]), src_disconnected=bool(int(u[H_SRC_DISCONNECTED])))

    def heartbeat_age(self) -> float:
        return self._time() - float(self._s().f[H_HEARTBEAT])

    def alive(self, stale_s: float = HEARTBEAT_STALE_S) -> bool:
        """写者没正常退出且心跳新鲜。"""
        s = self._s()
        return not int(s.u[H_CLOSED]) and (self._time() - float(s.f[H_HEARTBEAT])) < stale_s

    @property
    def pid(self) -> int:
        return int(self._s().u[H_PID])

    @property
    def instance(self) -> int:
        return int(self._s().u[H_INSTANCE])

    @property
    def src_disconnected(self) -> bool:
        return bool(int(self._s().u[H_SRC_DISCONNECTED]))

    def read(self, since: int | None = None) -> ShmFrame | None:
        """最新帧的拷贝; 还没有帧 / 发布计数 == since (自上次以来没新帧) -> None。"""
        s = self._s()
        for _ in range(READ_RETRIES):
            latest = int(s.u[H_LATEST])
            if latest == 0 or latest == since:
                return None
            i = (latest - 1) % self.n_slots
            su = s.slot_u[i]
            v1 = int(su[S_VERSION])
            if v1 & 1:  # 写者正在写这个槽 (说明我们落后了一圈): 让一下, 重取最新发布索引
                self.torn_retries += 1
                time.sleep(0)
                continue
            seq = int(su[S_SEQ])
            t = float(s.slot_f[i][S_TCAP])
            rgb = s.pix[i].copy()
            if int(su[S_VERSION]) == v1:
                return ShmFrame(rgb=rgb, t_capture=t, seq=seq, latest=latest)
            self.torn_retries += 1  # 拷贝途中被覆盖: 丢掉重读
        raise CameraError(f"共享内存 {self.name} 连续 {READ_RETRIES} 次读到正在被覆盖的槽 (读者被挂起太久?)")

    def close(self) -> None:
        if self._seg is not None:
            self._seg.close()
            self._seg = None


def probe_segment(camera: str, *, prefix: str | None = None,
                  time_fn: TimeFn = time.perf_counter) -> SegmentInfo | None:
    """只读看一眼某相机的段: 不存在 / 不合法 -> None。"""
    try:
        r = ShmFrameReader(camera, prefix=prefix, time_fn=time_fn)
    except (FileNotFoundError, CameraError, ValueError, OSError):
        return None
    try:
        return r.info()
    finally:
        r.close()


def segment_alive(info: SegmentInfo | None, *, stale_s: float = HEARTBEAT_STALE_S,
                  time_fn: TimeFn = time.perf_counter) -> bool:
    return info is not None and not info.closed and (time_fn() - info.heartbeat) < stale_s


class ServiceLock:
    """相机服务进程互斥: 同一时刻 (同一前缀) 只允许一个服务。OS 文件字节锁 (Windows msvcrt.locking /
    POSIX flock), 进程死了 OS 自动释放, 不会留"僵尸锁"; 同进程第二个句柄也拿不到 (测试可在进程内验证互斥)。
    锁文件 = <临时目录>/<前缀>service.lock, 第 16 字节起记持有者 pid (只用于报错提示)。"""

    PID_OFFSET = 16

    def __init__(self, prefix: str | None = None):
        self.path = Path(tempfile.gettempdir()) / f"{prefix or shm_prefix()}service.lock"
        self._fd: int | None = None

    def acquire(self) -> bool:
        if self._fd is not None:
            return True
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
        try:
            if sys.platform == "win32":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        os.lseek(fd, self.PID_OFFSET, os.SEEK_SET)
        os.write(fd, f"{os.getpid():<20d}".encode("ascii"))
        self._fd = fd
        return True

    def holder_pid(self) -> int | None:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.PID_OFFSET)
                return int(f.read(20).decode("ascii").strip() or "0") or None
        except (OSError, ValueError):
            return None

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False

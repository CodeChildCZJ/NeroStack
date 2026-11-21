"""realstack latency-probe: 全屏显示时钟二维码, 相机对准屏幕, 测相机 glass-to-software 延迟并写标定文件。

对标: perception/latency.py 的方法 (屏幕时钟法); CLI 形态对标 realstack probe/home 等运维子命令。
差异: 结果包含显示器刷新延迟 (60Hz 屏约 8-16 ms), 属偏大估计; 标定文件按相机名合并写入, 同时记录
     index/分辨率, 运行时 index 或分辨率对不上就不使用 (相机 index 会随插拔漂)。
"""
from __future__ import annotations

import argparse
import datetime
from pathlib import Path

from realstack.config.calib import load_camera_latency, save_camera_latency
from realstack.config.loader import CALIB_DIR, DEFAULT_PROFILE, load_profile
from realstack.core.clock import MonotonicClock
from realstack.core.errors import CameraError, ConfigError
from realstack.hw.cameras.factory import make_camera
from realstack.hw.cameras.mapping import resolve_camera_indices
from realstack.perception.latency import measure

DEFAULT_OUT = CALIB_DIR / "camera_latency.yaml"
FIRST_FRAME_TIMEOUT_S = 5.0
WINDOW ="realstack latency probe"


def _fullscreen_display():
    import cv2
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(img):
        # 2026-11-10 上机: 方形画面直接全屏会被拉成 16:9, 二维码变形 -> 高位相机 0 样本; 对准预览 (保持比例) 能到 70%。
        # 补白成 16:9 画布再全屏 = 二维码保持方形居中。
        import numpy as np
        h, w = img.shape[:2]
        cw = max(w, int(round(h * 16 / 9)))
        canvas = np.full((h, cw, 3), 255, np.uint8)
        x0 = (cw - w) // 2
        canvas[:, x0:x0 + w] = img
        cv2.imshow(WINDOW, canvas)
        cv2.waitKey(1)

    def close():
        cv2.destroyWindow(WINDOW)
    return show, close


def latency_probe_main(argv: list[str], *, display_factory=None, camera_factory=None, clock=None) -> int:
    ap = argparse.ArgumentParser(prog="realstack latency-probe",
                                 description="相机延迟探针: 相机对准屏幕上的时钟二维码 (结果含显示器刷新延迟, 偏大估计)")
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--camera", default="high", help="profile 里的相机名")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--out", default=None, help=f"标定 yaml (默认 {DEFAULT_OUT})")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V",
                    help="点路径覆盖 profile, 如 --set hardware.cam_mapping_file=...")
    a = ap.parse_args(argv)
    profile = load_profile(a.profile, [kv for grp in a.overrides for kv in grp])
    hw = profile.hardware
    cc = next((c for c in hw.cameras if c.name == a.camera), None)
    if cc is None:
        raise ConfigError(f"profile 中没有相机 '{a.camera}', 有: {[c.name for c in hw.cameras]}")
    index = resolve_camera_indices(hw)[a.camera]
    clock = clock or MonotonicClock()
    # 直连 opencv 或常驻相机服务 (按 hardware.camera_source): 服务的 t_capture 也是抓帧线程 grab 时刻, 口径相同
    cam = (camera_factory(profile, cc) if camera_factory
           else make_camera(cc, clock, hw=hw))
    show, close = (display_factory or _fullscreen_display)()
    print(f"[latency] 相机 {a.camera} (index={index}, {cc.width}x{cc.height}); 把相机对准屏幕上的二维码, 持续 {a.duration:.0f}s")
    print("[latency] 注意: 结果包含显示器刷新延迟 (60Hz 屏约 8-16 ms), 属偏大估计")
    cam.open()
    try:
        t0 = clock.now()
        while True:  # 等第一帧 (read 在首帧到达前抛 CameraError)
            try:
                cam.read()
                break
            except CameraError as e:
                if clock.now() - t0 > FIRST_FRAME_TIMEOUT_S:
                    raise ConfigError(f"相机 '{a.camera}' (index={index}) {FIRST_FRAME_TIMEOUT_S:.0f}s 内无帧: {e}; "
                                      "检查 index/占用/USB") from e
                clock.sleep_until(clock.now() + 0.05)
        res = measure(cam, show, clock, a.duration)
    finally:
        cam.close()
        close()
    print(f"[latency] n={res['n']} (解码失败 {res['n_decode_fail']}/{res['n_rounds']}) median={res['median_ms']:.1f}ms "
          f"p10={res['p10_ms']:.1f} p90={res['p90_ms']:.1f} p99={res['p99_ms']:.1f} std={res['std_ms']:.1f}")
    out = Path(a.out) if a.out else DEFAULT_OUT
    try:
        merged = load_camera_latency(out)
    except ConfigError:
        merged = {}
    merged[a.camera] = {"median_ms": res["median_ms"], "p90_ms": res["p90_ms"], "n": res["n"], "index": index,
                        "width": cc.width, "height": cc.height,
                        "measured_at": datetime.datetime.now().isoformat(timespec="seconds")}
    save_camera_latency(out, merged)
    print(f"[latency] 已写 {out}")
    return 0

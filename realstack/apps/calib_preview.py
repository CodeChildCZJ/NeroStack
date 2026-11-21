"""`python -m realstack.apps.calib_preview`: live chessboard preview for the chain calibration (6a, 2026-11-16).

Reads frames from the running cam-service (shared memory), so it can run alongside `realstack collect` (Windows
DirectShow allows only one process per camera; cam-service owns them and both programs read from it).
Per camera it shows: FULL BOARD (green) / NOT FULL (red), board area fraction, origin (red dot) and x axis (red arrow).
Origin colour is the same in both views: check it sits on the SAME physical corner (mark one corner with tape).
q / ESC to quit. Reads no joints and never touches the arm.

--save-dir DIR --save-cam high: auto-save mode for the intrinsics set (hand-held board, arm untouched). A lossless PNG of
that camera is saved when the full board is detected, has been still for --still-s, and has moved >= --min-move-px
(mean corner shift) since the last saved image. The counter is shown on screen; aim for 20-30 images.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from realstack.perception import chessboard_chain as cc


def _detect_fast(gray: np.ndarray, spec: cc.ChessboardSpec):
    import cv2
    ok, c = cv2.findChessboardCorners(gray, spec.size, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
                                      | cv2.CALIB_CB_FAST_CHECK)
    return c.reshape(-1, 2) if ok and c is not None and len(c) == spec.n else None


class AutoSaver:
    """Save a frame when the board is detected, still for still_s and far enough from the last saved pose."""

    def __init__(self, out_dir, still_s: float = 0.8, still_px: float = 1.5, min_move_px: float = 40.0):
        from pathlib import Path
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.still_s, self.still_px, self.min_move_px = still_s, still_px, min_move_px
        self.prev = None
        self.t_still = None
        self.last_saved = None
        self.count = len(list(self.dir.glob("*.png")))
        self.hold = 0.0

    def update(self, rgb: np.ndarray, corners: np.ndarray | None, t: float) -> bool:
        import cv2
        if corners is None:
            self.prev, self.t_still, self.hold = None, None, 0.0
            return False
        if self.prev is None or np.mean(np.linalg.norm(corners - self.prev, axis=1)) > self.still_px:
            self.t_still = t
        self.prev = corners
        self.hold = t - self.t_still
        if self.hold < self.still_s:
            return False
        if self.last_saved is not None and min(
                np.mean(np.linalg.norm(corners - self.last_saved, axis=1)),
                np.mean(np.linalg.norm(corners[::-1] - self.last_saved, axis=1))) < self.min_move_px:
            return False
        cv2.imwrite(str(self.dir / f"{time.time():.6f}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.last_saved = corners.copy()
        self.count += 1
        return True


def annotate(rgb: np.ndarray | None, name: str, spec: cc.ChessboardSpec, saver: "AutoSaver | None" = None,
             t: float = 0.0, intr: dict | None = None) -> np.ndarray:
    import cv2
    if rgb is None:
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(img, f"{name}: NO FRAME", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return img
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    c = _detect_fast(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), spec)
    h, w = bgr.shape[:2]
    if saver is not None:
        saved = saver.update(rgb, c, t)
        label = "POSES" if name == "wrist" else "SAVED"
        cv2.putText(bgr, f"{label} {saver.count}", (w - 200, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0) if saved else (255, 255, 255), 2)
        if c is not None and not saved and saver.hold > 0.15:
            near = saver.last_saved is not None and min(
                np.mean(np.linalg.norm(c - saver.last_saved, axis=1)),
                np.mean(np.linalg.norm(c[::-1] - saver.last_saved, axis=1))) < saver.min_move_px
            txt = "SAME AS LAST - MOVE" if near else f"HOLD {min(saver.hold, saver.still_s):.1f}/{saver.still_s:.1f}s"
            cv2.putText(bgr, txt, (14, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255) if near else (255, 255, 0), 2)
        if saved:
            cv2.rectangle(bgr, (0, 0), (w - 1, h - 1), (255, 255, 255), 20)
    if c is None:
        cv2.rectangle(bgr, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
        cv2.putText(bgr, f"{name}: NOT FULL BOARD", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return bgr
    cv2.drawChessboardCorners(bgr, spec.size, c.reshape(-1, 1, 2).astype(np.float32), True)
    hull = cv2.convexHull(c.astype(np.float32))
    frac = float(cv2.contourArea(hull)) / (w * h)
    o, x = c[0], c[1]
    cv2.circle(bgr, tuple(int(v) for v in o), 9, (0, 0, 255), -1)
    cv2.arrowedLine(bgr, tuple(int(v) for v in o), tuple(int(v) for v in o + 3 * (x - o)), (0, 0, 255), 3)
    margin = float(min(c[:, 0].min(), c[:, 1].min(), w - c[:, 0].max(), h - c[:, 1].max()))
    col = (0, 200, 0) if frac >= 0.12 and margin >= 15 else (0, 200, 255)
    cv2.rectangle(bgr, (0, 0), (w - 1, h - 1), col, 8)
    msg = f"{name}: FULL BOARD  area {frac * 100:.0f}%  edge {margin:.0f}px"
    if frac < 0.12:
        msg += "  (move closer)"
    elif margin < 15:
        msg += "  (near edge)"
    cv2.putText(bgr, msg, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    if intr is not None:
        # distance (board centre) and tilt from PnP; roll = image angle of the board x axis (order-independent, 0..180)
        try:
            P = cc.pose_from_corners(c, intr["K"], intr["dist"], spec)["T_cam_board"]
            ctr = P[:3, :3] @ np.array([(spec.cols - 1) * spec.square_m / 2, (spec.rows - 1) * spec.square_m / 2, 0]) + P[:3, 3]
            dist = float(np.linalg.norm(ctr))
            tilt = float(np.degrees(np.arccos(abs(P[2, 2]))))
            v = c[spec.cols - 1] - c[0]
            roll = float(np.degrees(np.arctan2(v[1], v[0]))) % 180.0
            ok_d = 0.22 <= dist <= 0.40
            cv2.putText(bgr, f"dist {dist:.2f} m  tilt {tilt:.0f} deg  roll {roll:.0f} deg", (14, 64),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0) if ok_d else (0, 200, 255), 2)
        except Exception:  # noqa: BLE001
            pass
    return bgr


def main(argv: list[str] | None = None) -> int:
    import cv2
    from realstack.config.loader import load_profile
    from realstack.core.clock import MonotonicClock
    from realstack.hw.cameras.factory import make_cameras

    ap = argparse.ArgumentParser(prog="calib_preview", description=__doc__.split("\n")[0])
    ap.add_argument("--profile", default="collect_software")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--save-dir", default=None, help="auto-save mode output directory")
    ap.add_argument("--save-cam", default="high", choices=["high", "wrist"])
    ap.add_argument("--count-wrist", default=None, metavar="DIR",
                    help="hand-eye capture helper: count wrist poses held still >= --still-s (also saves a PNG per pose to DIR)")
    ap.add_argument("--still-s", type=float, default=0.8)
    ap.add_argument("--min-move-px", type=float, default=40.0)
    ap.add_argument("--intr-wrist", default=None, help='JSON {"K","dist"}: show wrist distance / tilt / roll')
    a = ap.parse_args(argv)
    intr_w = None
    if a.intr_wrist:
        import json
        from pathlib import Path
        d = json.loads(Path(a.intr_wrist).read_text())
        intr_w = {"K": np.asarray(d["K"], float), "dist": np.asarray(d["dist"], float)}
    if a.count_wrist:
        a.save_dir, a.save_cam = a.count_wrist, "wrist"
        if a.still_s == 0.8:
            a.still_s = 2.0
    saver = AutoSaver(a.save_dir, still_s=a.still_s, min_move_px=a.min_move_px) if a.save_dir else None
    spec = cc.ChessboardSpec(a.cols, a.rows, 0.038)
    profile = load_profile(a.profile, [])
    cams = make_cameras(profile.hardware, MonotonicClock(), source="service")
    for c in cams.values():
        c.open()
    win = "calib preview (q/ESC quit)"
    try:
        while True:
            tiles = []
            for name in ("high", "wrist"):
                cam = cams.get(name)
                try:
                    rgb = cam.read().value.rgb if cam is not None else None
                except Exception:  # noqa: BLE001 — no frame yet / service hiccup: show NO FRAME
                    rgb = None
                tiles.append(annotate(rgb, name, spec, saver if name == a.save_cam else None, time.monotonic(),
                                      intr_w if name == "wrist" else None))
            hmax = max(t.shape[0] for t in tiles)
            canvas = np.hstack([cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles])
            cv2.imshow(win, canvas)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            time.sleep(0.02)
    finally:
        if saver is not None:
            print(f"[calib_preview] saved {saver.count} images in {saver.dir}")
        for c in cams.values():
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

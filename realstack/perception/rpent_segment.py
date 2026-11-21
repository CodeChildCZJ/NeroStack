"""SAM3 分割结果 -> 三层定位：二维 / 相机系 / 基座系，各层依赖分开（new-machine-8f 负责；D33）。

依赖分层（采纳 Codex 对 to_codex #7 的更正）：
  1. mask（二维）：只依赖 RGB 和 SAM3 服务。mask_summary() 只看 mask，不碰深度和标定。
  2. 相机系点：额外依赖配准深度（views[cam].depth，float32 米，NaN 表示无效），以及可执行的彩色 K：
     出厂（K_quality="factory"），或者有证据的 validated（K_quality="validated" 且带合格的 K_evidence，
     判定见 intrinsics_calib.k_quality_problem）。
     如果 K 是实测或来源不明的（D18/D32，measured_unverified / unknown_unverified），默认报 UNAVAILABLE；
     只有显式传 allow_degraded=True（诊断用）才会算出来，并标为 DEGRADED。
     未知的 K_quality 值，或者 validated 却没有合格证据（只改了 tag），即使 allow_degraded 也一律 UNAVAILABLE。
  3. 基座系点：额外依赖 camera_meta.projection_valid 为 True，也就是 cam2world 来自 validated 手眼、帧不陈旧、
     腕部被 qpos 读数夹住且关节静止，判定都在 rpent_upstream_views 里做。诊断模式下也不给基座系点。
算法照上游 dual_franka（robots/dual_franka/perception.py:797-952 `_mask_to_camera_world`）：
  - 只用 mask 内的有效深度像素（有限值，> 0，且在 depth_range_m 范围内），数量少于 min_valid_depth_pixels 就拒绝；
  - 逐像素反投影后取分量中位数；
  - 基座系先逐点变换，再按工作空间范围过滤，然后取中位数。
mask 的编码格式同上游 sam3_server.py:65-70（L 模式 PNG，取值 0/255，再 base64）。

本模块对输入做显式校验（Codex OFFLINE-R2 对 45a777e 的评审）：
  - 参数非法（像素数不是正整数、深度范围或工作空间范围不是有限递增区间等）时直接抛 ValueError；
  - 相机系要求 view 的 camera_geometry_valid 为 True（由 upstream_view 按 RGB 和深度各自的年龄判定），
    并且本模块会再查一遍零斜切针孔 K；可选传 now_monotonic_s + max_frame_age_s，按两路时间戳各自复查新鲜度；
  - 基座系即使 projection_valid 为 True，也要再查 cam2world_cv 是不是真正的 SE(3)。
"""
from __future__ import annotations

import base64
import math
import numbers
from typing import Any, Mapping

import numpy as np

from realstack.hw.cameras.intrinsics_calib import K_QUALITIES_DIAGNOSTIC, k_quality_problem
from realstack.perception.geometry_checks import age_problem, check_positive_finite, pinhole_k_problem, se3_problem

__all__ = ["decode_mask_png_base64", "mask_summary", "localize_mask", "localize_sam3_result"]


def decode_mask_png_base64(b64: str, mask_shape: list[int] | tuple[int, int] | None = None) -> np.ndarray:
    """上游 Sam3Result.mask_png_base64 -> bool (H, W)。给了 mask_shape 就核对形状，不一致抛 ValueError。"""
    import cv2  # 延迟 import
    raw = base64.b64decode(b64, validate=True)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("mask_png_base64 is not a decodable PNG")
    if img.ndim == 3:
        img = img[..., 0]
    mask = img > 0
    if mask_shape is not None and tuple(int(s) for s in mask_shape) != mask.shape:
        raise ValueError(f"mask shape {mask.shape} != declared mask_shape {tuple(mask_shape)}")
    return mask


def mask_summary(mask: np.ndarray) -> dict[str, Any]:
    """只看 mask：像素数、外接框 [r0, c0, r1, c1]（闭区间）、中位像素 [row, col]。"""
    m = np.asarray(mask, dtype=bool)
    rows, cols = np.nonzero(m)
    if rows.size == 0:
        return {"mask_pixels": 0, "box_rc": None, "centroid_pixel": None, "shape": list(m.shape)}
    return {"mask_pixels": int(rows.size),
            "box_rc": [int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())],
            "centroid_pixel": [int(round(float(np.median(rows)))), int(round(float(np.median(cols))))],
            "shape": list(m.shape)}


def _unavailable(reason: str, **extra) -> dict[str, Any]:
    return {"state": "UNAVAILABLE", "point_xyz": None, "reason": reason, **extra}


def _check_params(min_valid_depth_pixels, depth_range_m, base_xyz_bounds, now_monotonic_s, max_frame_age_s):
    """非法参数一律抛 ValueError，不静默纠正。返回 (lo, hi, bounds 或 None, max_age 或 None)。"""
    if isinstance(min_valid_depth_pixels, bool) or not isinstance(min_valid_depth_pixels, numbers.Integral) \
            or min_valid_depth_pixels < 1:
        raise ValueError(f"min_valid_depth_pixels must be a positive integer, got {min_valid_depth_pixels!r}")
    try:
        lo, hi = (float(x) for x in depth_range_m)
    except (TypeError, ValueError) as e:
        raise ValueError(f"depth_range_m must be (lo, hi) in metres, got {depth_range_m!r}") from e
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo < hi):
        raise ValueError(f"depth_range_m must be finite with 0 <= lo < hi, got {depth_range_m!r}")
    bounds = None
    if base_xyz_bounds is not None:
        try:
            bounds = np.asarray(base_xyz_bounds, dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ValueError(f"base_xyz_bounds must be ((x0,y0,z0),(x1,y1,z1)), got {base_xyz_bounds!r}") from e
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or not np.all(bounds[0] < bounds[1]):
            raise ValueError(f"base_xyz_bounds must be finite ((x0,y0,z0),(x1,y1,z1)) with lo < hi on every axis, "
                             f"got {base_xyz_bounds!r}")
    if (now_monotonic_s is None) != (max_frame_age_s is None):
        raise ValueError("now_monotonic_s and max_frame_age_s must be given together (or neither)")
    max_age = None
    if max_frame_age_s is not None:
        max_age = check_positive_finite("max_frame_age_s", max_frame_age_s)
        if not math.isfinite(float(now_monotonic_s)):
            raise ValueError(f"now_monotonic_s must be finite, got {now_monotonic_s!r}")
    return lo, hi, bounds, max_age


def localize_mask(mask: np.ndarray, view: Mapping[str, Any], *, min_valid_depth_pixels: int = 25,
                  depth_range_m: tuple[float, float] = (0.15, 2.0),
                  base_xyz_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
                  allow_degraded: bool = False, now_monotonic_s: float | None = None,
                  max_frame_age_s: float | None = None) -> dict[str, Any]:
    """view = rpent_upstream_views.upstream_view(...) 的返回值 {"rgb","depth","camera_meta"}。
    返回 {"mask": mask_summary, "camera": {...}, "base": {...}}。每层都带 state（AVAILABLE / DEGRADED / UNAVAILABLE），
    不可用时 point_xyz 为 None 并附 reason，不做任何近似。参数非法时抛 ValueError。
    now_monotonic_s + max_frame_age_s（同一 realstack MonotonicClock）：可选，按 RGB 和深度各自的采集时刻复查新鲜度。"""
    lo, hi, bounds, max_age = _check_params(min_valid_depth_pixels, depth_range_m, base_xyz_bounds,
                                            now_monotonic_s, max_frame_age_s)
    m = np.asarray(mask, dtype=bool)
    out: dict[str, Any] = {"mask": mask_summary(m)}
    meta = view["camera_meta"]
    cam_frame = f"{meta.get('name')}_color_optical"

    # ---- 相机系
    depth = np.asarray(view["depth"], dtype=np.float32)
    K = np.asarray(meta.get("intrinsic_K"), dtype=np.float64)
    kq = meta.get("K_quality")
    age_lim = None
    if max_age is not None:
        t_rgb, t_dep = meta.get("rgb_t_capture_monotonic_s"), meta.get("depth_t_capture_monotonic_s")
        if t_rgb is None or t_dep is None:
            age_lim = "view lacks per-stream capture timestamps; cannot recheck freshness"
        else:
            now = float(now_monotonic_s)
            age_lim = "; ".join(p for p in (age_problem("rgb", now - float(t_rgb), max_age),
                                            age_problem("depth", now - float(t_dep), max_age)) if p) or None
    k_lim = pinhole_k_problem(K)
    kq_lim = k_quality_problem(kq, meta.get("K_evidence"), serial=meta.get("serial"),
                               width=meta.get("width", m.shape[1] if m.ndim == 2 else None),
                               height=meta.get("height", m.shape[0] if m.ndim == 2 else None),
                               K=K, distortion_coeffs=meta.get("distortion_coeffs"))
    cam: dict[str, Any]
    if depth.ndim != 2 or depth.shape != m.shape:
        cam = _unavailable(f"mask/depth shape mismatch: mask={m.shape}, depth={depth.shape}")
    elif meta.get("camera_geometry_valid") is not True:
        cam = _unavailable(str(meta.get("camera_geometry_limitation") or
                               "view lacks camera_geometry_valid=True (not produced by rpent_upstream_views.upstream_view)"))
    elif age_lim:
        cam = _unavailable(age_lim)
    elif k_lim:
        cam = _unavailable(k_lim)
    elif any(abs(float(c)) > 0 for c in (meta.get("distortion_coeffs") or [1.0])):
        cam = _unavailable("view is not on a zero-distortion (rectified) grid")
    elif kq_lim and not (allow_degraded and kq in K_QUALITIES_DIAGNOSTIC):
        cam = _unavailable(f"{kq_lim}; pass allow_degraded=True only for diagnostics" if kq in K_QUALITIES_DIAGNOSTIC
                           else kq_lim, K_quality=kq)
    elif out["mask"]["mask_pixels"] == 0:
        cam = _unavailable("empty mask")
    else:
        rows, cols = np.nonzero(m)
        z = depth[rows, cols].astype(np.float64)
        finite = np.isfinite(z) & (z > 0)
        in_range = finite & (z >= lo) & (z <= hi)
        n_finite, n_ok = int(finite.sum()), int(in_range.sum())
        if n_finite < min_valid_depth_pixels:
            cam = _unavailable(f"too few valid depth pixels ({n_finite} < {min_valid_depth_pixels})",
                               valid_depth_pixels=n_finite)
        elif n_ok < min_valid_depth_pixels:
            cam = _unavailable(f"too few depth pixels inside depth range ({lo:g}, {hi:g}) m ({n_ok})",
                               valid_depth_pixels=n_finite)
        else:
            r, c, zz = rows[in_range].astype(np.float64), cols[in_range].astype(np.float64), z[in_range]
            pts = np.stack([(c - K[0, 2]) * zz / K[0, 0], (r - K[1, 2]) * zz / K[1, 1], zz], axis=1)
            cam = {"state": "AVAILABLE" if kq_lim is None else "DEGRADED", "frame": cam_frame,
                   "point_xyz": np.median(pts, axis=0).tolist(), "depth_m": float(np.median(zz)),
                   "valid_depth_pixels": n_finite, "used_pixels": n_ok, "K_quality": kq, "reason": None,
                   "_points": pts}
    out["camera"] = {k: v for k, v in cam.items() if k != "_points"}

    # ---- 基座系
    if cam["state"] != "AVAILABLE":
        out["base"] = _unavailable("camera-frame points unavailable" if cam["state"] == "UNAVAILABLE"
                                   else "camera-frame points are DEGRADED (unverified K); no base-frame output")
        return out
    if meta.get("projection_valid") is not True:
        out["base"] = _unavailable(str(meta.get("projection_limitation") or "projection not valid"))
        return out
    bad_T = se3_problem(meta.get("cam2world_cv"))
    if bad_T:
        out["base"] = _unavailable(f"cam2world_cv {bad_T}")
        return out
    T = np.asarray(meta.get("cam2world_cv"), dtype=np.float64)
    pts_b = cam["_points"] @ T[:3, :3].T + T[:3, 3]
    if bounds is not None:
        inside = np.all((pts_b >= bounds[0]) & (pts_b <= bounds[1]), axis=1)
        if int(inside.sum()) < min_valid_depth_pixels:
            out["base"] = _unavailable(f"too few points inside workspace bounds ({int(inside.sum())})")
            return out
        pts_b = pts_b[inside]
    out["base"] = {"state": "AVAILABLE", "frame": meta.get("world_frame", "nero_base"),
                   "point_xyz": np.median(pts_b, axis=0).tolist(), "used_points": int(pts_b.shape[0]),
                   "cam2world_source": meta.get("cam2world_source"), "reason": None}
    return out


def localize_sam3_result(result: Mapping[str, Any], view: Mapping[str, Any], **kw) -> dict[str, Any]:
    """上游 sam3.segment 的返回 dict（Sam3Result.to_dict()）-> {"found", "score", "box", "mask", "camera", "base"}。"""
    if not result.get("found"):
        return {"found": False, "score": result.get("score"), "box": None, "mask": None,
                "camera": _unavailable("no SAM3 mask"), "base": _unavailable("no SAM3 mask"),
                "reason": result.get("reason") or "not found"}
    mask = decode_mask_png_base64(result["mask_png_base64"], result.get("mask_shape"))
    loc = localize_mask(mask, view, **kw)
    return {"found": True, "score": result.get("score"), "box": result.get("box"), **loc}

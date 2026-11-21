"""realstack 相机视图 -> Loom（CodeChildCZJ/Loom@82246232）的 EnvState 文件，以及带闸门的定位后端（new-machine-8f，G8）。

分工（SDK-REUSE-20261113-08）：
  - Loom 侧（Codex，robots/nero）把 loom_observation_artifacts() 的返回值存成 EnvState 文件；工具被调用时读回来，
    原样交给这里的后端函数。Loom 侧不重新读 easy_handeye JSON，也不自己做几何。
  - 这里是唯一的几何来源：只认 rpent_upstream_views.upstream_view() 产出的视图（validated 手眼 + 序列号、
    两路各自的新鲜度、零斜切针孔 K、腕部 qpos 夹住且静止，都在采集时判定），定位算法复用 rpent_segment.localize_mask。

字段对齐 Loom：
  - 文件名和 camera_meta 结构参考 robots/franka/perception.py（`cameras` / `observation_camera_map` / `intrinsic_K`）
    和 robots/dual_franka/perception.py:599（每台相机的 `color_intrinsics` fx/fy/ppx/ppy）。
  - back_project 的返回字段同 robots/franka/perception.py:107-190（point_base / world_xyz / coordinate_frame / depth_m …），
    窗口取深度中位数同 dual_franka `_median_depth`。
  - back_project_correspondence 同 franka :253-463（third_person = cam_high，wrist = cam_wrist；置信度阈值 15/30/60 mm）。
  - localize_segment 的字段同 dual_franka segment（:75-268）：point_xyz / mask_pixels / valid_depth_pixels /
    valid_localization_pixels / world_error。
在 Loom 字段之外只追加：state（OK / UNAVAILABLE）、reason、tier（base / camera / none）、诊断用的相机系点。

闸门（每次调用都查，不通过就 UNAVAILABLE，不做近似）：
  1. meta_digest：camera_meta 每台相机一项都带摘要，读回后重算比对，防止读到手改过或不是本模块生成的 meta；
     传入的深度数组的 sha256（含 dtype、shape）必须等于 meta 里的 depth_sha256，防止混用不同步的文件。
     这只防误用，不是防篡改的安全机制（没有密钥）。
  2. 相机系：camera_geometry_valid、零斜切针孔 K、零畸变，以及彩色 K 可执行：K_quality 为 "factory"，或者为
     "validated" 且带合格的 K_evidence（intrinsics_calib.k_quality_problem）。Loom 路径不开放 DEGRADED。
  3. 基座系：projection_valid、cam2world_cv 是 SE(3)，并且**必须显式给 base_xyz_bounds**，缺了报
     UNAVAILABLE:workspace_unset（dual_franka 缺配置时用写死的默认范围，这里不这么做）。
  4. 可选：now_monotonic_s + max_observation_age_s 一起给时，按 RGB 和深度各自的采集时刻复查观测年龄（同一
     realstack MonotonicClock）。给执行端用时必须传。
相机系点（point_camera / point_camera_xyz）只是诊断信息，**不能交给执行端**；基座系不可用时 point_base / point_xyz 为 None。
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from typing import Any, Mapping

import numpy as np

from realstack.hw.cameras.intrinsics_calib import k_quality_problem
from realstack.hw.cameras.rpent_views import TIME_BASE
from realstack.perception import rpent_segment as _SG
from realstack.perception.geometry_checks import age_problem, pinhole_k_problem, se3_problem

__all__ = ["SCHEMA", "WORLD_FRAME", "CORRESPONDENCE_CAMERAS", "array_sha256", "loom_camera_meta",
           "loom_observation_artifacts", "back_project", "back_project_correspondence", "confidence_from_delta",
           "localize_segment", "perception_setup"]

SCHEMA = "nero.loom.camera_meta.v1"
WORLD_FRAME = "nero_base"
CORRESPONDENCE_CAMERAS = {"third_person": "cam_high", "wrist": "cam_wrist"}
_ROUND = 5


# ---------------------------------------------------------------- 工具函数
def array_sha256(a: np.ndarray) -> str:
    """数组内容摘要，含 dtype 和 shape（float32 深度经 np.save / np.load 后不变）。"""
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{arr.dtype.str}|{arr.shape}|".encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def _digest(entry: Mapping[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "meta_digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _finite_matrix(x, shape) -> list | None:
    try:
        a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if a.shape != shape or not np.isfinite(a).all():
        return None
    return a.tolist()


def _opt_float(x) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _rvec(v) -> list[float]:
    return [round(float(x), _ROUND) for x in v]


def _check_int(name: str, x, *, minimum: int) -> int:
    if isinstance(x, bool) or not isinstance(x, numbers.Integral) or int(x) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {x!r}")
    return int(x)


# ---------------------------------------------------------------- EnvState 文件
def _entry_for(name: str, view: Mapping[str, Any]) -> dict[str, Any]:
    m = view["camera_meta"]
    w, h = int(m["width"]), int(m["height"])
    K = _finite_matrix(m.get("intrinsic_K"), (3, 3))
    rectified = m.get("distortion_model") == "none" and all(float(c) == 0.0 for c in (m.get("distortion_coeffs") or [1]))
    color_intr = None
    if K is not None and rectified:
        color_intr = {"fx": K[0][0], "fy": K[1][1], "ppx": K[0][2], "ppy": K[1][2], "width": w, "height": h,
                      "model": "none", "coeffs": [0.0] * 5}
    depth = np.ascontiguousarray(view["depth"], dtype=np.float32)
    rgb = np.ascontiguousarray(view["rgb"], dtype=np.uint8)
    entry = {
        "name": name, "serial": m.get("serial"), "width": w, "height": h,
        "intrinsic_K": K, "color_intrinsics": color_intr,
        "distortion_model": m.get("distortion_model"),
        "distortion_coeffs": None if m.get("distortion_coeffs") is None else [float(c) for c in m["distortion_coeffs"]],
        "K_quality": m.get("K_quality"), "K_evidence": m.get("K_evidence"),     # validated 内参的完整产物（或 None）
        "cam2world_cv": _finite_matrix(m.get("cam2world_cv"), (4, 4)),          # 未标定时上游是全 NaN -> None
        "cam2world_source": m.get("cam2world_source"),
        "projection_valid": m.get("projection_valid") is True, "projection_limitation": m.get("projection_limitation"),
        "camera_geometry_valid": m.get("camera_geometry_valid") is True,
        "camera_geometry_limitation": m.get("camera_geometry_limitation"),
        "world_frame": m.get("world_frame", WORLD_FRAME), "time_base": m.get("time_base", TIME_BASE),
        "rgb_t_capture_monotonic_s": _opt_float(m.get("rgb_t_capture_monotonic_s")),
        "depth_t_capture_monotonic_s": _opt_float(m.get("depth_t_capture_monotonic_s")),
        "rgb_age_s": _opt_float(m.get("rgb_age_s")), "depth_age_s": _opt_float(m.get("depth_age_s")),
        "frame_age_s": _opt_float(m.get("frame_age_s")), "camera_timeout_s": _opt_float(m.get("camera_timeout_s")),
        "image_artifact": f"{name}.png", "depth_artifact": f"{name}_depth.npy",
        "image_color_order": "rgb", "image_rectified": rectified, "depth_unit": "m", "depth_invalid": "nan",
        "rgb_sha256": array_sha256(rgb), "depth_sha256": array_sha256(depth),
    }
    entry["meta_digest"] = _digest(entry)
    return entry


def loom_camera_meta(views: Mapping[str, Mapping[str, Any]], *, main: str = "cam_high") -> dict[str, Any]:
    """views = rpent_upstream_views.camera_obs_part(...)[1]（键 cam_high / cam_wrist）-> 只含 JSON 安全类型的 camera_meta。"""
    if main not in views:
        raise ValueError(f"main camera {main!r} not in views {sorted(views)}")
    extras = sorted(n for n in views if n != main)
    return {"schema": SCHEMA, "time_base": TIME_BASE, "world_frame": WORLD_FRAME,
            "observation_camera_map": {"main": main, **{f"extra_{i}": n for i, n in enumerate(extras)}},
            "cameras": {n: _entry_for(n, views[n]) for n in [main, *extras]}}


def loom_observation_artifacts(views: Mapping[str, Mapping[str, Any]], *, main: str = "cam_high") -> dict[str, Any]:
    """-> {"<cam>.png": uint8 HxWx3 RGB（去畸变）, "<cam>_depth.npy": float32 HxW 米（NaN 无效）, "camera_meta.json": dict}。
    由 Loom 侧原样存进 EnvState；文件名与 camera_meta 里的 image_artifact / depth_artifact 一致。"""
    meta = loom_camera_meta(views, main=main)
    out: dict[str, Any] = {}
    for name in meta["cameras"]:
        out[f"{name}.png"] = np.ascontiguousarray(views[name]["rgb"], dtype=np.uint8)
        out[f"{name}_depth.npy"] = np.ascontiguousarray(views[name]["depth"], dtype=np.float32)
    out["camera_meta.json"] = meta
    return out


# ---------------------------------------------------------------- 后端闸门
def _resolve(camera_meta: Mapping[str, Any], camera: str) -> tuple[dict | None, str | None]:
    if not isinstance(camera_meta, Mapping) or camera_meta.get("schema") != SCHEMA:
        return None, f"camera_meta is not {SCHEMA} (not produced by nero_loom_geometry.loom_camera_meta)"
    cams = camera_meta.get("cameras") or {}
    name = camera if camera in cams else (camera_meta.get("observation_camera_map") or {}).get(camera)
    if name not in cams:
        return None, f"unknown camera {camera!r}; available: {sorted(cams)}"
    return cams[name], None


def _integrity_problem(entry: Mapping[str, Any], depth) -> str | None:
    try:
        ok = entry.get("meta_digest") == _digest(entry)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        return f"{entry.get('name')}: meta_digest mismatch (camera_meta edited or not produced by loom_camera_meta)"
    if depth is None:
        return f"{entry['name']}: depth artifact missing"
    if array_sha256(np.asarray(depth)) != entry.get("depth_sha256"):
        return (f"{entry['name']}: depth array does not match depth_sha256 in camera_meta "
                "(different step / dtype / file)")
    return None


def _camera_problem(entry: Mapping[str, Any]) -> str | None:
    if entry.get("camera_geometry_valid") is not True:
        return str(entry.get("camera_geometry_limitation") or "camera geometry not valid")
    bad_k = pinhole_k_problem(entry.get("intrinsic_K"))
    if bad_k:
        return bad_k
    if not entry.get("image_rectified"):
        return "view is not on a zero-distortion (rectified) grid"
    bad_q = k_quality_problem(entry.get("K_quality"), entry.get("K_evidence"), serial=entry.get("serial"),
                              width=entry.get("width"), height=entry.get("height"), K=entry.get("intrinsic_K"),
                              distortion_coeffs=entry.get("distortion_coeffs"))
    if bad_q:
        return f"{bad_q}; no camera-frame output on the Loom path"
    return None


def _age_recheck(entry: Mapping[str, Any], now, max_age) -> str | None:
    if max_age is None:
        return None
    t_rgb, t_dep = entry.get("rgb_t_capture_monotonic_s"), entry.get("depth_t_capture_monotonic_s")
    if t_rgb is None or t_dep is None:
        return "camera_meta lacks per-stream capture timestamps; cannot recheck observation age"
    return "; ".join(p for p in (age_problem("rgb observation", float(now) - t_rgb, max_age),
                                 age_problem("depth observation", float(now) - t_dep, max_age)) if p) or None


def _base_problem(entry: Mapping[str, Any], bounds) -> str | None:
    if entry.get("projection_valid") is not True:
        return str(entry.get("projection_limitation") or "projection not valid")
    bad = se3_problem(entry.get("cam2world_cv"))
    if bad:
        return f"cam2world_cv {bad}"
    if bounds is None:
        return "UNAVAILABLE:workspace_unset (base_xyz_bounds not configured; no default volume on NERO)"
    return None


def _params(min_valid, depth_range_m, base_xyz_bounds, now_monotonic_s, max_observation_age_s):
    return _SG._check_params(min_valid, depth_range_m, base_xyz_bounds, now_monotonic_s, max_observation_age_s)


# ---------------------------------------------------------------- back_project
def back_project(camera_meta: Mapping[str, Any], depth: np.ndarray | None, *, camera: str, row: int, col: int,
                 window_radius: int = 2, min_valid_pixels: int = 5, depth_range_m: tuple[float, float] = (0.15, 2.0),
                 base_xyz_bounds=None, now_monotonic_s: float | None = None,
                 max_observation_age_s: float | None = None) -> dict[str, Any]:
    """一个像素 [row, col] -> nero_base 系点。字段同 Loom franka back_project，另加 state / reason / tier / point_camera。
    参数类型非法时抛 ValueError；数据或标定不满足时返回 ok=False、state=UNAVAILABLE。"""
    row = _check_int("row", row, minimum=-(2 ** 31))
    col = _check_int("col", col, minimum=-(2 ** 31))
    r = _check_int("window_radius", window_radius, minimum=0)
    n_min = _check_int("min_valid_pixels", min_valid_pixels, minimum=1)
    if n_min > (2 * r + 1) ** 2:
        raise ValueError(f"min_valid_pixels={n_min} exceeds the {2 * r + 1}x{2 * r + 1} window")
    lo, hi, bounds, max_age = _params(n_min, depth_range_m, base_xyz_bounds, now_monotonic_s, max_observation_age_s)
    out: dict[str, Any] = {"ok": False, "state": "UNAVAILABLE", "tier": "none", "camera": camera,
                           "pixel": [row, col], "point_base": None, "world_xyz": None, "coordinate_frame": WORLD_FRAME,
                           "depth_m": None, "point_camera": None, "valid_depth_pixels_in_window": 0,
                           "depth_window_radius": r, "cam2world_source": None, "source": "single_view_rgbd",
                           "reason": None}
    entry, why = _resolve(camera_meta, camera)
    if why:
        return {**out, "reason": why}
    out.update(camera=entry["name"], cam2world_source=entry.get("cam2world_source"))
    why = _integrity_problem(entry, depth)
    if why:
        return {**out, "reason": why}
    d = np.asarray(depth)
    h, w = d.shape[:2]
    if not (0 <= row < h and 0 <= col < w):
        return {**out, "reason": f"pixel [{row}, {col}] out of image bounds [{h}, {w}]"}
    why = _camera_problem(entry) or _age_recheck(entry, now_monotonic_s, max_age)
    if why:
        return {**out, "reason": why}
    win = d[max(0, row - r):row + r + 1, max(0, col - r):col + r + 1].astype(np.float64).ravel()
    good = win[np.isfinite(win) & (win > 0) & (win >= lo) & (win <= hi)]
    out["valid_depth_pixels_in_window"] = int(good.size)
    if good.size < n_min:
        return {**out, "reason": f"too few valid depth pixels in window ({good.size} < {n_min}; "
                                 f"range {lo:g}-{hi:g} m)"}
    z = float(np.median(good))
    K = np.asarray(entry["intrinsic_K"], dtype=np.float64)
    p_cam = np.array([(col - K[0, 2]) * z / K[0, 0], (row - K[1, 2]) * z / K[1, 1], z])
    out.update(tier="camera", depth_m=round(z, _ROUND), point_camera=_rvec(p_cam))
    why = _base_problem(entry, bounds)
    if why:
        return {**out, "reason": why}
    T = np.asarray(entry["cam2world_cv"], dtype=np.float64)
    p_base = T[:3, :3] @ p_cam + T[:3, 3]
    outside = [ax for ax, v, a, b in zip("xyz", p_base, bounds[0], bounds[1]) if not a <= v <= b]
    if outside:
        return {**out, "reason": f"base point is outside base_xyz_bounds on axis/axes {','.join(outside)}"}
    pb = _rvec(p_base)
    return {**out, "ok": True, "state": "OK", "tier": "base", "point_base": pb, "world_xyz": list(pb)}


# ---------------------------------------------------------------- back_project_correspondence
def confidence_from_delta(delta_m: float) -> dict[str, Any]:
    """同 Loom robots/franka/perception.py:837 `_confidence_from_delta`（阈值 15 / 30 / 60 mm）。"""
    d = float(delta_m)
    level = "high" if d <= 0.015 else "medium" if d <= 0.03 else "low" if d <= 0.06 else "very_low"
    return {"score": round(max(0.0, min(1.0, 1.0 - d / 0.08)), 3), "level": level, "base_point_delta_m": round(d, 5),
            "meaning": "Confidence is based on disagreement between independently back-projected wrist and "
                       "third-person base-frame points."}


def _confidence_unavailable(reason: str) -> dict[str, Any]:
    return {"score": None, "level": "unavailable", "reason": reason}


def _compact(res: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if res is None:
        return None
    keys = ("ok", "state", "tier", "camera", "pixel", "point_base", "point_camera", "depth_m",
            "valid_depth_pixels_in_window", "cam2world_source", "reason")
    return {k: res[k] for k in keys if k in res}


def back_project_correspondence(camera_meta: Mapping[str, Any], depths: Mapping[str, np.ndarray], *, wrist_row: int,
                                wrist_col: int, third_person_row: int | None = None,
                                third_person_col: int | None = None, **check_kw) -> dict[str, Any]:
    """腕部像素（必填）+ 可选的 cam_high 对应像素 -> 基座系点。语义同 Loom franka back_project_correspondence：
    两路基座系点都可用且相差 <= 30 mm 时取平均（multi_view_fused），否则用腕部点。
    腕部基座系点不可用时整次调用 UNAVAILABLE，**不退回**只用 cam_high 的结果。check_kw 同 back_project 的检查参数。"""
    if (third_person_row is None) != (third_person_col is None):
        raise ValueError("third_person_row and third_person_col must be given together (or neither)")
    cw, ch = CORRESPONDENCE_CAMERAS["wrist"], CORRESPONDENCE_CAMERAS["third_person"]
    wrist = back_project(camera_meta, depths.get(cw), camera=cw, row=wrist_row, col=wrist_col, **check_kw)
    third = None
    if third_person_row is not None:
        third = back_project(camera_meta, depths.get(ch), camera=ch, row=third_person_row, col=third_person_col,
                             **check_kw)
    out: dict[str, Any] = {
        "ok": False, "state": "UNAVAILABLE", "reason": None, "point_base": None, "coordinate_frame": WORLD_FRAME,
        "source": "wrist_only",
        "pixel_correspondence": {"third_person": None if third is None else [int(third_person_row),
                                                                             int(third_person_col)],
                                 "wrist": [int(wrist_row), int(wrist_col)]},
        "confidence": _confidence_unavailable("third-person correspondence not provided"),
        "warnings": [], "diagnostics": {"fusion_enabled": False, "wrist": _compact(wrist), "third_person": _compact(third)},
    }
    if third is not None and not third["ok"]:
        out["warnings"].append(f"third_person: {third['reason']}")
    if not wrist["ok"]:
        out["reason"] = f"wrist: {wrist['reason']}"
        out["confidence"] = _confidence_unavailable("wrist projection unavailable")
        return out
    pw = np.asarray(wrist["point_base"], dtype=np.float64)
    out.update(ok=True, state="OK", point_base=wrist["point_base"], point_base_wrist=wrist["point_base"])
    if third is None:
        return out
    if not third["ok"]:
        out["confidence"] = _confidence_unavailable(f"third-person projection unavailable: {third['reason']}")
        return out
    pt = np.asarray(third["point_base"], dtype=np.float64)
    delta = float(np.linalg.norm(pw - pt))
    conf = confidence_from_delta(delta)
    out.update(point_base_third_person=third["point_base"], base_point_delta_m=round(delta, 5), confidence=conf)
    if conf["level"] in ("high", "medium"):
        out.update(point_base=_rvec((pw + pt) / 2.0), source="multi_view_fused")
        out["diagnostics"]["fusion_enabled"] = True
    else:
        out["source"] = "wrist_with_low_confidence_third_person_check"
    return out


# ---------------------------------------------------------------- segment
def _view_from_entry(entry: Mapping[str, Any], depth: np.ndarray) -> dict[str, Any]:
    meta = {"name": entry["name"], "intrinsic_K": np.asarray(entry["intrinsic_K"] or np.full((3, 3), np.nan)),
            "K_quality": entry.get("K_quality"), "K_evidence": entry.get("K_evidence"),
            "serial": entry.get("serial"), "width": entry.get("width"), "height": entry.get("height"),
            "camera_geometry_valid": entry.get("camera_geometry_valid"),
            "camera_geometry_limitation": entry.get("camera_geometry_limitation"),
            "distortion_coeffs": [0.0] * 5 if entry.get("image_rectified") else [1.0],
            "projection_valid": entry.get("projection_valid"),
            "projection_limitation": entry.get("projection_limitation"),
            "cam2world_cv": entry.get("cam2world_cv"), "cam2world_source": entry.get("cam2world_source"),
            "world_frame": entry.get("world_frame", WORLD_FRAME),
            "rgb_t_capture_monotonic_s": entry.get("rgb_t_capture_monotonic_s"),
            "depth_t_capture_monotonic_s": entry.get("depth_t_capture_monotonic_s")}
    return {"rgb": None, "depth": np.asarray(depth, dtype=np.float32), "camera_meta": meta}


def localize_segment(sam3_response: Mapping[str, Any], camera_meta: Mapping[str, Any], depth: np.ndarray | None, *,
                     camera: str, min_valid_depth_pixels: int = 25, depth_range_m: tuple[float, float] = (0.15, 2.0),
                     base_xyz_bounds=None, now_monotonic_s: float | None = None,
                     max_observation_age_s: float | None = None,
                     image_rgb: np.ndarray | None = None) -> dict[str, Any]:
    """Loom sam3_server 的 SegmentResponse（dict）-> 字段同 dual_franka segment 的定位结果。
    point_xyz 只放基座系点；基座系不可用时为 None，world_error 写原因；point_camera_xyz 只是诊断。
    image_rgb：送给 SAM3 的那张图（EnvState 读回的 <cam>.png）。给了就核对它等于 camera_meta 的 rgb_sha256，
    防止 mask 来自另一张图（例如未去畸变的原图）而深度来自本次快照。"""
    _, _, bounds, max_age = _params(min_valid_depth_pixels, depth_range_m, base_xyz_bounds, now_monotonic_s,
                                    max_observation_age_s)
    found = bool(sam3_response.get("found"))
    out: dict[str, Any] = {"ok": False, "found": found, "state": "UNAVAILABLE", "tier": "none", "camera": camera,
                           "score": sam3_response.get("score"), "box": sam3_response.get("box"),
                           "mask_shape": sam3_response.get("mask_shape"), "point_xyz": None,
                           "coordinate_frame": WORLD_FRAME, "point_camera_xyz": None, "mask_pixels": 0,
                           "valid_depth_pixels": 0, "valid_localization_pixels": 0, "world_error": None,
                           "reason": None, "cam2world_source": None}

    def fail(reason: str, **extra) -> dict[str, Any]:
        return {**out, **extra, "reason": reason, "world_error": reason}

    if not found:
        return fail(str(sam3_response.get("reason") or "SAM3 found no mask"))
    entry, why = _resolve(camera_meta, camera)
    if why:
        return fail(why)
    out.update(camera=entry["name"], cam2world_source=entry.get("cam2world_source"))
    why = _integrity_problem(entry, depth)
    if why:
        return fail(why)
    if image_rgb is not None and array_sha256(np.asarray(image_rgb)) != entry.get("rgb_sha256"):
        return fail(f"{entry['name']}: segmented image does not match rgb_sha256 in camera_meta "
                    "(different step / unrectified frame)")
    try:
        mask = _SG.decode_mask_png_base64(sam3_response["mask_png_base64"], sam3_response.get("mask_shape"))
    except (KeyError, TypeError, ValueError) as e:
        return fail(f"SAM3 mask could not be decoded: {e}")
    why = _camera_problem(entry) or _age_recheck(entry, now_monotonic_s, max_age)
    if why:
        return fail(why, mask_pixels=int(np.count_nonzero(mask)))
    loc = _SG.localize_mask(mask, _view_from_entry(entry, depth), min_valid_depth_pixels=min_valid_depth_pixels,
                            depth_range_m=depth_range_m, base_xyz_bounds=bounds)
    cam, base = loc["camera"], loc["base"]
    out.update(mask_pixels=int(loc["mask"]["mask_pixels"]), valid_depth_pixels=int(cam.get("valid_depth_pixels") or 0))
    if cam["state"] != "AVAILABLE":
        return fail(str(cam.get("reason")))
    out.update(tier="camera", point_camera_xyz=_rvec(cam["point_xyz"]))
    why = _base_problem(entry, bounds)
    if why:
        return fail(why)
    if base["state"] != "AVAILABLE":
        return fail(str(base.get("reason")))
    return {**out, "ok": True, "state": "OK", "tier": "base", "point_xyz": _rvec(base["point_xyz"]),
            "valid_localization_pixels": int(base["used_points"])}


# ---------------------------------------------------------------- view_perception_setup
def perception_setup(camera_meta: Mapping[str, Any]) -> dict[str, Any]:
    """给 Loom view_perception_setup 用的摘要：每台相机的内参、标定来源、投影是否可用及原因。"""
    if not isinstance(camera_meta, Mapping) or camera_meta.get("schema") != SCHEMA:
        return {"error": f"camera_meta is not {SCHEMA}", "cameras": {}}
    cams = {}
    for name, e in (camera_meta.get("cameras") or {}).items():
        try:
            digest_ok = e.get("meta_digest") == _digest(e)
        except (TypeError, ValueError):
            digest_ok = False
        c2w = e.get("cam2world_cv")
        cams[name] = {
            "serial": e.get("serial"), "width": e.get("width"), "height": e.get("height"),
            "color_intrinsics": e.get("color_intrinsics"), "K_quality": e.get("K_quality"),
            "cam2world_source": e.get("cam2world_source"),
            "cam2world_translation_m": None if c2w is None or not e.get("projection_valid")
            else _rvec(np.asarray(c2w)[:3, 3]),
            "projection_valid": bool(e.get("projection_valid")) and digest_ok,
            "projection_limitation": e.get("projection_limitation") if digest_ok else "meta_digest mismatch",
            "camera_geometry_valid": e.get("camera_geometry_valid"),
            "camera_geometry_limitation": e.get("camera_geometry_limitation"),
            "meta_digest_ok": digest_ok,
        }
    return {"schema": SCHEMA, "world_frame": camera_meta.get("world_frame"),
            "observation_camera_map": camera_meta.get("observation_camera_map"), "cameras": cams,
            "matrix_maps": "cam2world_cv: camera optical-frame point -> nero_base point",
            "current_policy": (
                "back_project / back_project_correspondence / segment take pixels on the rectified images and return "
                "points in nero_base. The tools own depth lookup, intrinsics and validated hand-eye calibration; "
                "callers must not compute camera transforms. When calibration, intrinsics, freshness, wrist "
                "stillness or the workspace volume are not satisfied, the tools return state=UNAVAILABLE with a "
                "reason and no base-frame point (no approximation).")}

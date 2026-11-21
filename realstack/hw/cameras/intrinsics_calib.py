"""彩色内参的标定产物，以及"有证据才可用"的唯一判定（new-machine-8f；Codex 内参 validated 请求，to_codex #47）。

K_quality 只认下面四个值，其他值（拼错、手填、None）一律拒绝：
  factory              出厂内参（原分辨率，或同宽高比缩放），可用于投影。
  validated            ChArUco 标定、再经独立留出图验证通过的内参。camera_meta 里**必须**同时带 K_evidence，
                       即完整的 validated 产物；产物和本帧的相机序列号、分辨率、K（原始网格时还有畸变）逐项一致，
                       才可用于投影。只把 tag 改成 validated（没有 K_evidence，或者 K_evidence 不合格）一律拒绝。
  measured_unverified  SIFT 实测映射这类，没经标定板复核：只作诊断，不可执行（D18）。不会被改名成 factory。
  unknown_unverified   来源认不出：同上。

产物格式和 perception.handeye 的一样：字段与 Codex CalibrationArtifact 对应，checksum 算法相同
（sha256(json.dumps(payload, sort_keys, separators=(",",":"), allow_nan=False))）。本模块放在 hw/cameras，
因为相机视图层 rpent_views 要用它，而分层规则不允许 hw 引用 perception；测试会核对 checksum 与 handeye 逐字节一致。
kind 是 K_cam_high / K_cam_wrist，payload_schema 是 nero.calib.color_intrinsics.v1。
内参针对**原始（带畸变）彩色网格**：给定宽高，畸变用 plumb_bob [k1, k2, p1, p2, k3]。
去畸变网格沿用 realstack 的约定：K_rect = K，畸变为 0。

流程：
  1. 上机拍 ChArUco 拟合集，用 cv2 标定得到 K、畸变、总体重投影 rms，以及每张图的角点数和重投影误差。
     求解这一步 PARKED：还没有标定板，也没上过机，上机时再补。
  2. payload_intrinsics + make_intrinsics_artifact 生成产物：闸门通过是 candidate，不通过是 rejected。
  3. 另拍一组**留出图**，不参与拟合，按图像 sha256 检查与拟合集不相交。用 candidate 的 K 和畸变跑
     handeye.detect_board_pose，得到每张图的角点数和重投影误差，交给 holdout_validation。
  4. promote_intrinsics 升级为 validated：生成新的 artifact_id 和 checksum，验证证据写进 payload。
升级和运行时校验都**按原始数字重算**闸门，不信产物里记录的 passed / gate_failures。
运行时 k_quality_problem() 是唯一判定入口：rpent_views、rpent_upstream_views、nero_loom_geometry、rpent_segment
都调用它。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "K_QUALITIES", "K_QUALITIES_EXECUTABLE", "K_QUALITIES_DIAGNOSTIC", "KINDS", "SCHEMA", "IntrinsicsGates",
    "payload_intrinsics", "evaluate_intrinsics_gates", "make_intrinsics_artifact", "holdout_validation",
    "promote_intrinsics", "intrinsics_artifact_problem", "k_quality_problem", "dist_dict", "dist_coeffs", "checksum",
]

K_QUALITIES = ("factory", "validated", "measured_unverified", "unknown_unverified")
K_QUALITIES_EXECUTABLE = ("factory", "validated")
K_QUALITIES_DIAGNOSTIC = ("measured_unverified", "unknown_unverified")   # 只有 allow_degraded 的诊断路径会接受
SCHEMA = "nero.calib.color_intrinsics.v1"
KINDS = {"K_cam_high": {"schema": SCHEMA, "camera": "cam_high"},
         "K_cam_wrist": {"schema": SCHEMA, "camera": "cam_wrist"}}
DIST_ORDER = ("k1", "k2", "p1", "p2", "k3")       # plumb_bob = OpenCV 前 5 项
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_K_ATOL = 1e-6                                     # K 逐项比较的容差（JSON 往返后的浮点误差）


def checksum(payload: Mapping[str, Any]) -> str:
    """与 perception.handeye.checksum 相同的算法（测试核对）。"""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class IntrinsicsGates:
    """暂定值，上机前由用户或现场调整。
    - 拟合：图数、每张图的角点数、单张和总体重投影误差、角点覆盖率（0..1，由求解端算）；
    - 留出：图数、单张重投影误差的 p95。
    单张 ≤ 1 px、角点 ≥ 15 与 handeye.QualityGates 一致。"""
    min_views: int = 15
    min_corners: int = 15
    max_rms_px: float = 0.5
    max_view_rms_px: float = 1.0
    min_coverage: float = 0.6
    min_holdout_views: int = 5
    max_holdout_rms_px_p95: float = 1.0


def dist_coeffs(dist: Mapping[str, float] | Sequence[float] | None) -> list[float]:
    """realstack 的畸变 dict（k1..p2）或长度 5 的序列 -> plumb_bob [k1, k2, p1, p2, k3]。None 表示全 0。"""
    if dist is None:
        return [0.0] * 5
    if isinstance(dist, Mapping):
        return [float(dist.get(k, 0.0)) for k in DIST_ORDER]
    v = [float(x) for x in dist]
    if len(v) != 5:
        raise ValueError(f"plumb_bob distortion needs 5 coefficients, got {len(v)}")
    return v


def dist_dict(coeffs: Sequence[float]) -> dict[str, float]:
    """plumb_bob [k1, k2, p1, p2, k3] -> realstack 畸变 dict（depth_register / rpent_views 用的格式）。"""
    return dict(zip(DIST_ORDER, dist_coeffs(coeffs)))


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _pinhole_K(K: Any) -> np.ndarray:
    a = np.asarray(K, dtype=np.float64)
    if a.shape != (3, 3) or not np.isfinite(a).all():
        raise ValueError("K must be a finite 3x3 matrix")
    if not (a[0, 0] > 0 and a[1, 1] > 0 and a[0, 1] == 0 and a[1, 0] == 0 and a[2, 0] == 0 and a[2, 1] == 0
            and a[2, 2] == 1):
        raise ValueError("K must be a zero-skew pinhole matrix with fx, fy > 0")
    return a


def _hash_problems(hashes: Any, what: str) -> list[str]:
    if not isinstance(hashes, (list, tuple)) or not all(isinstance(h, str) and _SHA256.match(h) for h in hashes):
        return [f"{what}: image_sha256 must be a list of lowercase sha256 hex strings"]
    if len(set(hashes)) != len(hashes):
        return [f"{what}: duplicate image_sha256 (the same image counted twice)"]
    return []


def _view_problems(detections: Any, hashes: Any, *, what: str, min_views: int, min_corners: int,
                   max_view_rms: float | None) -> tuple[list[str], list[float]]:
    fails = _hash_problems(hashes, what)
    if not isinstance(detections, (list, tuple)):
        return fails + [f"{what}: detections must be a list"], []
    if isinstance(hashes, (list, tuple)) and len(hashes) != len(detections):
        fails.append(f"{what}: {len(hashes)} image hashes for {len(detections)} detections")
    if len(detections) < min_views:
        fails.append(f"{what}: views {len(detections)} < {min_views}")
    rms = []
    for i, d in enumerate(detections):
        if not isinstance(d, Mapping):
            fails.append(f"{what} view {i}: board not detected")
            continue
        n, r = d.get("n_corners"), d.get("reprojection_rms_px")
        if not (_finite(n) and _finite(r) and float(r) >= 0):
            fails.append(f"{what} view {i}: n_corners / reprojection_rms_px missing or not finite")
            continue
        rms.append(float(r))
        if int(n) < min_corners:
            fails.append(f"{what} view {i}: corners {int(n)} < {min_corners}")
        if max_view_rms is not None and float(r) > max_view_rms:
            fails.append(f"{what} view {i}: reprojection {float(r):.3f}px > {max_view_rms}")
    return fails, rms


def evaluate_intrinsics_gates(report: Mapping[str, Any], detections: Sequence[Mapping[str, Any] | None],
                              image_sha256: Sequence[str], gates: IntrinsicsGates = IntrinsicsGates()) -> list[str]:
    """拟合集闸门 -> 不通过的原因列表（空 = 通过）。report 要有 rms_px（总体重投影）和 coverage（0..1）。"""
    fails, _ = _view_problems(detections, image_sha256, what="fit", min_views=gates.min_views,
                              min_corners=gates.min_corners, max_view_rms=gates.max_view_rms_px)
    rms, cov = report.get("rms_px"), report.get("coverage")
    if not (_finite(rms) and float(rms) >= 0):
        fails.append("fit: rms_px missing or not finite")
    elif float(rms) > gates.max_rms_px:
        fails.append(f"fit: overall reprojection {float(rms):.3f}px > {gates.max_rms_px}")
    if not (_finite(cov) and 0.0 <= float(cov) <= 1.0):
        fails.append("fit: coverage missing or not in [0, 1]")
    elif float(cov) < gates.min_coverage:
        fails.append(f"fit: corner coverage {float(cov):.2f} < {gates.min_coverage}")
    return fails


def payload_intrinsics(kind: str, K: Any, distortion: Mapping[str, float] | Sequence[float], *, width: int, height: int,
                       stream_profile: Mapping[str, Any], report: Mapping[str, Any],
                       detections: Sequence[Mapping[str, Any] | None], image_sha256: Sequence[str],
                       board: Mapping[str, Any], gates: IntrinsicsGates = IntrinsicsGates()) -> dict:
    """内参产物 payload（JSON 可序列化，无 NaN）。闸门通过也只是 candidate，留出验证通过后才能升级为 validated。
    stream_profile：标定时彩色流的 width / height / fps / format，必须和运行时一致。
    board：标定板规格（例如 dataclasses.asdict(perception.handeye.UPSTREAM_BOARD)）。"""
    if kind not in KINDS:
        raise ValueError(f"unknown intrinsics kind {kind!r}; expected one of {sorted(KINDS)}")
    Ka = _pinhole_K(K)
    D = dist_coeffs(distortion)
    if not all(math.isfinite(c) for c in D):
        raise ValueError("distortion coefficients must be finite")
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError("width / height must be positive")
    sp = dict(stream_profile or {})
    if (sp.get("width"), sp.get("height")) != (w, h):
        raise ValueError(f"stream_profile {sp.get('width')}x{sp.get('height')} != intrinsics grid {w}x{h}")
    fails = evaluate_intrinsics_gates(report, detections, image_sha256, gates)
    return {
        "schema": SCHEMA, "kind": kind, "camera": KINDS[kind]["camera"], "grid": "color_raw",
        "width": w, "height": h, "K": Ka.tolist(), "distortion_model": "plumb_bob", "distortion_coeffs": D,
        "stream_profile": json.loads(json.dumps(sp, default=str)),
        "status": "candidate_requires_independent_validation" if not fails else "rejected_by_quality_gates",
        "gate_failures": fails, "gates": asdict(gates), "board": dict(board), "method": "charuco_calibrate_camera",
        "report": {"rms_px": float(report["rms_px"]) if _finite(report.get("rms_px")) else None,
                   "coverage": float(report["coverage"]) if _finite(report.get("coverage")) else None,
                   "n_views": len(detections)},
        "detections": [None if d is None else {"n_corners": int(d["n_corners"]),
                                               "reprojection_rms_px": float(d["reprojection_rms_px"])}
                       for d in detections],
        "image_sha256": list(image_sha256),
    }


def make_intrinsics_artifact(payload: Mapping[str, Any], *, source: str, sensor_serial: str | None,
                             created_at_utc: str | None = None, valid_until_utc: str | None = None,
                             version: str = "1") -> dict:
    """-> dict，字段与 handeye.make_artifact 相同（对应 Codex CalibrationArtifact）。"""
    kind = payload.get("kind")
    if kind not in KINDS:
        raise ValueError(f"unknown intrinsics kind {kind!r}")
    digest = checksum(payload)
    rms = (payload.get("report") or {}).get("rms_px")
    return {
        "artifact_id": f"{kind}-{digest[:12]}", "kind": kind, "version": str(version),
        "payload_schema": KINDS[kind]["schema"], "payload": json.loads(json.dumps(payload, allow_nan=False)),
        "checksum_sha256": digest,
        "created_at_utc": created_at_utc or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source, "robot_serial": None, "sensor_serial": sensor_serial,
        "uncertainty": None if rms is None else {"reprojection_rms_px": float(rms)}, "valid_until_utc": valid_until_utc,
    }


def _holdout_failures(fit_hashes: Any, validation: Mapping[str, Any], gates: IntrinsicsGates) -> list[str]:
    """按留出验证的原始数字重算闸门（不信 validation["passed"]）。"""
    hashes = validation.get("image_sha256")
    fails, rms = _view_problems(validation.get("detections"), hashes, what="holdout",
                                min_views=gates.min_holdout_views, min_corners=gates.min_corners, max_view_rms=None)
    if isinstance(hashes, (list, tuple)) and isinstance(fit_hashes, (list, tuple)):
        shared = set(hashes) & set(fit_hashes)
        if shared:
            fails.append(f"holdout: {len(shared)} image(s) also used for the fit (not independent)")
    if rms:
        p95 = float(np.percentile(rms, 95))
        if p95 > gates.max_holdout_rms_px_p95:
            fails.append(f"holdout: reprojection p95 {p95:.3f}px > {gates.max_holdout_rms_px_p95}")
    return fails


def holdout_validation(art: Mapping[str, Any], detections: Sequence[Mapping[str, Any] | None],
                       image_sha256: Sequence[str], *, gates: IntrinsicsGates = IntrinsicsGates()) -> dict:
    """独立验证：留出图（不参与拟合）用 candidate 的 K 和畸变跑 handeye.detect_board_pose 的结果。
    检测不到板的图传 None，算作失败（不能悄悄丢掉）。"""
    dets = [None if d is None else {"n_corners": int(d["n_corners"]), "reprojection_rms_px": float(d["reprojection_rms_px"])}
            for d in detections]
    v = {"artifact_id": art.get("artifact_id"), "method": "charuco_holdout_reprojection", "detections": dets,
         "image_sha256": list(image_sha256), "thresholds": asdict(gates)}
    rms = [d["reprojection_rms_px"] for d in dets if d is not None]
    v["reprojection_rms_px_p95"] = float(np.percentile(rms, 95)) if rms else None
    fails = _holdout_failures((art.get("payload") or {}).get("image_sha256"), v, gates)
    v.update(n=len(dets), passed=not fails, failures=fails)
    return v


def _envelope_problem(art: Any) -> str | None:
    if not isinstance(art, Mapping) or not isinstance(art.get("payload"), Mapping):
        return "not an intrinsics artifact (no payload)"
    kind = art.get("kind")
    if kind not in KINDS or art.get("payload_schema") != KINDS[kind]["schema"] or art["payload"].get("kind") != kind:
        return f"kind / payload_schema not an intrinsics artifact ({kind!r}, {art.get('payload_schema')!r})"
    try:
        ok = checksum(art["payload"]) == art.get("checksum_sha256")
    except (TypeError, ValueError):
        ok = False
    if not ok:
        return "checksum mismatch (payload edited after the artifact was made)"
    return None


def promote_intrinsics(art: Mapping[str, Any], validation: Mapping[str, Any], *,
                       gates: IntrinsicsGates = IntrinsicsGates(), created_at_utc: str | None = None) -> dict:
    """candidate 加一份通过的留出验证 -> 新的 validated 产物。任何前提不满足都抛 ValueError，不做降级处理。"""
    bad = _envelope_problem(art)
    if bad:
        raise ValueError(bad)
    p = art["payload"]
    if p.get("status") != "candidate_requires_independent_validation":
        raise ValueError(f"only a candidate artifact can be promoted (status {p.get('status')!r})")
    if not art.get("sensor_serial"):
        raise ValueError("intrinsics artifact must record sensor_serial before it can be validated")
    fit = evaluate_intrinsics_gates(p.get("report") or {}, p.get("detections"), p.get("image_sha256"), gates)
    if fit:
        raise ValueError(f"fit evidence fails the gates: {fit}")
    if validation.get("artifact_id") != art.get("artifact_id"):
        raise ValueError(f"validation artifact_id {validation.get('artifact_id')!r} != {art.get('artifact_id')!r}")
    hold = _holdout_failures(p.get("image_sha256"), validation, gates)
    if hold:
        raise ValueError(f"holdout validation fails the gates: {hold}")
    payload = json.loads(json.dumps(p))
    payload.update(status="validated", validated_from=art["artifact_id"], validation=json.loads(json.dumps(validation)))
    return make_intrinsics_artifact(payload, source=art.get("source", ""), sensor_serial=art["sensor_serial"],
                                    created_at_utc=created_at_utc, valid_until_utc=art.get("valid_until_utc"),
                                    version=art.get("version", "1"))


def intrinsics_artifact_problem(art: Any, *, gates: IntrinsicsGates = IntrinsicsGates()) -> str | None:
    """运行时校验一个声称 validated 的内参产物。-> None 表示可用，否则返回原因。"""
    bad = _envelope_problem(art)
    if bad:
        return bad
    p = art["payload"]
    if p.get("status") != "validated" or not p.get("validated_from"):
        return f"status {p.get('status')!r} is not 'validated' (or validated_from missing)"
    if not art.get("sensor_serial"):
        return "artifact does not record sensor_serial"
    try:
        _pinhole_K(p.get("K"))
        D = dist_coeffs(p.get("distortion_coeffs"))
    except (TypeError, ValueError) as e:
        return f"artifact K / distortion invalid: {e}"
    if p.get("distortion_model") != "plumb_bob" or p.get("grid") != "color_raw" or not all(math.isfinite(c) for c in D):
        return "artifact distortion_model / grid not plumb_bob on color_raw"
    fit = evaluate_intrinsics_gates(p.get("report") or {}, p.get("detections"), p.get("image_sha256"), gates)
    if fit or p.get("gate_failures"):
        return f"fit evidence fails the gates: {fit or p.get('gate_failures')}"
    v = p.get("validation")
    if not isinstance(v, Mapping) or v.get("artifact_id") != p.get("validated_from"):
        return "holdout validation missing or not for the candidate this artifact was promoted from"
    hold = _holdout_failures(p.get("image_sha256"), v, gates)
    if hold:
        return f"holdout validation fails the gates: {hold}"
    return None


def k_quality_problem(k_quality: Any, k_evidence: Any, *, serial: Any, width: Any, height: Any, K: Any,
                      distortion_coeffs: Sequence[float] | None = None,
                      gates: IntrinsicsGates = IntrinsicsGates()) -> str | None:
    """彩色 K 能不能用于相机系或基座系输出的唯一判定。-> None 表示可以，否则返回原因（以原因码开头）。
    K / distortion_coeffs：这一帧实际用来投影的 K，以及该网格的畸变。去畸变网格传全 0 或 None，此时 K_rect = K。
    validated 要求 k_evidence 是一个合格的 validated 产物，并且序列号、宽高、K（原始网格时还有畸变）与本帧一致。"""
    if k_quality == "factory":
        return None
    if not isinstance(k_quality, str) or k_quality not in K_QUALITIES:
        return f"COLOR_K_QUALITY_UNKNOWN ({k_quality!r}; expected one of {list(K_QUALITIES)})"
    if k_quality in K_QUALITIES_DIAGNOSTIC:
        return f"COLOR_K_UNVERIFIED ({k_quality}): not factory / not board-validated (D18)"
    # validated
    if k_evidence is None:
        return "COLOR_K_VALIDATED_WITHOUT_EVIDENCE: K_quality is 'validated' but no K_evidence artifact is attached"
    bad = intrinsics_artifact_problem(k_evidence, gates=gates)
    if bad:
        return f"COLOR_K_EVIDENCE_INVALID: {bad}"
    p = k_evidence["payload"]
    if not serial or serial != k_evidence.get("sensor_serial"):
        return f"COLOR_K_EVIDENCE_MISMATCH: camera serial {serial!r} != artifact {k_evidence.get('sensor_serial')!r}"
    try:
        wh = (int(width), int(height))
    except (TypeError, ValueError):
        wh = None
    if wh != (p["width"], p["height"]):
        return f"COLOR_K_EVIDENCE_MISMATCH: image {width}x{height} != artifact grid {p['width']}x{p['height']}"
    try:
        Kv = np.asarray(K, dtype=np.float64)
        same_k = Kv.shape == (3, 3) and bool(np.allclose(Kv, np.asarray(p["K"], dtype=np.float64), rtol=0, atol=_K_ATOL))
    except (TypeError, ValueError):
        same_k = False
    if not same_k:
        return "COLOR_K_EVIDENCE_MISMATCH: K in use differs from the validated artifact K"
    try:
        D = dist_coeffs(distortion_coeffs)
    except (TypeError, ValueError):
        return "COLOR_K_EVIDENCE_MISMATCH: distortion coefficients unreadable"
    if any(D) and not np.allclose(D, p["distortion_coeffs"], rtol=0, atol=1e-9):
        return "COLOR_K_EVIDENCE_MISMATCH: raw-grid distortion differs from the validated artifact"
    return None

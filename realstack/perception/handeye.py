"""手眼 / TCP 标定：ChArUco 检测、求解、质量闸门、标定产物。

new-machine-6a 负责；决策见 docs/rpent_coordination/decisions.md D21-D23。

现在（没有硬件也能做）已实现：
  - 板子规格
  - ChArUco 位姿检测
  - eye-to-hand（cam_high）/ eye-in-hand（cam_wrist）求解
  - 一致性残差、留一法稳定性、旋转激励
  - 质量闸门
  - 标定产物打包与校验。产物字段与 Codex 的 realstack.rpent.calibration.CalibrationArtifact 一一对应，
    checksum 算法相同（sha256(json.dumps(payload, sort_keys, separators=(",",":"), allow_nan=False))）。

  - TCP 尖端定点标定（pivot）：尖端顶住同一点换 N 个姿态，用最小二乘解出尖端在法兰系里的位置。
  - 独立验证与升级：touch_validation 比较产物预测的点和尖端实际触碰到的点；通过后 promote_validated
    把 candidate 产物改写成 status "validated"（新的 artifact_id 和 checksum，验证证据写进 payload）。

PARKED（还没有标定板，也没上过机）：
  - 采样流程：把机械臂移到 N 个姿态，读法兰位姿，拍照。
  - 独立验证：比如用尖端触碰已知点。
  机械臂法兰位姿 T_base_flange 由 realstack 机械臂侧（b8）提供，来源是 SDK get_flange_pose 或 URDF FK，
  这两者已离线核对一致（D14）。

坐标约定：T_a_b 把 b 系的点变到 a 系，即 p_a = T_a_b @ p_b（4x4，单位米）。
  - eye-to-hand：相机固定，板装在法兰上。未知量 X = T_base_cam、Y = T_flange_board，
    每个样本满足 T_base_flange_i @ Y = X @ T_cam_board_i。
  - eye-in-hand：相机装在法兰上，板固定。未知量 X = T_flange_cam、Y = T_base_board，
    每个样本满足 T_base_flange_i @ X @ T_cam_board_i = Y。
产物 kind 与 Codex 的 required_calibrations 同名：T_base_cam_high、T_ee_cam_wrist（ee 指法兰）、T_tcp_flange。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "CharucoSpec", "UPSTREAM_BOARD", "QualityGates", "KINDS", "make_board", "detect_board_pose",
    "solve_eye_to_hand", "solve_eye_in_hand", "evaluate_gates", "checksum", "make_artifact", "verify_artifact",
    "uncertainty_from_report",
    "save_artifact", "load_artifact", "payload_extrinsic",
    "TcpGates", "solve_tcp_pivot", "evaluate_tcp_gates", "tcp_matrix", "payload_tcp", "uncertainty_from_tcp_report",
    "VALIDATION_MAX_MM_P95", "REQUIRED_SERIALS", "touch_validation", "promote_validated", "artifact_is_validated",
    "FLANGE_SOURCE_KINDS", "flange_source_problem", "flange_source_mismatch",
]

KINDS = {
    "T_base_cam_high": {"schema": "nero.calib.T_base_cam.v1", "from_frame": "cam_high_color_optical",
                        "to_frame": "nero_base", "mode": "eye_to_hand"},
    "T_ee_cam_wrist": {"schema": "nero.calib.T_flange_cam.v1", "from_frame": "cam_wrist_color_optical",
                       "to_frame": "nero_flange", "mode": "eye_in_hand"},
    "T_tcp_flange": {"schema": "nero.calib.T_flange_tcp.v1", "from_frame": "nero_tcp", "to_frame": "nero_flange",
                     "mode": "tcp"},
}


@dataclass(frozen=True)
class CharucoSpec:
    squares_x: int = 6
    squares_y: int = 8
    square_m: float = 0.025
    marker_m: float = 0.018
    dictionary: str = "DICT_4X4_100"


UPSTREAM_BOARD = CharucoSpec()   # 与上游 calibration_tools/base_handeye_collect.py CaptureConfig 一致


@dataclass(frozen=True)
class QualityGates:
    """默认值来自上游 solve_base_handeye.py 的闸门（样本 ≥10、每张 ≥15 角点、重投影 ≤1 px、≥2 个旋转轴），
    另加一致性残差与留一法稳定性上限（上游只报不卡；这里卡住，宁可拒收）。"""
    min_samples: int = 10
    min_corners: int = 15
    max_reprojection_px: float = 1.0
    min_rotation_axes: int = 2
    min_axis_singular: float = 0.2          # 相对旋转轴（单位向量）堆叠的第 k 个奇异值 / sqrt(N) 的下限
    max_residual_mm_p95: float = 3.0
    max_residual_deg_p95: float = 0.5
    max_loo_change_mm_p95: float = 3.0
    max_loo_change_deg_p95: float = 0.3


# --------------------------------------------------------------------------- 基础几何
def _inv(T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    R, t = T[:3, :3], T[:3, 3]
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def _rt(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return T[:3, :3].copy(), T[:3, 3].reshape(3, 1).copy()


def _compose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def _rot_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _mean_pose(Ts: Sequence[np.ndarray]) -> np.ndarray:
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    M = np.sum([T[:3, :3] for T in Ts], axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return _compose(R, t)


def _pose_diff(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """-> (平移差 mm, 旋转差 deg)。"""
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000.0), _rot_angle_deg(A[:3, :3].T @ B[:3, :3])


def _stats(x: Sequence[float]) -> dict:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


# --------------------------------------------------------------------------- ChArUco
def make_board(spec: CharucoSpec = UPSTREAM_BOARD):
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    return cv2.aruco.CharucoBoard((spec.squares_x, spec.squares_y), spec.square_m, spec.marker_m, dictionary)


def detect_board_pose(image: np.ndarray, K: np.ndarray, dist: Sequence[float] | None,
                      spec: CharucoSpec = UPSTREAM_BOARD, board=None) -> dict | None:
    """单张图 -> {"T_cam_board", "n_corners", "reprojection_rms_px"}；检测不到 / 角点 < 4 -> None。
    image：RGB / BGR / 灰度都行。K / dist：该图像网格的内参（原始图用 K + 彩色畸变；去畸变图用 K + 0）。"""
    import cv2
    board = board if board is not None else make_board(spec)
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    cc, ci, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if cc is None or ci is None or len(cc) < 4:
        return None
    obj, img = board.matchImagePoints(cc, ci)
    d = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64)
    ok, rv, tv = cv2.solvePnP(obj, img, np.asarray(K, dtype=np.float64), d, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rv, tv, np.asarray(K, dtype=np.float64), d)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rv)
    return {"T_cam_board": _compose(R, tv), "n_corners": int(len(cc)), "reprojection_rms_px": rms}


# --------------------------------------------------------------------------- 求解
_METHODS = ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS")


def _hand_eye(A_list: Sequence[np.ndarray], B_list: Sequence[np.ndarray], method: str) -> np.ndarray:
    """cv2.calibrateHandEye(R/t_gripper2base = A_i, R/t_target2cam = B_i) -> T_gripper_cam。"""
    import cv2
    Ra, ta = zip(*[_rt(A) for A in A_list])
    Rb, tb = zip(*[_rt(B) for B in B_list])
    R, t = cv2.calibrateHandEye(list(Ra), list(ta), list(Rb), list(tb),
                                method=getattr(cv2, "CALIB_HAND_EYE_" + method))
    return _compose(R, t)


def _rotation_excitation(T_base_flange: Sequence[np.ndarray]) -> list[float]:
    """相邻样本相对旋转的单位轴堆叠后的奇异值 / sqrt(N)（越接近 1 越好；只绕一个轴转 -> 第二个≈0）。"""
    import cv2
    axes = []
    for A, B in zip(T_base_flange[:-1], T_base_flange[1:]):
        rv, _ = cv2.Rodrigues(A[:3, :3].T @ B[:3, :3])
        n = float(np.linalg.norm(rv))
        if n > np.radians(2.0):
            axes.append(rv.reshape(3) / n)
    if len(axes) < 2:
        return [0.0, 0.0, 0.0]
    s = np.linalg.svd(np.asarray(axes), compute_uv=False)
    return [float(v / np.sqrt(len(axes))) for v in s]


def _solve(mode: str, T_base_flange: Sequence[np.ndarray], T_cam_board: Sequence[np.ndarray], method: str,
           loo: bool) -> dict:
    if len(T_base_flange) != len(T_cam_board):
        raise ValueError("robot / board 样本数不一致")
    if len(T_base_flange) < 3:
        raise ValueError("至少 3 个样本才能求解")
    if method not in _METHODS:
        raise ValueError(f"method 必须是 {_METHODS}")

    def fit(idx):
        Tf = [T_base_flange[i] for i in idx]
        Tc = [T_cam_board[i] for i in idx]
        if mode == "eye_to_hand":       # 喂逆机器人位姿 -> 输出 T_base_cam
            X = _hand_eye([_inv(T) for T in Tf], Tc, method)
            Ys = [_inv(A) @ X @ B for A, B in zip(Tf, Tc)]          # T_flange_board_i
        else:                           # eye_in_hand -> 输出 T_flange_cam
            X = _hand_eye(Tf, Tc, method)
            Ys = [A @ X @ B for A, B in zip(Tf, Tc)]                # T_base_board_i
        return X, Ys

    n = len(T_base_flange)
    X, Ys = fit(range(n))
    base = {"mode": mode, "method": method, "sample_count": n,
            "rotation_excitation_singular_values": _rotation_excitation(T_base_flange),
            "position_span_m": np.ptp(np.asarray([T[:3, 3] for T in T_base_flange]), axis=0).tolist()}
    if not np.isfinite(X).all() or not all(np.isfinite(Yi).all() for Yi in Ys):
        return {**base, "T": X, "T_other": np.full((4, 4), np.nan), "solver_failed":
                "non-finite solution (degenerate robot motions? need rotations about >= 2 axes)"}
    Y = _mean_pose(Ys)
    res = [_pose_diff(Yi, Y) for Yi in Ys]
    report: dict[str, Any] = {
        **base, "T": X, "T_other": Y,
        "residual_translation_mm": _stats([r[0] for r in res]),
        "residual_rotation_deg": _stats([r[1] for r in res]),
    }
    if loo and n >= 4:
        ch = [_pose_diff(fit([j for j in range(n) if j != i])[0], X) for i in range(n)]
        report["loo_change_translation_mm"] = _stats([c[0] for c in ch])
        report["loo_change_rotation_deg"] = _stats([c[1] for c in ch])
    return report


def solve_eye_to_hand(T_base_flange: Sequence[np.ndarray], T_cam_board: Sequence[np.ndarray], *,
                      method: str = "PARK", loo: bool = True) -> dict:
    """cam_high（固定）。返回 report，report["T"] = T_base_cam，report["T_other"] = T_flange_board。"""
    return _solve("eye_to_hand", T_base_flange, T_cam_board, method, loo)


def solve_eye_in_hand(T_base_flange: Sequence[np.ndarray], T_cam_board: Sequence[np.ndarray], *,
                      method: str = "PARK", loo: bool = True) -> dict:
    """cam_wrist（装在法兰上）。返回 report，report["T"] = T_flange_cam，report["T_other"] = T_base_board。"""
    return _solve("eye_in_hand", T_base_flange, T_cam_board, method, loo)


def evaluate_gates(report: Mapping[str, Any], detections: Sequence[Mapping[str, Any]],
                   gates: QualityGates = QualityGates()) -> list[str]:
    """-> 不通过的原因列表（空 = 通过）。detections：每个样本的 detect_board_pose 结果（n_corners / 重投影）。"""
    fails = []
    if report.get("solver_failed"):
        fails.append(f"solver failed: {report['solver_failed']}")
    if report["sample_count"] < gates.min_samples:
        fails.append(f"samples {report['sample_count']} < {gates.min_samples}")
    for i, d in enumerate(detections):
        if d["n_corners"] < gates.min_corners:
            fails.append(f"sample {i}: corners {d['n_corners']} < {gates.min_corners}")
        if d["reprojection_rms_px"] > gates.max_reprojection_px:
            fails.append(f"sample {i}: reprojection {d['reprojection_rms_px']:.3f}px > {gates.max_reprojection_px}")
    sv = report["rotation_excitation_singular_values"]
    if sum(v >= gates.min_axis_singular for v in sv) < gates.min_rotation_axes:
        fails.append(f"rotation excitation {['%.3f' % v for v in sv]} < {gates.min_rotation_axes} axes "
                     f"≥ {gates.min_axis_singular}")
    for key, lim in (("residual_translation_mm", gates.max_residual_mm_p95),
                     ("residual_rotation_deg", gates.max_residual_deg_p95),
                     ("loo_change_translation_mm", gates.max_loo_change_mm_p95),
                     ("loo_change_rotation_deg", gates.max_loo_change_deg_p95)):
        s = report.get(key)
        if s is None:
            fails.append(f"{key} missing")
        elif s.get("n", 0) and s["p95"] > lim:
            fails.append(f"{key} p95 {s['p95']:.3f} > {lim}")
    return fails


# --------------------------------------------------------------------------- 法兰位姿来源（#32 P1-3 / a7 接口 v1 §0.8）
# 手眼和 TCP 都是拿 T_base_flange 解出来的，模型（求解器 FK 或固件 FK）的偏差会被吸收进标定结果。
# 所以产物要记录法兰位姿是用哪个模型算的，并保存每个样本的原始关节角（换模型时可以重算）；
# 升级为 validated 前必须记录，运行时也要求同一个来源。
FLANGE_SOURCE_KINDS = ("solver_fk", "sdk_fk")


def flange_source_problem(src: Any) -> str | None:
    """src = {"kind": "solver_fk", "solver_id": ..., "profile_hash": ...} 或 {"kind": "sdk_fk", ...}。合法返回 None。"""
    if not isinstance(src, Mapping):
        return "flange_source missing"
    kind = src.get("kind")
    if kind not in FLANGE_SOURCE_KINDS:
        return f"flange_source.kind {kind!r} not in {FLANGE_SOURCE_KINDS}"
    if kind == "solver_fk":
        for key in ("solver_id", "profile_hash"):
            if not isinstance(src.get(key), str) or not src[key]:
                return f"flange_source.{key} missing for solver_fk"
    return None


def flange_source_mismatch(recorded: Any, runtime: Any) -> str | None:
    """产物记录的来源和运行时的来源必须一致（kind / solver_id / profile_hash 逐项相等）。一致返回 None。"""
    bad = flange_source_problem(recorded)
    if bad:
        return f"artifact {bad}"
    bad = flange_source_problem(runtime)
    if bad:
        return f"runtime {bad}"
    diff = [k for k in ("kind", "solver_id", "profile_hash") if recorded.get(k) != runtime.get(k)]
    if diff:
        return (f"flange_source mismatch on {diff}: artifact "
                f"{ {k: recorded.get(k) for k in diff} } vs runtime { {k: runtime.get(k) for k in diff} }")
    return None


def _provenance(flange_source: Mapping[str, Any] | None, sample_q_rad: Sequence[Sequence[float]] | None,
                n_samples: int) -> dict:
    out: dict[str, Any] = {}
    if flange_source is not None:
        bad = flange_source_problem(flange_source)
        if bad:
            raise ValueError(bad)
        out["flange_source"] = json.loads(json.dumps(dict(flange_source), allow_nan=False))
    if sample_q_rad is not None:
        try:
            q = np.asarray(sample_q_rad, dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ValueError(f"sample_q_rad must be {n_samples} finite 7-vectors: {e}") from e
        if q.ndim != 2 or q.shape[0] != n_samples or q.shape[1] != 7 or not np.isfinite(q).all():
            raise ValueError(f"sample_q_rad must be {n_samples} finite 7-vectors (one per sample), got shape {q.shape}")
        out["sample_q_rad"] = q.tolist()
    return out


# --------------------------------------------------------------------------- 产物
def checksum(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def payload_extrinsic(kind: str, T: np.ndarray, *, report: Mapping[str, Any], detections: Sequence[Mapping],
                      board: CharucoSpec, camera_K: np.ndarray, camera_grid: str, gate_failures: Sequence[str],
                      robot_pose_source: str, flange_source: Mapping[str, Any] | None = None,
                      sample_q_rad: Sequence[Sequence[float]] | None = None) -> dict:
    """手眼产物 payload（JSON 可序列化，无 NaN）。status 照上游：闸门通过也只是 candidate，独立验证后才 validated。
    flange_source / sample_q_rad：法兰位姿的模型来源和每个样本的原始关节角；升级为 validated 前必须有。"""
    k = KINDS[kind]
    if k["mode"] == "tcp":
        raise ValueError("T_tcp_flange 用单独的 TCP 流程（PARKED）")
    if report.get("solver_failed"):
        raise ValueError(f"solver failed: {report['solver_failed']}")
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("T 必须是有限的 4x4")
    clean = {key: v for key, v in report.items() if key not in ("T", "T_other")}
    return {
        "schema": k["schema"], "kind": kind, "calibration_mode": k["mode"],
        "convention": f"p_{k['to_frame']} = T @ p_{k['from_frame']}, meters",
        "from_frame": k["from_frame"], "to_frame": k["to_frame"], "unit": "m", "matrix": T.tolist(),
        "T_other": np.asarray(report["T_other"]).tolist(),
        "status": "candidate_requires_independent_validation" if not gate_failures else "rejected_by_quality_gates",
        "gate_failures": list(gate_failures), "report": json.loads(json.dumps(clean)),
        "detections": [{"n_corners": int(d["n_corners"]), "reprojection_rms_px": float(d["reprojection_rms_px"])}
                       for d in detections],
        "board": asdict(board), "camera_K": np.asarray(camera_K, dtype=np.float64).tolist(),
        "camera_grid": camera_grid, "robot_pose_source": robot_pose_source,
        **_provenance(flange_source, sample_q_rad, int(report["sample_count"])),
    }


def uncertainty_from_report(report: Mapping[str, Any]) -> dict[str, float]:
    """Codex verify() 用的 uncertainty 键：translation_m / rotation_deg。取一致性残差 p95 与留一法变化 p95 的较大者。"""
    def p95(key):
        s = report.get(key) or {}
        return float(s.get("p95", float("inf"))) if s.get("n", 0) else float("inf")
    return {"translation_m": max(p95("residual_translation_mm"), p95("loo_change_translation_mm")) / 1000.0,
            "rotation_deg": max(p95("residual_rotation_deg"), p95("loo_change_rotation_deg"))}


def make_artifact(kind: str, payload: Mapping[str, Any], *, source: str, robot_serial: str | None = None,
                  sensor_serial: str | None = None, uncertainty: Mapping[str, float] | None = None,
                  valid_until_utc: str | None = None, created_at_utc: str | None = None, version: str = "1") -> dict:
    """-> dict，字段 = Codex CalibrationArtifact（可 CalibrationArtifact(**d) 并 .verify()）。"""
    if kind not in KINDS:
        raise ValueError(f"unknown calibration kind {kind}")
    digest = checksum(payload)
    return {
        "artifact_id": f"{kind}-{digest[:12]}", "kind": kind, "version": str(version),
        "payload_schema": KINDS[kind]["schema"], "payload": json.loads(json.dumps(payload, allow_nan=False)),
        "checksum_sha256": digest,
        "created_at_utc": created_at_utc or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source, "robot_serial": robot_serial, "sensor_serial": sensor_serial,
        "uncertainty": dict(uncertainty) if uncertainty else None, "valid_until_utc": valid_until_utc,
    }


def verify_artifact(art: Mapping[str, Any], *, kind: str | None = None, sensor_serial: str | None = None,
                    require_validated: bool = True) -> None:
    """校验失败抛 ValueError。require_validated：payload.status 必须是 "validated"（闸门通过的 candidate 不算）。"""
    if kind is not None and art.get("kind") != kind:
        raise ValueError(f"kind {art.get('kind')} != {kind}")
    if checksum(art["payload"]) != art["checksum_sha256"]:
        raise ValueError("checksum mismatch")
    if art.get("payload_schema") != KINDS.get(art.get("kind"), {}).get("schema"):
        raise ValueError("payload_schema does not match kind")
    if art.get("sensor_serial") is not None and sensor_serial is not None and art["sensor_serial"] != sensor_serial:
        raise ValueError("sensor serial mismatch")
    if require_validated and art["payload"].get("status") != "validated":
        raise ValueError(f"artifact status {art['payload'].get('status')!r} is not 'validated'")


def save_artifact(art: Mapping[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(art, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(p)
    return p


def load_artifact(path: str | Path) -> dict | None:
    """文件不存在 -> None（调用方据此报 CalibrationState.MISSING）；存在但坏 -> 抛异常（报 INVALID）。"""
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- TCP 尖端定点 (pivot)
@dataclass(frozen=True)
class TcpGates:
    min_samples: int = 8
    min_rotation_axes: int = 2
    min_axis_singular: float = 0.2
    max_residual_mm_p95: float = 1.5
    max_loo_change_mm_p95: float = 1.0


def _pivot_lstsq(Tf: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """R_i p + t_i = q  ->  [R_i, -I] [p; q] = -t_i。返回 (p_flange_tcp, p_base_point, 最小奇异值 / sqrt(N))。"""
    A = np.vstack([np.hstack([T[:3, :3], -np.eye(3)]) for T in Tf])
    b = -np.concatenate([T[:3, 3] for T in Tf])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    smin = float(np.linalg.svd(A, compute_uv=False)[-1] / np.sqrt(len(Tf)))
    return x[:3], x[3:], smin


def solve_tcp_pivot(T_base_flange: Sequence[np.ndarray], *, loo: bool = True) -> dict:
    """尖端顶住同一个固定点，换 N 个姿态（要绕至少 2 个轴转）。
    返回 report，包含 p_flange_tcp、p_base_point、residual_mm、loo_change_mm、rotation_excitation_singular_values 等。
    只绕一个轴转时，尖端沿该轴的分量不可观，此时给出 solver_failed，不出产物。"""
    Tf = [np.asarray(T, dtype=np.float64) for T in T_base_flange]
    if len(Tf) < 3:
        raise ValueError("至少 3 个样本才能求解")
    p, q, smin = _pivot_lstsq(Tf)
    report: dict[str, Any] = {
        "mode": "tcp_pivot", "sample_count": len(Tf), "p_flange_tcp": p.tolist(), "p_base_point": q.tolist(),
        "normal_matrix_min_singular": smin,
        "rotation_excitation_singular_values": _rotation_excitation(Tf),
    }
    if smin < 1e-3 or not (np.isfinite(p).all() and np.isfinite(q).all()):
        report["solver_failed"] = "degenerate pivot motion (need rotations about >= 2 axes)"
        return report
    report["residual_mm"] = _stats([float(np.linalg.norm(T[:3, :3] @ p + T[:3, 3] - q) * 1000.0) for T in Tf])
    if loo and len(Tf) >= 4:
        report["loo_change_mm"] = _stats([float(np.linalg.norm(_pivot_lstsq(Tf[:i] + Tf[i + 1:])[0] - p) * 1000.0)
                                          for i in range(len(Tf))])
    return report


def evaluate_tcp_gates(report: Mapping[str, Any], gates: TcpGates = TcpGates()) -> list[str]:
    fails = []
    if report.get("solver_failed"):
        fails.append(f"solver failed: {report['solver_failed']}")
    if report["sample_count"] < gates.min_samples:
        fails.append(f"samples {report['sample_count']} < {gates.min_samples}")
    sv = report["rotation_excitation_singular_values"]
    if sum(v >= gates.min_axis_singular for v in sv) < gates.min_rotation_axes:
        fails.append(f"rotation excitation {['%.3f' % v for v in sv]} < {gates.min_rotation_axes} axes "
                     f"≥ {gates.min_axis_singular}")
    for key, lim in (("residual_mm", gates.max_residual_mm_p95), ("loo_change_mm", gates.max_loo_change_mm_p95)):
        st = report.get(key)
        if st is None:
            if not report.get("solver_failed"):
                fails.append(f"{key} missing")
        elif st.get("n", 0) and st["p95"] > lim:
            fails.append(f"{key} p95 {st['p95']:.3f} > {lim}")
    return fails


def tcp_matrix(report: Mapping[str, Any]) -> np.ndarray:
    """p_flange = T @ p_tcp。按约定 TCP 系姿态等于法兰姿态，所以只标平移，不标旋转。"""
    if report.get("solver_failed"):
        raise ValueError(f"solver failed: {report['solver_failed']}")
    return _compose(np.eye(3), np.asarray(report["p_flange_tcp"], dtype=np.float64))


def payload_tcp(report: Mapping[str, Any], *, gate_failures: Sequence[str], robot_pose_source: str,
                tool: str, flange_source: Mapping[str, Any] | None = None,
                sample_q_rad: Sequence[Sequence[float]] | None = None) -> dict:
    """T_tcp_flange 产物的 payload。方向：从 nero_tcp 到 nero_flange，即 p_flange = matrix @ p_tcp。"""
    k = KINDS["T_tcp_flange"]
    T = tcp_matrix(report)
    return {
        "schema": k["schema"], "kind": "T_tcp_flange", "calibration_mode": "tcp_pivot",
        "convention": f"p_{k['to_frame']} = T @ p_{k['from_frame']}, meters; TCP orientation := flange orientation",
        "from_frame": k["from_frame"], "to_frame": k["to_frame"], "unit": "m", "matrix": T.tolist(),
        "p_base_point": list(report["p_base_point"]), "tool": tool,
        "status": "candidate_requires_independent_validation" if not gate_failures else "rejected_by_quality_gates",
        "gate_failures": list(gate_failures), "report": json.loads(json.dumps(dict(report))),
        "robot_pose_source": robot_pose_source,
        **_provenance(flange_source, sample_q_rad, int(report["sample_count"])),
    }


def uncertainty_from_tcp_report(report: Mapping[str, Any]) -> dict[str, float]:
    """translation_m 取残差 p95 和留一法 p95 中的较大者。rotation_deg 记 0，因为姿态是约定的，不是测出来的。"""
    def p95(key):
        st = report.get(key) or {}
        return float(st.get("p95", float("inf"))) if st.get("n", 0) else float("inf")
    return {"translation_m": max(p95("residual_mm"), p95("loo_change_mm")) / 1000.0, "rotation_deg": 0.0}


# --------------------------------------------------------------------------- 独立验证 -> validated
# 升级为 validated 时，验证误差 p95 的上限（按 kind 区分）。实际生效的是这里的上限和
# touch_validation 调用方给的阈值中更严的那个。
VALIDATION_MAX_MM_P95 = {"T_tcp_flange": 2.0, "T_base_cam_high": 5.0, "T_ee_cam_wrist": 5.0}
# 升级为 validated 前必须记录的序列号（D36）：手眼产物下游按相机序列号核对（rpent_upstream_views），
# TCP 产物下游按机械臂序列号核对（Codex rpent_kinematics._tool）。
REQUIRED_SERIALS = {"T_tcp_flange": ("robot_serial",), "T_base_cam_high": ("sensor_serial",),
                    "T_ee_cam_wrist": ("sensor_serial",)}


def artifact_is_validated(art: Mapping[str, Any]) -> bool:
    return (art.get("payload") or {}).get("status") == "validated"


def touch_validation(artifact_id: str, p_base_predicted: Sequence[Sequence[float]],
                     p_base_touched: Sequence[Sequence[float]], *, method: str,
                     max_error_mm_p95: float = 5.0, min_points: int = 4) -> dict:
    """独立验证：比较待验产物预测的基座系点，和 TCP 尖端实际触碰到的基座系点。必须用没参与拟合的新数据。
    例子：
      - T_base_cam_high：相机看到的板角点经外参变到基座系，与尖端触碰同一角点的位置比。
      - T_tcp_flange：在新点上换新姿态顶住，用标定出的 TCP 预测尖端位置，与该点比。"""
    pred = np.asarray(p_base_predicted, dtype=np.float64).reshape(-1, 3)
    touch = np.asarray(p_base_touched, dtype=np.float64).reshape(-1, 3)
    if pred.shape != touch.shape:
        raise ValueError("predicted / touched 点数不一致")
    err = np.linalg.norm(pred - touch, axis=1) * 1000.0
    st = _stats(err)
    failures = []
    if len(err) < min_points:
        failures.append(f"points {len(err)} < {min_points}")
    if not np.isfinite(err).all():
        failures.append("non-finite points")
    elif len(err) and st["p95"] > max_error_mm_p95:
        failures.append(f"error p95 {st['p95']:.2f} mm > {max_error_mm_p95}")
    return {"artifact_id": artifact_id, "method": method, "n": int(len(err)), "error_mm": st,
            "max_error_mm_p95": float(max_error_mm_p95), "min_points": int(min_points),
            "passed": not failures, "failures": failures,
            "points": [{"predicted": a.tolist(), "touched": b.tolist()} for a, b in zip(pred, touch)]}


def promote_validated(art: Mapping[str, Any], validation: Mapping[str, Any], *,
                      created_at_utc: str | None = None) -> dict:
    """把 candidate 产物和一份通过的独立验证合成新产物：status 改为 "validated"，生成新的 artifact_id 和
    checksum，验证证据写进 payload。uncertainty.translation_m 取原值和验证误差 p95 中的较大者。
    任何前提不满足都抛 ValueError，不做降级处理。"""
    verify_artifact(art, require_validated=False)
    kind = art["kind"]
    status = art["payload"].get("status")
    if status != "candidate_requires_independent_validation":
        raise ValueError(f"only a candidate artifact can be promoted (status {status!r})")
    if validation.get("artifact_id") != art["artifact_id"]:
        raise ValueError(f"validation artifact_id {validation.get('artifact_id')!r} != {art['artifact_id']!r}")
    if not validation.get("passed"):
        raise ValueError(f"validation did not pass: {validation.get('failures')}")
    p95 = float(validation["error_mm"]["p95"])
    lim = VALIDATION_MAX_MM_P95.get(kind)
    if lim is None or p95 > lim:
        raise ValueError(f"validation did not pass the {kind} limit: p95 {p95:.2f} mm > {lim}")
    for field in REQUIRED_SERIALS.get(kind, ()):          # D36：产物不带序列号时，下游 verify 对任何设备都放行
        if not art.get(field):
            raise ValueError(f"{kind} must record {field} before it can be validated (downstream verify checks it)")
    bad = flange_source_problem(art["payload"].get("flange_source"))
    if bad:
        raise ValueError(f"{kind} must record flange_source before it can be validated ({bad})")
    n = (art["payload"].get("report") or {}).get("sample_count")
    q = art["payload"].get("sample_q_rad")
    if not isinstance(q, list) or not q or (n is not None and len(q) != int(n)):
        raise ValueError(f"{kind} must record sample_q_rad (raw joint angles, one per sample) before it can be "
                         f"validated (got {None if q is None else len(q)} for sample_count {n})")
    payload = json.loads(json.dumps(art["payload"]))
    payload.update(status="validated", validated_from=art["artifact_id"], validation=json.loads(json.dumps(validation)))
    unc = dict(art.get("uncertainty") or {})
    unc["translation_m"] = max(float(unc.get("translation_m", 0.0)), p95 / 1000.0)
    return make_artifact(kind, payload, source=art["source"], robot_serial=art.get("robot_serial"),
                         sensor_serial=art.get("sensor_serial"), uncertainty=unc,
                         valid_until_utc=art.get("valid_until_utc"), created_at_utc=created_at_utc,
                         version=art.get("version", "1"))

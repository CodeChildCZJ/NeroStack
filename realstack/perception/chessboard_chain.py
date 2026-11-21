"""Closed-chain calibration with a plain chessboard: eye-in-hand (wrist) and eye-to-hand (third view) solved together.

new-machine-6a, 2026-11-16. Scheme decided by czj: board fixed on the table and seen by both cameras; the arm moves
(master-arm firmware linkage, software read-only) and the chain is closed per sample:

    T_base_flange(i) · X · T_wrist_board(i) · inv(T_high_board(i)) = Y        X = T_flange_wrist, Y = T_base_high

Steps: (1) wrist: AX=YB eye-in-hand (reuses handeye.solve_eye_in_hand) gives X and T_base_board;
(2) T_base_high = T_base_board · inv(T_high_board), averaged over samples (board and camera are both static, so this
also measures spread).

Chessboard 180° ambiguity: inner corners 8x6 (even x even) means 9x7 squares (odd x odd); the board looks identical
after a 180° turn, and findChessboardCornersSB may return the corners in reversed order. Reversing the order equals
rotating the board frame 180° about its normal through the board centre: T' = T · F, F = [Rz(pi) | (W, H, 0)].
Three layers keep the order consistent:
  1. Frame-to-frame tracking (FlipTracker): pick the order with the smallest corner displacement from the previous frame.
  2. Motion consistency (independent of X): the board is fixed, so the rotation angle of the camera between two samples
     must equal the rotation angle of the flange. With the wrong order, the two angles differ by close to 180°.
  3. Manual: the review images draw the origin and x axis; the CLI takes --flip to reverse specific samples.
The board frames of the two cameras must agree (both use the same physical corner as origin); otherwise
T_base_high has a constant 180° error. That error is invisible to the residuals, so the report prints the camera
position for the user to check with a tape measure.

Coordinate convention follows handeye.py: T_a_b maps points from frame b to frame a, 4x4, metres.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from realstack.perception import handeye as he

__all__ = ["ChessboardSpec", "object_points", "flip_matrix", "detect_corners", "pose_from_corners",
           "FlipTracker", "rot_angle_deg", "choose_by_motion", "solve_chain", "calibrate_intrinsics"]


@dataclass(frozen=True)
class ChessboardSpec:
    cols: int = 8           # inner corners per row (OpenCV patternSize[0])
    rows: int = 6           # inner corners per column
    square_m: float = 0.038

    @property
    def size(self) -> tuple[int, int]:
        return (self.cols, self.rows)

    @property
    def n(self) -> int:
        return self.cols * self.rows

    @property
    def symmetric_180(self) -> bool:
        """True when the board looks the same after a 180° turn (squares are odd x odd, i.e. inner corners even x even)."""
        return (self.cols + 1) % 2 == 1 and (self.rows + 1) % 2 == 1


def object_points(spec: ChessboardSpec) -> np.ndarray:
    """(N,3) board-frame points in OpenCV corner order (row-major: x fastest)."""
    g = np.zeros((spec.n, 3), np.float64)
    g[:, :2] = np.mgrid[0:spec.cols, 0:spec.rows].T.reshape(-1, 2) * spec.square_m
    return g


def flip_matrix(spec: ChessboardSpec) -> np.ndarray:
    """F such that pose(reversed corners) = pose(corners) @ F."""
    F = np.eye(4)
    F[:2, :2] = -np.eye(2)
    F[0, 3] = (spec.cols - 1) * spec.square_m
    F[1, 3] = (spec.rows - 1) * spec.square_m
    return F


def detect_corners(image: np.ndarray, spec: ChessboardSpec) -> np.ndarray | None:
    """-> (N,2) float pixel corners (raw detector order), or None. Requires the whole board in view."""
    import cv2
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, c = cv2.findChessboardCornersSB(gray, spec.size, flags=flags)
    if not ok or c is None or len(c) != spec.n:
        return None
    return c.reshape(-1, 2).astype(np.float64)


def pose_from_corners(corners: np.ndarray, K, dist, spec: ChessboardSpec) -> dict:
    """PnP -> {"T_cam_board", "reprojection_rms_px", "n_corners"} (corners in the given order)."""
    import cv2
    obj = object_points(spec)
    K = np.asarray(K, np.float64)
    d = np.zeros(5) if dist is None else np.asarray(dist, np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, d, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, corners, K, d, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, d)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tvec.ravel()
    return {"T_cam_board": T, "reprojection_rms_px": rms, "n_corners": int(len(corners))}


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))


class FlipTracker:
    """Keep the corner order of a continuous image stream consistent (layer 1).

    update(corners, t) -> (corners in canonical order, status). status:
      "init"      first frame (or after reset): raw order taken as canonical, needs a visual check
      "tracked"   frame continuity decided the order clearly
      "lost"      gap too long or ambiguous: raw order returned, must be decided by motion consistency / manually
    """

    def __init__(self, max_gap_s: float = 0.5, max_mean_px: float = 60.0, min_ratio: float = 3.0):
        self.max_gap_s, self.max_mean_px, self.min_ratio = max_gap_s, max_mean_px, min_ratio
        self.prev: np.ndarray | None = None
        self.t_prev: float | None = None

    def reset(self) -> None:
        self.prev, self.t_prev = None, None

    def set_reference(self, corners: np.ndarray, t: float) -> None:
        self.prev, self.t_prev = np.asarray(corners, float).copy(), float(t)

    def update(self, corners: np.ndarray, t: float) -> tuple[np.ndarray, str]:
        c = np.asarray(corners, float)
        if self.prev is None:
            self.set_reference(c, t)
            return c, "init"
        if t - self.t_prev > self.max_gap_s:
            return c, "lost"
        d_same = float(np.mean(np.linalg.norm(c - self.prev, axis=1)))
        d_rev = float(np.mean(np.linalg.norm(c[::-1] - self.prev, axis=1)))
        lo, hi = min(d_same, d_rev), max(d_same, d_rev)
        if lo > self.max_mean_px or hi < self.min_ratio * max(lo, 1e-6):
            return c, "lost"
        out = c if d_same <= d_rev else c[::-1].copy()
        self.set_reference(out, t)
        return out, "tracked"


def choose_by_motion(T_ref_cam_board: np.ndarray, T_ref_base_flange: np.ndarray,
                     T_cam_board: np.ndarray, T_base_flange: np.ndarray, spec: ChessboardSpec,
                     min_margin_deg: float = 20.0) -> tuple[bool, dict]:
    """Layer 2: should the new sample be flipped, judged by the rotation angle relative to a trusted reference sample?

    The board is fixed and the camera is rigid on the flange, so the camera's relative rotation is a conjugate of the
    flange's relative rotation (same angle). Returns (flip, info); info["confident"] is False when the margin is too small.
    """
    a_flange = rot_angle_deg(T_ref_base_flange[:3, :3].T @ T_base_flange[:3, :3])
    F = flip_matrix(spec)
    errs = []
    for cand in (T_cam_board, T_cam_board @ F):
        a_cam = rot_angle_deg(cand[:3, :3] @ T_ref_cam_board[:3, :3].T)
        errs.append(abs(a_cam - a_flange))
    flip = errs[1] < errs[0]
    margin = abs(errs[0] - errs[1])
    return flip, {"flange_angle_deg": a_flange, "err_keep_deg": errs[0], "err_flip_deg": errs[1],
                  "margin_deg": margin, "confident": margin >= min_margin_deg}


def resolve_flips(T_cam_board: Sequence[np.ndarray], T_base_flange: Sequence[np.ndarray], spec: ChessboardSpec,
                  ref: int = 0, min_margin_deg: float = 20.0, pair_tol_deg: float = 5.0) -> dict:
    """Layer 2 over the whole set, before solving (one flipped sample corrupts every residual, so it cannot be found
    after the solve). Each sample's order is aligned to the reference sample by motion consistency; then all pairs are
    cross-checked. -> {"flip": [bool], "unsure": [idx], "pair_bad": [idx], "T_cam_board": aligned list}."""
    n = len(T_cam_board)
    F = flip_matrix(spec)
    flip, unsure, infos = [False] * n, [], [None] * n
    for i in range(n):
        if i == ref:
            continue
        f, info = choose_by_motion(T_cam_board[ref], T_base_flange[ref], T_cam_board[i], T_base_flange[i], spec,
                                   min_margin_deg)
        flip[i], infos[i] = f, info
        if not info["confident"]:
            unsure.append(i)
    aligned = [T @ F if f else T for T, f in zip(T_cam_board, flip)]
    bad_count = np.zeros(n, int)
    for i in range(n):
        for j in range(i + 1, n):
            a_f = rot_angle_deg(T_base_flange[i][:3, :3].T @ T_base_flange[j][:3, :3])
            a_c = rot_angle_deg(aligned[j][:3, :3] @ aligned[i][:3, :3].T)
            if abs(a_f - a_c) > pair_tol_deg:
                bad_count[i] += 1
                bad_count[j] += 1
    pair_bad = [int(i) for i in np.where(bad_count > (n - 1) / 2)[0]]
    return {"flip": flip, "unsure": unsure, "pair_bad": pair_bad, "infos": infos, "T_cam_board": aligned,
            "pair_bad_count": bad_count.tolist()}


def solve_chain(T_base_flange: Sequence[np.ndarray], T_wrist_board: Sequence[np.ndarray],
                T_high_board: Sequence[np.ndarray] | None, *, method: str = "PARK", loo: bool = True) -> dict:
    """-> {"wrist": eye-in-hand report (T = T_flange_wrist, T_other = T_base_board, per_sample_mm/deg),
           "high": {"T": T_base_high, per-sample spread} or None}."""
    rep = he.solve_eye_in_hand(T_base_flange, T_wrist_board, method=method, loo=loo)
    if "solver_failed" not in rep:
        d = [he._pose_diff(A @ rep["T"] @ B, rep["T_other"]) for A, B in zip(T_base_flange, T_wrist_board)]
        rep["per_sample_mm"], rep["per_sample_deg"] = [x[0] for x in d], [x[1] for x in d]
    out = {"wrist": rep, "high": None}
    if T_high_board is not None and len(T_high_board):
        T_bb = rep["T_other"]
        # Per-sample estimate: board pose predicted by the chain for this sample, times the inverse high observation
        per = [T_base_flange[i] @ rep["T"] @ T_wrist_board[i] @ he._inv(T_high_board[i]) for i in range(len(T_high_board))]
        T_bh = he._mean_pose(per)
        dt = [he._pose_diff(P, T_bh) for P in per]
        out["high"] = {"T": T_bh, "T_via_mean_board": T_bb @ he._inv(he._mean_pose(list(T_high_board))),
                       "per_sample_mm": [d[0] for d in dt], "per_sample_deg": [d[1] for d in dt],
                       "spread_mm": he._stats([d[0] for d in dt]), "spread_deg": he._stats([d[1] for d in dt])}
    return out


def calibrate_intrinsics(corner_sets: Sequence[np.ndarray], image_size: tuple[int, int],
                         spec: ChessboardSpec) -> dict:
    """Plumb-bob intrinsics for the raw colour grid (k1,k2,p1,p2,k3). image_size = (w, h)."""
    import cv2
    obj = object_points(spec).astype(np.float32)
    objs = [obj] * len(corner_sets)
    imgs = [np.asarray(c, np.float32).reshape(-1, 1, 2) for c in corner_sets]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, image_size, None, None)
    per = []
    for o, im, rv, tv in zip(objs, imgs, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, rv, tv, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((p - im) ** 2, axis=2)))))
    return {"K": K.tolist(), "dist": dist.ravel()[:5].tolist(), "rms_px": float(rms),
            "per_image_rms_px": per, "n_images": len(corner_sets), "image_size": list(image_size)}

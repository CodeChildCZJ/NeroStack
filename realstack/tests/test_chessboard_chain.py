"""chessboard_chain synthetic tests: flip geometry, frame tracking, motion consistency, closed-chain solve, rendered detection."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from realstack.perception import chessboard_chain as cc  # noqa: E402
from realstack.perception import handeye as he  # noqa: E402

SPEC = cc.ChessboardSpec(cols=8, rows=6, square_m=0.038)
K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])


def _T(rx=0, ry=0, rz=0, t=(0, 0, 0)):
    R, _ = cv2.Rodrigues(np.radians([rx, ry, rz]).astype(float))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _project(T_cam_board):
    obj = cc.object_points(SPEC)
    p = (T_cam_board[:3, :3] @ obj.T).T + T_cam_board[:3, 3]
    uv = (K @ p.T).T
    return uv[:, :2] / uv[:, 2:]


def test_spec_symmetric():
    assert SPEC.symmetric_180 and SPEC.n == 48
    assert not cc.ChessboardSpec(cols=9, rows=6).symmetric_180


def test_flip_matrix_matches_reversed_order():
    T = _T(170, 10, 30, (0.05, -0.02, 0.45))
    uv = _project(T)
    p = cc.pose_from_corners(uv[::-1].copy(), K, None, SPEC)
    assert he._pose_diff(p["T_cam_board"], T @ cc.flip_matrix(SPEC))[0] < 0.01


def test_tracker_follows_and_fixes_reversal():
    tr = cc.FlipTracker()
    T = _T(180, 0, 0, (0, 0, 0.5))
    c0, st = tr.update(_project(T), 0.0)
    assert st == "init"
    c1, st = tr.update(_project(_T(180, 0, 2, (0.003, 0, 0.5)))[::-1].copy(), 0.033)   # detector reversed the order
    assert st == "tracked" and np.linalg.norm(c1[0] - c0[0]) < 10
    _, st = tr.update(_project(T), 2.0)                                                  # long gap
    assert st == "lost"


def _scene(n=12, seed=0):
    rng = np.random.default_rng(seed)
    X = _T(5, -3, 90, (0.03, -0.05, 0.06))          # T_flange_wrist
    Y_board = _T(0, 0, 20, (0.45, 0.05, 0.02))       # T_base_board (board on the table)
    T_bh = _T(180 + 35, 0, -90, (0.9, 0.0, 0.6))     # T_base_high
    T_hb = he._inv(T_bh) @ Y_board
    Fs, Ws = [], []
    for _ in range(n):
        # Camera looking down at the board centre from random tilted poses
        T_board_cam = _T(180 + rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-60, 60),
                         (0.13 + rng.uniform(-0.05, 0.05), 0.095 + rng.uniform(-0.05, 0.05), 0.45 + rng.uniform(-0.05, 0.1)))
        T_base_cam = Y_board @ T_board_cam
        Fs.append(T_base_cam @ he._inv(X))
        Ws.append(he._inv(T_board_cam))
    return X, Y_board, T_bh, T_hb, Fs, Ws


def test_solve_chain_recovers_both():
    X, Y, T_bh, T_hb, Fs, Ws = _scene()
    out = cc.solve_chain(Fs, Ws, [T_hb] * len(Fs))
    assert he._pose_diff(out["wrist"]["T"], X)[0] < 0.5
    assert he._pose_diff(out["high"]["T"], T_bh)[0] < 0.5 and he._pose_diff(out["high"]["T"], T_bh)[1] < 0.05


def test_motion_consistency_detects_flip():
    X, Y, T_bh, T_hb, Fs, Ws = _scene(seed=3)
    F = cc.flip_matrix(SPEC)
    flipped = Ws[5] @ F
    flip, info = cc.choose_by_motion(Ws[0], Fs[0], flipped, Fs[5], SPEC)
    assert flip and info["confident"]
    keep, info2 = cc.choose_by_motion(Ws[0], Fs[0], Ws[5], Fs[5], SPEC)
    assert not keep and info2["confident"]


def test_one_flip_corrupts_solve_but_resolver_fixes_it():
    X, Y, T_bh, T_hb, Fs, Ws = _scene(n=14, seed=5)
    F = cc.flip_matrix(SPEC)
    Ws_bad = list(Ws)
    Ws_bad[4] = Ws[4] @ F
    Ws_bad[9] = Ws[9] @ F
    bad = cc.solve_chain(Fs, Ws_bad, None, loo=False)
    assert bad["wrist"]["residual_translation_mm"]["median"] > 20    # whole solve ruined, not localisable afterwards
    r = cc.resolve_flips(Ws_bad, Fs, SPEC)
    assert [i for i, f in enumerate(r["flip"]) if f] == [4, 9] and not r["unsure"] and not r["pair_bad"]
    good = cc.solve_chain(Fs, r["T_cam_board"], [T_hb] * len(Fs), loo=False)
    assert he._pose_diff(good["wrist"]["T"], X)[0] < 0.5
    assert he._pose_diff(good["high"]["T"], T_bh)[0] < 0.5


def test_resolver_with_flipped_reference():
    # Reference itself reversed: the others are aligned to it, the wrist solve is still consistent (board frame = F·truth)
    X, Y, T_bh, T_hb, Fs, Ws = _scene(n=12, seed=7)
    F = cc.flip_matrix(SPEC)
    Ws_bad = [Ws[0] @ F] + Ws[1:]
    r = cc.resolve_flips(Ws_bad, Fs, SPEC)
    assert all(r["flip"][1:])
    out = cc.solve_chain(Fs, r["T_cam_board"], None, loo=False)
    assert he._pose_diff(out["wrist"]["T"], X)[0] < 0.5   # X unaffected; only the board frame label changes


def test_render_detect_and_intrinsics():
    s = 40  # px per square for a flat synthetic board image
    img = np.full(((SPEC.rows + 3) * s, (SPEC.cols + 3) * s), 255, np.uint8)
    for r in range(SPEC.rows + 1):
        for c in range(SPEC.cols + 1):
            if (r + c) % 2 == 0:
                img[(r + 1) * s:(r + 2) * s, (c + 1) * s:(c + 2) * s] = 0
    corners = cc.detect_corners(img, SPEC)
    assert corners is not None and corners.shape == (48, 2)
    # Intrinsics from synthetic projections: board rotated about its own centre, 0.5 m in front of the camera
    centre = _T(t=(-(SPEC.cols - 1) * SPEC.square_m / 2, -(SPEC.rows - 1) * SPEC.square_m / 2, 0))
    sets = [_project(_T(t=(0, 0, 0.5)) @ _T(180 + a, b, c) @ centre)
            for a, b, c in [(-25, 0, 0), (25, 0, 10), (0, -25, 20), (0, 25, -10), (20, 20, 30), (-20, -20, 5),
                            (10, -15, 45), (-10, 15, -30)]]
    r = cc.calibrate_intrinsics(sets, (640, 480), SPEC)
    assert r["n_images"] == 8 and r["rms_px"] < 0.01
    assert np.allclose(np.asarray(r["K"]), K, atol=1.0)

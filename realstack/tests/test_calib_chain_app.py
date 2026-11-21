"""calib_chain end-to-end on a synthetic agilex_raw8 episode (rendered chessboard images, fake FK)."""
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from realstack.perception import chessboard_chain as cc  # noqa: E402
from realstack.perception import handeye as he  # noqa: E402

SPEC = cc.ChessboardSpec(8, 6, 0.038)
K = np.array([[560.0, 0, 322], [0, 560.0, 238], [0, 0, 1]])
PPM = 4000.0      # texture pixels per metre
MARGIN = 0.02


def _T(rx=0, ry=0, rz=0, t=(0, 0, 0)):
    R, _ = cv2.Rodrigues(np.radians([rx, ry, rz]).astype(float))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _texture():
    s = SPEC.square_m
    W, H = (SPEC.cols + 1) * s + 2 * MARGIN, (SPEC.rows + 1) * s + 2 * MARGIN
    img = np.full((int(H * PPM), int(W * PPM)), 255, np.uint8)
    for r in range(SPEC.rows + 1):
        for c in range(SPEC.cols + 1):
            if (r + c) % 2 == 0:
                x0, y0 = int((MARGIN + c * s) * PPM), int((MARGIN + r * s) * PPM)
                img[y0:y0 + int(s * PPM), x0:x0 + int(s * PPM)] = 0
    return img


def _render(tex, T_cam_board):
    # texture pixel (u,v) -> board point: x = u/PPM - MARGIN - s, y = v/PPM - MARGIN - s (inner corner 0 at (s, s) of squares)
    s = SPEC.square_m
    A = np.array([[1 / PPM, 0, -MARGIN - s], [0, 1 / PPM, -MARGIN - s], [0, 0, 1]])
    M = K @ np.column_stack([T_cam_board[:3, 0], T_cam_board[:3, 1], T_cam_board[:3, 3]])
    img = cv2.warpPerspective(tex, M @ A, (640, 480), flags=cv2.INTER_AREA, borderValue=128)
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0.6), cv2.COLOR_GRAY2BGR)


@pytest.fixture()
def scene(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    X = _T(3, -2, 88, (0.035, -0.04, 0.07))
    Yb = _T(0, 0, 15, (0.42, 0.03, 0.01))
    centre = np.array([(SPEC.cols - 1) * SPEC.square_m / 2, (SPEC.rows - 1) * SPEC.square_m / 2, 0])
    T_board_high = _T(t=centre) @ _T(180 + 35, 0, 20) @ _T(t=(0, 0, -0.8))   # third view: 0.8 m away, 35 deg oblique
    T_bh = Yb @ T_board_high
    T_hb = he._inv(T_board_high)
    poses = []
    for _ in range(12):
        T_board_cam = _T(t=centre) @ _T(180 + rng.uniform(-22, 22), rng.uniform(-22, 22), rng.uniform(-70, 70)) \
            @ _T(t=(0, 0, -rng.uniform(0.38, 0.5)))
        T_base_cam = Yb @ T_board_cam
        poses.append(T_base_cam @ he._inv(X))
    table = {i: P for i, P in enumerate(poses)}

    class FakeFK:
        def link_transforms(self, q):
            i = int(round(np.degrees(q[0])))
            # between windows (non-integer joint1) any pose is fine; only stationary windows are used
            return {"link7": table.get(i, poses[0])}

    import realstack.dynamics.gravity as g
    monkeypatch.setattr(g.GravityModel, "from_urdf", classmethod(lambda cls, *a, **k: FakeFK()))

    ep = tmp_path / "episode_0"
    for d in ("arm/jointState/puppet", "camera/color/cam_wrist", "camera/color/cam_high"):
        (ep / d).mkdir(parents=True)
    tex = _texture()
    img_high = _render(tex, T_hb)
    t = 1000.0
    for i, P in enumerate(poses):
        T_wb = he._inv(P @ X) @ Yb
        img_w = _render(tex, T_wb)
        for k in range(45):                        # 1.5 s still at 30 Hz
            q = [float(i), 10, 20, 30, 40, 50, 60, 0.0]
            (ep / f"arm/jointState/puppet/{t:.6f}.json").write_text(json.dumps({"position": q}))
            if k % 3 == 0:                         # 10 fps images keep the test fast
                cv2.imwrite(str(ep / f"camera/color/cam_wrist/{t:.6f}.jpg"), img_w)
                cv2.imwrite(str(ep / f"camera/color/cam_high/{t:.6f}.jpg"), img_high)
            t += 1 / 30
        for k in range(9):                         # 0.3 s transition, joint1 ramps (no images: board "lost")
            q = [i + (k + 1) / 10, 10, 20, 30, 40, 50, 60, 0.0]
            (ep / f"arm/jointState/puppet/{t:.6f}.json").write_text(json.dumps({"position": q}))
            t += 1 / 30
    intr = tmp_path / "K.json"
    intr.write_text(json.dumps({"K": K.tolist(), "dist": [0, 0, 0, 0, 0]}))
    return {"ep": ep, "X": X, "T_bh": T_bh, "intr": intr, "out": tmp_path / "out"}


def test_end_to_end(scene):
    from realstack.apps import calib_chain
    rc = calib_chain.main([str(scene["ep"]), "--out", str(scene["out"]), "--intr-wrist", str(scene["intr"]),
                           "--intr-high", str(scene["intr"]), "--min-hold", "1.0", "--tol-deg", "0.01"])
    assert rc == 0
    rep = json.loads((scene["out"] / "report.json").read_text(encoding="utf-8"))
    assert rep["n_samples"] == 12
    X = np.asarray(rep["T_flange_wrist"])
    dmm, ddeg = he._pose_diff(X, scene["X"])
    assert dmm < 2.0 and ddeg < 0.3, (dmm, ddeg)
    T_bh = np.asarray(rep["T_base_high"])
    # The high camera's board frame is defined by its own first detection; it either matches the truth or is the
    # 180° mirror. Accept either here, and check that --flip-high switches between them.
    d0 = he._pose_diff(T_bh, scene["T_bh"])[0]
    rc = calib_chain.main([str(scene["ep"]), "--out", str(scene["out"]) + "_fh", "--intr-wrist", str(scene["intr"]),
                           "--intr-high", str(scene["intr"]), "--min-hold", "1.0", "--tol-deg", "0.01", "--flip-high"])
    rep2 = json.loads((scene["out"].parent / "out_fh" / "report.json").read_text(encoding="utf-8"))
    d1 = he._pose_diff(np.asarray(rep2["T_base_high"]), scene["T_bh"])[0]
    assert min(d0, d1) < 3.0 and max(d0, d1) > 50.0, (d0, d1)
    assert (scene["out"] / "review" / "s00_wrist.jpg").exists()

"""realstack/perception/handeye.py —— 合成数据测求解 / 闸门 / ChArUco 检测 / 产物（无硬件）。"""
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from realstack.perception import handeye as HE

K = np.array([[480.55, 0, 320.04], [0, 480.55, 236.33], [0, 0, 1.0]])


def rot(axis, deg):
    rv = np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(deg)
    return cv2.Rodrigues(rv)[0]


def pose(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


FS = {"kind": "solver_fk", "solver_id": "ikrt-nero-test", "profile_hash": "p0"}


def provenance(rep, fs=FS):
    """法兰位姿来源 + 每个样本的原始关节角（#32 P1-3）；升级为 validated 前必须记录。"""
    q = np.random.default_rng(99).uniform(-1, 1, (int(rep["sample_count"]), 7))
    return {"flange_source": fs, "sample_q_rad": q.tolist()}


def noisy(T, rng, mm=0.3, deg=0.05):
    return pose(T[:3, :3] @ rot(rng.normal(size=3), rng.normal() * deg), T[:3, 3] + rng.normal(size=3) * mm / 1000)


def robot_poses(rng, n=14, single_axis=False):
    out = []
    for i in range(n):
        if single_axis:
            R = rot([0, 0, 1], -40 + 6 * i)
        else:
            R = rot(rng.normal(size=3), rng.uniform(15, 35)) @ rot([1, 0, 0], 180)
        out.append(pose(R, [0.35 + rng.uniform(-0.08, 0.08), rng.uniform(-0.12, 0.12), 0.30 + rng.uniform(-0.06, 0.08)]))
    return out


def test_eye_to_hand_recovers_truth_and_passes_gates():
    rng = np.random.default_rng(0)
    X = pose(rot([1, -0.3, 0.2], 125), [0.85, 0.05, 0.55])      # T_base_cam
    Y = pose(rot([0, 0, 1], 10), [0.0, 0.01, 0.05])              # T_flange_board
    Tf = robot_poses(rng)
    Tc = [noisy(np.linalg.inv(X) @ A @ Y, rng) for A in Tf]       # T_cam_board = X^-1 A Y
    rep = HE.solve_eye_to_hand(Tf, Tc)
    dt, dr = HE._pose_diff(rep["T"], X)
    assert dt < 2.0 and dr < 0.2
    dets = [{"n_corners": 24, "reprojection_rms_px": 0.4}] * len(Tf)
    assert HE.evaluate_gates(rep, dets) == []


def test_eye_in_hand_recovers_truth():
    rng = np.random.default_rng(1)
    X = pose(rot([0.2, 1, 0], 30), [0.02, -0.04, 0.06])          # T_flange_cam
    Y = pose(rot([0, 0, 1], 5), [0.45, 0.0, 0.0])                # T_base_board
    Tf = robot_poses(rng)
    Tc = [noisy(np.linalg.inv(X) @ np.linalg.inv(A) @ Y, rng) for A in Tf]
    rep = HE.solve_eye_in_hand(Tf, Tc)
    dt, dr = HE._pose_diff(rep["T"], X)
    assert dt < 2.0 and dr < 0.2
    assert rep["residual_translation_mm"]["p95"] < 3.0


def test_gates_reject_single_axis_rotation_and_few_samples():
    rng = np.random.default_rng(2)
    X = pose(rot([1, 0, 0], 120), [0.8, 0.0, 0.5])
    Y = pose(np.eye(3), [0, 0, 0.05])
    Tf = robot_poses(rng, n=8, single_axis=True)
    Tc = [np.linalg.inv(X) @ A @ Y for A in Tf]
    rep = HE.solve_eye_to_hand(Tf, Tc)
    fails = HE.evaluate_gates(rep, [{"n_corners": 30, "reprojection_rms_px": 0.3}] * 8)
    assert any("samples 8 < 10" in f for f in fails)
    assert any("rotation excitation" in f for f in fails)
    if rep.get("solver_failed"):                     # 单轴旋转不可观: 不许产出产物
        with pytest.raises(ValueError, match="solver failed"):
            HE.payload_extrinsic("T_base_cam_high", rep["T"], report=rep, detections=[], board=HE.UPSTREAM_BOARD,
                                 camera_K=K, camera_grid="x", gate_failures=fails, robot_pose_source="synthetic")


def test_gates_reject_bad_detections():
    rng = np.random.default_rng(3)
    X = pose(rot([1, 0, 0], 120), [0.8, 0.0, 0.5])
    Y = pose(np.eye(3), [0, 0, 0.05])
    Tf = robot_poses(rng)
    rep = HE.solve_eye_to_hand(Tf, [np.linalg.inv(X) @ A @ Y for A in Tf])
    dets = [{"n_corners": 24, "reprojection_rms_px": 0.4}] * len(Tf)
    dets[3] = {"n_corners": 9, "reprojection_rms_px": 1.7}
    fails = HE.evaluate_gates(rep, dets)
    assert any("sample 3: corners 9" in f for f in fails) and any("sample 3: reprojection" in f for f in fails)


def render_board(T_cam_board, spec=HE.UPSTREAM_BOARD, px_per_m=4000):
    board = HE.make_board(spec)
    w_m, h_m = spec.squares_x * spec.square_m, spec.squares_y * spec.square_m
    img = board.generateImage((int(w_m * px_per_m), int(h_m * px_per_m)))
    S = np.diag([1 / px_per_m, 1 / px_per_m, 1.0])
    H = K @ np.column_stack([T_cam_board[:3, 0], T_cam_board[:3, 1], T_cam_board[:3, 3]]) @ S
    cam = cv2.warpPerspective(img, H, (640, 480), flags=cv2.INTER_AREA, borderValue=255)
    return cam


def test_detect_board_pose_on_rendered_image():
    T = pose(rot([0.3, -1, 0.1], 20), [-0.07, -0.09, 0.55])
    img = render_board(T)
    det = HE.detect_board_pose(img, K, None)
    assert det is not None and det["n_corners"] >= 15 and det["reprojection_rms_px"] < 1.0
    dt, dr = HE._pose_diff(det["T_cam_board"], T)
    assert dt < 3.0 and dr < 1.0      # 合成渲染 (warp 插值) 的量级; 约定错误会是 cm / 十几度级


def test_detect_returns_none_without_board():
    assert HE.detect_board_pose(np.full((480, 640), 200, np.uint8), K, None) is None


def _codex_calibration_module():
    pkg = Path(r"G:\VLA\new_machine\real_machine_wt_rpent\realstack\rpent")
    if not (pkg / "calibration.py").exists():
        return None
    spec = importlib.util.spec_from_file_location("rpent_codex_he", pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rpent_codex_he"] = mod
    spec.loader.exec_module(mod)
    from rpent_codex_he import calibration  # noqa: PLC0415
    return calibration


def test_artifact_roundtrip_checksum_and_validation_status(tmp_path):
    rng = np.random.default_rng(4)
    X = pose(rot([1, -0.3, 0.2], 125), [0.85, 0.05, 0.55])
    Y = pose(np.eye(3), [0, 0, 0.05])
    Tf = robot_poses(rng)
    rep = HE.solve_eye_to_hand(Tf, [noisy(np.linalg.inv(X) @ A @ Y, rng) for A in Tf])
    dets = [{"n_corners": 24, "reprojection_rms_px": 0.4}] * len(Tf)
    payload = HE.payload_extrinsic("T_base_cam_high", rep["T"], report=rep, detections=dets, board=HE.UPSTREAM_BOARD,
                                   camera_K=K, camera_grid="color_raw 640x480", gate_failures=[],
                                   robot_pose_source="synthetic")
    art = HE.make_artifact("T_base_cam_high", payload, source="test", sensor_serial="CHADB420053",
                           uncertainty=HE.uncertainty_from_report(rep))
    assert art["uncertainty"]["translation_m"] < 0.003 and art["uncertainty"]["rotation_deg"] < 0.5
    p = HE.save_artifact(art, tmp_path / "T_base_cam_high.json")
    back = HE.load_artifact(p)
    HE.verify_artifact(back, kind="T_base_cam_high", sensor_serial="CHADB420053", require_validated=False)
    with pytest.raises(ValueError, match="not 'validated'"):        # candidate 不能当已验证用
        HE.verify_artifact(back)
    assert back["payload"]["unit"] == "m" and np.asarray(back["payload"]["matrix"]).shape == (4, 4)
    back["payload"]["matrix"][0][3] += 0.01
    with pytest.raises(ValueError, match="checksum"):
        HE.verify_artifact(back, require_validated=False)
    assert HE.load_artifact(tmp_path / "missing.json") is None
    cal = _codex_calibration_module()
    if cal is not None:                                          # Codex verify 同样拒收 candidate（D23 已落地）
        with pytest.raises(Exception) as ei:
            cal.CalibrationArtifact(**art).verify(expected_kind="T_base_cam_high", sensor_serial="CHADB420053",
                                                 maximum_translation_uncertainty_m=0.005,
                                                 maximum_rotation_uncertainty_deg=0.5)
        assert getattr(getattr(ei.value, "code", None), "value", str(getattr(ei.value, "code", ""))).endswith(
            "CALIBRATION_INVALID"), ei.value
        assert ei.value.details.get("status") == "candidate_requires_independent_validation"


# ---------------------------------------------------------------- TCP 尖端定点 (pivot) + 独立验证升级
def pivot_poses(rng, p_tcp, p_world, n=10, spread_deg=35.0, single_axis=False, mm=0.0):
    """尖端顶住 p_world 不动, 换姿态: T_base_flange_i 满足 R_i p_tcp + t_i = p_world。"""
    out = []
    for i in range(n):
        if single_axis:
            R = rot([0, 0, 1], -60 + 12 * i) @ rot([1, 0, 0], 180)
        else:
            R = rot(rng.normal(size=3), rng.uniform(0, spread_deg)) @ rot([1, 0, 0], 180)
        t = p_world - R @ p_tcp + rng.normal(size=3) * mm / 1000
        out.append(pose(R, t))
    return out


P_TCP = np.array([0.0, 0.004, 0.152])            # 夹爪指尖中点在法兰系 (示意值)
ROBOT_SERIAL = "NERO-TEST-0001"
P_WORLD = np.array([0.42, -0.05, 0.03])


def test_tcp_pivot_recovers_tip_and_point():
    rng = np.random.default_rng(10)
    rep = HE.solve_tcp_pivot(pivot_poses(rng, P_TCP, P_WORLD, mm=0.2))
    assert np.linalg.norm(np.asarray(rep["p_flange_tcp"]) - P_TCP) * 1000 < 1.0
    assert np.linalg.norm(np.asarray(rep["p_base_point"]) - P_WORLD) * 1000 < 1.0
    assert HE.evaluate_tcp_gates(rep) == []
    T = HE.tcp_matrix(rep)                       # p_flange = T @ p_tcp (TCP 姿态取法兰姿态)
    assert np.allclose(T[:3, :3], np.eye(3)) and np.allclose(T[:3, 3], rep["p_flange_tcp"])


def test_tcp_pivot_gates_reject_single_axis_and_few_samples():
    rng = np.random.default_rng(11)
    rep = HE.solve_tcp_pivot(pivot_poses(rng, P_TCP, P_WORLD, n=5, single_axis=True))
    fails = HE.evaluate_tcp_gates(rep)
    assert any("samples 5 <" in f for f in fails)
    assert any("rotation excitation" in f or "solver failed" in f for f in fails)


def test_tcp_artifact_candidate_then_held_out_validation_promotes():
    rng = np.random.default_rng(12)
    rep = HE.solve_tcp_pivot(pivot_poses(rng, P_TCP, P_WORLD, mm=0.2))
    payload = HE.payload_tcp(rep, gate_failures=HE.evaluate_tcp_gates(rep), robot_pose_source="synthetic",
                             tool="nero gripper fingertip midpoint", **provenance(rep))
    assert payload["status"] == "candidate_requires_independent_validation"
    assert payload["from_frame"] == "nero_tcp" and payload["to_frame"] == "nero_flange" and payload["unit"] == "m"
    art = HE.make_artifact("T_tcp_flange", payload, source="test", robot_serial=ROBOT_SERIAL,
                           uncertainty=HE.uncertainty_from_tcp_report(rep))
    # 独立验证: 换一个新点、新姿态 (不参与拟合) 顶住, 用标定出的 TCP 预测尖端位置
    p2 = np.array([0.38, 0.06, 0.02])
    held = pivot_poses(np.random.default_rng(13), P_TCP, p2, n=6, mm=0.2)
    T = np.asarray(art["payload"]["matrix"])
    pred = [(A @ T)[:3, 3] for A in held]
    val = HE.touch_validation(art["artifact_id"], pred, [p2] * len(held), method="tcp held-out pivot")
    assert val["passed"], val
    v = HE.promote_validated(art, val)
    HE.verify_artifact(v, kind="T_tcp_flange")                    # 默认 require_validated=True
    assert v["payload"]["validation"]["artifact_id"] == art["artifact_id"]
    assert v["artifact_id"] != art["artifact_id"]
    assert v["uncertainty"]["translation_m"] >= art["uncertainty"]["translation_m"]
    assert v["robot_serial"] == ROBOT_SERIAL
    cal = _codex_calibration_module()
    if cal is not None:                    # Codex 的 TCP 诊断按 schema nero.calib.T_flange_tcp.v1 + robot_serial 核验
        cal.CalibrationArtifact(**v).verify(expected_kind="T_tcp_flange", expected_schema="nero.calib.T_flange_tcp.v1",
                                            robot_serial=ROBOT_SERIAL)


@pytest.mark.parametrize("kind,missing", [("T_tcp_flange", "robot_serial"), ("T_base_cam_high", "sensor_serial"),
                                          ("T_ee_cam_wrist", "sensor_serial")])
def test_promote_refuses_artifact_without_the_serial_downstream_checks(kind, missing):
    """验证升级时必须记录下游要核对的序列号：产物不带序列号时，Codex verify 会对任何机器放行（D36）。"""
    k = HE.KINDS[kind]
    payload = {"schema": k["schema"], "kind": kind, "unit": "m", "from_frame": k["from_frame"], "to_frame": k["to_frame"],
               "matrix": np.eye(4).tolist(), "status": "candidate_requires_independent_validation"}
    serials = {"robot_serial": ROBOT_SERIAL, "sensor_serial": "CHADB420053"}
    serials[missing] = None
    art = HE.make_artifact(kind, payload, source="test", uncertainty={"translation_m": 0.001, "rotation_deg": 0.1},
                           **serials)
    pts = [P_WORLD + [0.01 * i, 0, 0] for i in range(5)]
    with pytest.raises(ValueError, match=missing):
        HE.promote_validated(art, HE.touch_validation(art["artifact_id"], pts, pts, method="x"))


def test_promote_refuses_failed_mismatched_or_rejected():
    rng = np.random.default_rng(14)
    rep = HE.solve_tcp_pivot(pivot_poses(rng, P_TCP, P_WORLD, mm=0.2))
    art = HE.make_artifact("T_tcp_flange", HE.payload_tcp(rep, gate_failures=[], robot_pose_source="synthetic",
                                                          tool="x"), source="test",
                           uncertainty=HE.uncertainty_from_tcp_report(rep))
    pts = [P_WORLD] * 5
    bad = HE.touch_validation(art["artifact_id"], [p + [0.01, 0, 0] for p in pts], pts, method="x")
    assert not bad["passed"]
    with pytest.raises(ValueError, match="did not pass"):
        HE.promote_validated(art, bad)
    good_other = HE.touch_validation("other-id", pts, pts, method="x")
    with pytest.raises(ValueError, match="artifact_id"):
        HE.promote_validated(art, good_other)
    few = HE.touch_validation(art["artifact_id"], pts[:2], pts[:2], method="x")
    assert not few["passed"] and any("points 2 <" in f for f in few["failures"])
    rej = HE.make_artifact("T_tcp_flange", HE.payload_tcp(rep, gate_failures=["x"], robot_pose_source="s", tool="x"),
                           source="test")
    with pytest.raises(ValueError, match="candidate"):
        HE.promote_validated(rej, HE.touch_validation(rej["artifact_id"], pts, pts, method="x"))


def test_validated_extrinsic_passes_codex_verify_and_candidate_is_flagged():
    rng = np.random.default_rng(15)
    X = pose(rot([1, -0.3, 0.2], 125), [0.85, 0.05, 0.55])
    Y = pose(np.eye(3), [0, 0, 0.05])
    Tf = robot_poses(rng)
    rep = HE.solve_eye_to_hand(Tf, [noisy(np.linalg.inv(X) @ A @ Y, rng) for A in Tf])
    dets = [{"n_corners": 24, "reprojection_rms_px": 0.4}] * len(Tf)
    art = HE.make_artifact("T_base_cam_high", HE.payload_extrinsic(
        "T_base_cam_high", rep["T"], report=rep, detections=dets, board=HE.UPSTREAM_BOARD, camera_K=K,
        camera_grid="color_raw 640x480", gate_failures=[], robot_pose_source="synthetic", **provenance(rep)),
        source="test", sensor_serial="CHADB420053", uncertainty=HE.uncertainty_from_report(rep))
    # 相机看到的板角点 (相机系) 经外参变到基座系, 与 TCP 尖端触碰的基座系坐标比
    p_cam = [np.array([0.05 * i, -0.03, 0.9]) for i in range(-2, 3)]
    truth = [(X @ np.r_[p, 1])[:3] + rng.normal(size=3) * 0.0008 for p in p_cam]
    T = np.asarray(art["payload"]["matrix"])
    val = HE.touch_validation(art["artifact_id"], [(T @ np.r_[p, 1])[:3] for p in p_cam], truth,
                              method="tcp touch on charuco corners")
    v = HE.promote_validated(art, val)
    HE.verify_artifact(v, kind="T_base_cam_high", sensor_serial="CHADB420053")
    assert HE.artifact_is_validated(v) and not HE.artifact_is_validated(art)
    cal = _codex_calibration_module()
    if cal is not None:
        cal.CalibrationArtifact(**v).verify(expected_kind="T_base_cam_high", sensor_serial="CHADB420053")


def test_promote_requires_flange_source_and_raw_q_per_sample():
    rng = np.random.default_rng(21)
    rep = HE.solve_tcp_pivot(pivot_poses(rng, P_TCP, P_WORLD, mm=0.2))
    pts = [P_WORLD + [0.01 * i, 0, 0] for i in range(5)]

    def cand(**prov):
        art = HE.make_artifact("T_tcp_flange", HE.payload_tcp(rep, gate_failures=[], robot_pose_source="synthetic",
                                                              tool="x", **prov),
                               source="test", robot_serial=ROBOT_SERIAL, uncertainty=HE.uncertainty_from_tcp_report(rep))
        return art, HE.touch_validation(art["artifact_id"], pts, pts, method="x")
    with pytest.raises(ValueError, match="flange_source"):
        HE.promote_validated(*cand())
    q_only = provenance(rep)
    del q_only["flange_source"]
    with pytest.raises(ValueError, match="flange_source"):
        HE.promote_validated(*cand(**q_only))
    fs_only = {"flange_source": FS}
    with pytest.raises(ValueError, match="sample_q_rad"):
        HE.promote_validated(*cand(**fs_only))
    v = HE.promote_validated(*cand(**provenance(rep)))
    assert v["payload"]["flange_source"] == FS and len(v["payload"]["sample_q_rad"]) == rep["sample_count"]


@pytest.mark.parametrize("prov,why", [
    ({"flange_source": {"kind": "urdf"}}, "kind"),
    ({"flange_source": {"kind": "solver_fk", "solver_id": "s"}}, "profile_hash"),
    ({"sample_q_rad": [[0.0] * 7]}, "sample_q_rad"),
    ({"sample_q_rad": "bad"}, "sample_q_rad"),
])
def test_payload_rejects_malformed_provenance(prov, why):
    rep = HE.solve_tcp_pivot(pivot_poses(np.random.default_rng(22), P_TCP, P_WORLD, mm=0.2))
    with pytest.raises(ValueError, match=why):
        HE.payload_tcp(rep, gate_failures=[], robot_pose_source="s", tool="x", **prov)


def test_flange_source_mismatch_rules():
    assert HE.flange_source_mismatch(FS, dict(FS)) is None
    assert "profile_hash" in HE.flange_source_mismatch(FS, {**FS, "profile_hash": "p1"})
    assert HE.flange_source_mismatch(FS, None).startswith("runtime")
    assert HE.flange_source_mismatch(None, FS).startswith("artifact")
    assert "kind" in HE.flange_source_mismatch({"kind": "sdk_fk"}, FS)

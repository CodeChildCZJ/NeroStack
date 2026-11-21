"""realstack/hw/cameras/intrinsics_calib.py —— 彩色内参 validated 等级"有证据才可用"（无硬件）。

覆盖 Codex 的要求：measured_unverified 仍不可执行；validated 必须带合格证据；拒绝未知 quality 值；
拒绝只改 tag、没有证据（以及证据是伪造或不匹配）的情况；不把 measured_unverified 改名为 factory。
"""
import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

from realstack.hw.cameras import intrinsics_calib as IC
from realstack.hw.cameras.depth_register import register_depth_to_color
from realstack.perception import handeye as HE
from realstack.perception import nero_loom_geometry as LG
from realstack.perception import rpent_segment as SG
from realstack.perception import rpent_upstream_views as UV
from realstack.tests.test_nero_loom_geometry import BOUNDS, OK_BRACKET, roundtrip
from realstack.tests.test_rpent_upstream_views import FS, T_BASE_CAM, T_FLANGE_CAM, T_BASE_FLANGE, artifact, capture
from realstack.tests.test_rpent_views import DIST, DK, MEASURED_NOTE, T, Cam, meta
from realstack.tests.test_rpent_segment import block_mask

# ChArUco 标定出来的 640x480 K（与 meta 里实测 K 不同，用来确认确实换成了产物的 K）
VK = np.array([[478.9, 0.0, 321.2], [0.0, 478.9, 237.4], [0.0, 0.0, 1.0]])
VD = [-0.0231, 0.0035, -0.00012, -0.00025, 0.0]
BOARD = asdict(HE.UPSTREAM_BOARD)
PROFILE = {"width": 640, "height": 480, "fps": 30, "format": "RGB"}


def h(tag):
    return hashlib.sha256(tag.encode()).hexdigest()


def candidate(*, serial="CHADB420053", K=VK, D=VD, n=15, rms=0.3, coverage=0.8, view_rms=0.35, kind="K_cam_high"):
    dets = [{"n_corners": 30, "reprojection_rms_px": view_rms} for _ in range(n)]
    p = IC.payload_intrinsics(kind, K, D, width=640, height=480, stream_profile=PROFILE,
                              report={"rms_px": rms, "coverage": coverage}, detections=dets,
                              image_sha256=[h(f"fit{i}") for i in range(n)], board=BOARD)
    return IC.make_intrinsics_artifact(p, source="test charuco", sensor_serial=serial,
                                       created_at_utc="2026-11-14T00:00:00Z")


def holdout(art, *, n=5, rms=0.45, tags=None):
    tags = tags or [f"hold{i}" for i in range(n)]
    return IC.holdout_validation(art, [{"n_corners": 28, "reprojection_rms_px": rms} for _ in tags],
                                 [h(t) for t in tags])


def validated(**kw):
    c = candidate(**kw)
    return IC.promote_intrinsics(c, holdout(c), created_at_utc="2026-11-14T00:00:01Z")


def forge(art, **payload_over):
    """手工改 payload 再重算 checksum：模拟"只改 tag"或伪造证据（checksum 只防误用，不防有意伪造）。"""
    a = json.loads(json.dumps(art))
    a["payload"].update(payload_over)
    a["checksum_sha256"] = IC.checksum(a["payload"])
    return a


def ok_q(art, **over):
    kw = dict(serial="CHADB420053", width=640, height=480, K=VK, distortion_coeffs=None)
    kw.update(over)
    return IC.k_quality_problem("validated", art, **kw)


# ---------------------------------------------------------------- 产物与升级
def test_checksum_matches_handeye_and_artifact_has_handeye_envelope():
    art = validated()
    assert IC.checksum(art["payload"]) == HE.checksum(art["payload"]) == art["checksum_sha256"]
    assert set(art) == set(HE.make_artifact("T_base_cam_high", {"x": 1}, source="s"))
    assert art["payload"]["status"] == "validated" and art["payload_schema"] == IC.SCHEMA
    assert art["payload"]["validated_from"] != art["artifact_id"]
    assert IC.intrinsics_artifact_problem(art) is None


def test_fit_gates_make_rejected_not_candidate():
    c = candidate(rms=0.9, n=10, coverage=0.3)
    p = c["payload"]
    assert p["status"] == "rejected_by_quality_gates"
    assert any("views 10 < 15" in f for f in p["gate_failures"]) and any("coverage" in f for f in p["gate_failures"])
    with pytest.raises(ValueError, match="only a candidate"):
        IC.promote_intrinsics(c, holdout(c))


@pytest.mark.parametrize("bad,match", [
    (dict(tags=["fit0", "hold1", "hold2", "hold3", "hold4"]), "also used for the fit"),
    (dict(rms=1.6), "p95"),
    (dict(n=3), "views 3 < 5"),
])
def test_promote_rejects_bad_holdout(bad, match):
    c = candidate()
    v = holdout(c, **bad)
    assert v["passed"] is False
    with pytest.raises(ValueError, match=match):
        IC.promote_intrinsics(c, v)
    with pytest.raises(ValueError, match=match):                 # 改成 passed=True 也没用：按原始数字重算
        IC.promote_intrinsics(c, {**v, "passed": True, "failures": []})


def test_promote_needs_serial_matching_validation_and_detected_boards():
    c = candidate(serial=None)
    with pytest.raises(ValueError, match="sensor_serial"):
        IC.promote_intrinsics(c, holdout(c))
    c = candidate()
    with pytest.raises(ValueError, match="artifact_id"):
        IC.promote_intrinsics(c, holdout(candidate(rms=0.31)))
    v = IC.holdout_validation(c, [None] * 5, [h(f"hold{i}") for i in range(5)])
    assert v["passed"] is False and "board not detected" in " ".join(v["failures"])


def test_payload_rejects_bad_inputs():
    with pytest.raises(ValueError, match="unknown intrinsics kind"):
        IC.payload_intrinsics("K_cam_side", VK, VD, width=640, height=480, stream_profile=PROFILE, report={},
                              detections=[], image_sha256=[], board=BOARD)
    with pytest.raises(ValueError, match="zero-skew"):
        IC.payload_intrinsics("K_cam_high", VK + np.array([[0, 1.0, 0], [0, 0, 0], [0, 0, 0]]), VD, width=640,
                              height=480, stream_profile=PROFILE, report={}, detections=[], image_sha256=[], board=BOARD)
    with pytest.raises(ValueError, match="stream_profile"):
        IC.payload_intrinsics("K_cam_high", VK, VD, width=640, height=480, stream_profile={"width": 640, "height": 360},
                              report={}, detections=[], image_sha256=[], board=BOARD)


# ---------------------------------------------------------------- 唯一判定 k_quality_problem
def test_factory_ok_and_valid_evidence_ok_on_rectified_and_raw_grid():
    assert IC.k_quality_problem("factory", None, serial=None, width=None, height=None, K=None) is None
    art = validated()
    assert ok_q(art) is None and ok_q(art, distortion_coeffs=[0.0] * 5) is None
    assert ok_q(art, distortion_coeffs=VD) is None and ok_q(art, distortion_coeffs=IC.dist_dict(VD)) is None
    assert ok_q(json.loads(json.dumps(art))) is None                       # JSON 往返后仍然可用


@pytest.mark.parametrize("q", ["Factory", "FACTORY", "validated_by_hand", "", None, 1, "board_calibrated"])
def test_unknown_quality_values_are_rejected(q):
    why = IC.k_quality_problem(q, validated(), serial="CHADB420053", width=640, height=480, K=VK)
    assert why.startswith("COLOR_K_QUALITY_UNKNOWN")


@pytest.mark.parametrize("q", ["measured_unverified", "unknown_unverified"])
def test_measured_stays_non_executable_even_with_a_valid_artifact(q):
    why = IC.k_quality_problem(q, validated(), serial="CHADB420053", width=640, height=480, K=VK)
    assert why.startswith("COLOR_K_UNVERIFIED")
    assert "measured_unverified" in IC.K_QUALITIES and "measured_unverified" not in IC.K_QUALITIES_EXECUTABLE


def test_tag_only_without_evidence_is_rejected():
    assert ok_q(None).startswith("COLOR_K_VALIDATED_WITHOUT_EVIDENCE")


def test_candidate_or_forged_status_is_rejected():
    c = candidate()
    assert ok_q(c).startswith("COLOR_K_EVIDENCE_INVALID") and "is not 'validated'" in ok_q(c)
    # 只把 status 改成 validated（重算 checksum），没有留出验证
    f = forge(c, status="validated", validated_from=c["artifact_id"])
    assert ok_q(f).startswith("COLOR_K_EVIDENCE_INVALID") and "holdout validation missing" in ok_q(f)
    # 伪造一个"passed"的留出验证，但数字不过闸门
    bad_v = {**holdout(c, rms=2.5), "passed": True, "failures": []}
    f = forge(c, status="validated", validated_from=c["artifact_id"], validation=bad_v)
    assert "holdout validation fails" in ok_q(f)
    # 拟合证据被改过（report rms 超限），哪怕 gate_failures 写成空
    good = validated()
    f = forge(good, report={**good["payload"]["report"], "rms_px": 0.9}, gate_failures=[])
    assert "fit evidence fails" in ok_q(f)
    # 改了 payload 却没重算 checksum
    t = json.loads(json.dumps(good))
    t["payload"]["K"][0][0] = 470.0
    assert "checksum mismatch" in ok_q(t)
    # 拿手眼产物冒充内参产物
    assert ok_q(artifact("T_base_cam_high", T_BASE_CAM)).startswith("COLOR_K_EVIDENCE_INVALID")


@pytest.mark.parametrize("over,match", [
    (dict(serial="CH2SA33006E"), "serial"), (dict(serial=None), "serial"),
    (dict(width=640, height=360), "image 640x360"), (dict(K=VK * np.array([[1.01, 1, 1], [1, 1, 1], [1, 1, 1]])), "K in use"),
    (dict(distortion_coeffs=[-0.05, 0, 0, 0, 0]), "raw-grid distortion"),
])
def test_valid_artifact_but_frame_mismatch_is_rejected(over, match):
    why = ok_q(validated(), **over)
    assert why.startswith("COLOR_K_EVIDENCE_MISMATCH") and match in why


# ---------------------------------------------------------------- 接入：视图层 / 上游视图 / Loom / SAM3 定位
def depth_block():
    d = np.zeros((480, 640), np.uint16)
    d[150:330, 230:410] = 900
    return d


def test_builder_uses_artifact_k_and_attaches_evidence():
    art = validated()
    vs = capture({"high": Cam(depth=depth_block(), m=meta(K_note=MEASURED_NOTE))}, intrinsics_artifacts={"high": art})
    for name in ("high/rgb", "high/rgb_rectified"):
        md = vs.views[name].metadata
        assert md["K_quality"] == "validated" and md["K_evidence"] is art and np.allclose(md["K"], VK)
    assert vs.views["high/rgb"].metadata["distortion"] == IC.dist_dict(VD)
    k = vs.capabilities["calibration.color_intrinsics.high"]
    assert k["state"] == "AVAILABLE" and k["calibration"] == "VALID"
    assert k["constraints"]["intrinsics_artifact_id"] == art["artifact_id"]
    reg = vs.capabilities["observe.depth.registered_color.high"]
    assert reg["state"] == "AVAILABLE" and reg["calibration"] == "VALID"
    exp = register_depth_to_color(depth_block(), DK, VK, T, (640, 480), None, fill_holes=1)
    assert np.array_equal(vs.views["high/depth_registered_rect"].array, exp)      # 配准也用了产物的 K


@pytest.mark.parametrize("make,match", [
    (lambda: validated(serial="CH2SA33006E"), "serial"),                                  # 另一台相机的产物
    (lambda: forge(candidate(n=10), status="validated", validated_from="x"), "fit evidence"),   # 伪造的 validated
])
def test_builder_ignores_bad_artifact_and_keeps_measured_quality(make, match):
    art = make()
    vs = capture({"high": Cam(depth=depth_block(), m=meta(K_note=MEASURED_NOTE))}, intrinsics_artifacts={"high": art})
    md = vs.views["high/rgb_rectified"].metadata
    assert md["K_quality"] == "measured_unverified" and md["K_evidence"] is None
    k = vs.capabilities["calibration.color_intrinsics.high"]
    assert k["state"] == "DEGRADED" and "intrinsics artifact rejected" in k["detail"] and match in k["detail"]


def validated_views(art=None):
    art = art or validated()
    cams = {"high": Cam(depth=depth_block(), m=meta(K_note=MEASURED_NOTE)),
            "wrist": Cam(name="wrist", m=meta(K_note=MEASURED_NOTE, serial="CH2SA33006E"))}
    vs = capture(cams, intrinsics_artifacts={"high": art})
    c2w = {"high": UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM), sensor_serial="CHADB420053",
                                       flange_source=FS),
           "wrist": UV.cam2world_wrist(artifact("T_ee_cam_wrist", T_FLANGE_CAM, serial="CH2SA33006E"), T_BASE_FLANGE,
                                       sensor_serial="CH2SA33006E", flange_source=FS)}
    return vs, UV.camera_obs_part(vs, c2w, now_monotonic_s=100.0, qpos_bracket=OK_BRACKET)[1]


def test_upstream_view_projects_with_validated_k_but_not_with_tag_only():
    vs, views = validated_views()
    hi = views["cam_high"]["camera_meta"]
    assert hi["projection_valid"] is True and hi["K_quality"] == "validated", hi["projection_limitation"]
    assert np.allclose(hi["intrinsic_K"], VK) and hi["K_evidence"]["artifact_id"]
    wr = views["cam_wrist"]["camera_meta"]                         # 腕部没给产物：仍是 measured，不可投影
    assert wr["projection_valid"] is False and wr["K_quality"] == "measured_unverified"
    # 手工把腕部视图的 tag 改成 validated（没有证据）
    v = vs.views["wrist/rgb_rectified"]
    vs.views["wrist/rgb_rectified"] = type(v)(**{**v.__dict__, "metadata": {**v.metadata, "K_quality": "validated"}})
    c2w = UV.cam2world_wrist(artifact("T_ee_cam_wrist", T_FLANGE_CAM, serial="CH2SA33006E"), T_BASE_FLANGE,
                             sensor_serial="CH2SA33006E", flange_source=FS)
    m = UV.upstream_view(vs, "wrist", c2w, now_monotonic_s=100.0, qpos_bracket=OK_BRACKET)["camera_meta"]
    assert m["projection_valid"] is False and "COLOR_K_VALIDATED_WITHOUT_EVIDENCE" in m["projection_limitation"]


def test_loom_back_project_accepts_validated_and_rejects_redigested_tag_edits():
    _, views = validated_views()
    meta_, depths = roundtrip(LG.loom_observation_artifacts(views))
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is True and out["tier"] == "base", out["reason"]
    z = float(np.nanmedian(depths["cam_high"][238:243, 318:323]))
    assert np.allclose(out["point_camera"], [(320 - VK[0, 2]) * z / VK[0, 0], (240 - VK[1, 2]) * z / VK[1, 1], z],
                       atol=1e-4)
    # 绕过 meta_digest（改完重算摘要）：腕部只改 tag、高位相机换掉证据 K —— 都要被证据核对拦下
    for cam, over, code in (("cam_wrist", {"K_quality": "validated"}, "COLOR_K_VALIDATED_WITHOUT_EVIDENCE"),
                            ("cam_wrist", {"K_quality": "factory_validated"}, "COLOR_K_QUALITY_UNKNOWN"),
                            ("cam_high", {"intrinsic_K": (VK * [[1.02], [1.02], [1]]).tolist()},
                             "COLOR_K_EVIDENCE_MISMATCH")):
        m2 = json.loads(json.dumps(meta_))
        e = m2["cameras"][cam]
        e.update(over)
        e["meta_digest"] = LG._digest(e)
        out = LG.back_project(m2, depths[cam], camera=cam, row=240, col=320, base_xyz_bounds=BOUNDS)
        assert out["ok"] is False and out["tier"] == "none" and code in out["reason"], (cam, out["reason"])


def test_localize_mask_validated_available_tag_only_never_even_degraded():
    _, views = validated_views()
    out = SG.localize_mask(block_mask(), views["cam_high"])
    assert out["camera"]["state"] == "AVAILABLE" and out["base"]["state"] == "AVAILABLE", out
    for q, code in (("validated", "COLOR_K_VALIDATED_WITHOUT_EVIDENCE"), ("Factory", "COLOR_K_QUALITY_UNKNOWN")):
        v = {**views["cam_high"], "camera_meta": {**views["cam_high"]["camera_meta"], "K_quality": q, "K_evidence": None}}
        out = SG.localize_mask(block_mask(), v, allow_degraded=True)
        assert out["camera"]["state"] == "UNAVAILABLE" and code in out["camera"]["reason"]
        assert out["camera"]["point_xyz"] is None and out["base"]["state"] == "UNAVAILABLE"
    v = {**views["cam_high"], "camera_meta": {**views["cam_high"]["camera_meta"], "K_quality": "measured_unverified"}}
    out = SG.localize_mask(block_mask(), v, allow_degraded=True)              # 诊断路径照旧：DEGRADED，无基座系
    assert out["camera"]["state"] == "DEGRADED" and out["base"]["state"] == "UNAVAILABLE"

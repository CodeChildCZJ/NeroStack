"""realstack/perception/nero_loom_geometry.py —— realstack 视图 -> Loom EnvState 文件 + 带闸门的定位后端（无硬件、无 GPU）。"""
import base64
import io
import json

import numpy as np
import pytest

from realstack.perception import nero_loom_geometry as LG
from realstack.perception import rpent_upstream_views as UV
from realstack.tests.test_rpent_upstream_views import FS, T_BASE_CAM, T_BASE_FLANGE, T_FLANGE_CAM, artifact, capture
from realstack.tests.test_rpent_views import CK, MEASURED_NOTE, Cam, meta

BOUNDS = ((-1.5, -1.5, -1.5), (1.5, 1.5, 1.5))
OK_BRACKET = UV.QposBracket(before_host_after_monotonic_s=99.80, after_host_before_monotonic_s=99.96,
                            delta_linf_rad=2e-4)


def views_for(*, high_art=True, wrist_art=True, note="ok (test: factory)", depth_high=None, bracket=OK_BRACKET):
    d = depth_high
    if d is None:
        d = np.zeros((480, 640), np.uint16)
        d[150:330, 230:410] = 900
    cams = {"high": Cam(depth=d, m=meta(K_note=note)),
            "wrist": Cam(name="wrist", m=meta(K_note=note, serial="CH2SA33006E"))}
    vs = capture(cams)
    c2w = {"high": UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM) if high_art else None,
                                       sensor_serial="CHADB420053", flange_source=FS),
           "wrist": UV.cam2world_wrist(artifact("T_ee_cam_wrist", T_FLANGE_CAM, serial="CH2SA33006E")
                                       if wrist_art else None, T_BASE_FLANGE, sensor_serial="CH2SA33006E", flange_source=FS)}
    _, views = UV.camera_obs_part(vs, c2w, now_monotonic_s=100.0, qpos_bracket=bracket)
    return views


def roundtrip(arts):
    """模拟 Loom 侧存成 EnvState 文件再读回：meta 走 JSON，深度走 np.save/np.load。"""
    meta_rt = json.loads(json.dumps(arts["camera_meta.json"], allow_nan=False))
    depths = {}
    for name in ("cam_high", "cam_wrist"):
        buf = io.BytesIO()
        np.save(buf, arts[f"{name}_depth.npy"])
        buf.seek(0)
        depths[name] = np.load(buf)
    return meta_rt, depths


@pytest.fixture
def env():
    return roundtrip(LG.loom_observation_artifacts(views_for()))


def expected_cam_point(depth, row, col, r=2):
    win = depth[row - r:row + r + 1, col - r:col + r + 1]
    z = float(np.nanmedian(win))
    return np.array([(col - CK[0, 2]) * z / CK[0, 0], (row - CK[1, 2]) * z / CK[1, 1], z])


# ---------------------------------------------------------------- EnvState 文件
def test_artifacts_have_loom_names_and_json_safe_meta():
    views = views_for()
    arts = LG.loom_observation_artifacts(views)
    assert set(arts) == {"cam_high.png", "cam_high_depth.npy", "cam_wrist.png", "cam_wrist_depth.npy",
                         "camera_meta.json"}
    assert arts["cam_high.png"].dtype == np.uint8 and arts["cam_high.png"].shape == (480, 640, 3)
    assert arts["cam_high_depth.npy"].dtype == np.float32
    meta_ = arts["camera_meta.json"]
    json.dumps(meta_, allow_nan=False)                       # 不许有 NaN / numpy 类型
    assert meta_["schema"] == LG.SCHEMA and meta_["world_frame"] == "nero_base"
    assert meta_["observation_camera_map"] == {"main": "cam_high", "extra_0": "cam_wrist"}
    e = meta_["cameras"]["cam_high"]
    assert e["image_artifact"] == "cam_high.png" and e["depth_artifact"] == "cam_high_depth.npy"
    assert np.allclose(e["intrinsic_K"], views["cam_high"]["camera_meta"]["intrinsic_K"])
    ci = e["color_intrinsics"]
    assert (ci["fx"], ci["fy"], ci["ppx"], ci["ppy"]) == (e["intrinsic_K"][0][0], e["intrinsic_K"][1][1],
                                                          e["intrinsic_K"][0][2], e["intrinsic_K"][1][2])
    assert e["projection_valid"] is True and np.allclose(e["cam2world_cv"], T_BASE_CAM)
    assert e["depth_sha256"] == LG.array_sha256(arts["cam_high_depth.npy"])


def test_main_camera_must_exist():
    with pytest.raises(ValueError, match="main"):
        LG.loom_observation_artifacts(views_for(), main="cam_side")


def test_missing_handeye_serialises_cam2world_as_none_not_nan():
    meta_ = LG.loom_camera_meta(views_for(high_art=False))
    e = meta_["cameras"]["cam_high"]
    assert e["cam2world_cv"] is None and e["projection_valid"] is False
    assert e["projection_limitation"].startswith("missing_or_invalid_high_handeye")


# ---------------------------------------------------------------- back_project
def test_back_project_high_after_envstate_roundtrip(env):
    meta_, depths = env
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is True and out["state"] == "OK" and out["tier"] == "base", out["reason"]
    p_cam = expected_cam_point(depths["cam_high"], 240, 320)
    assert np.allclose(out["point_camera"], p_cam, atol=1e-4)
    assert np.allclose(out["point_base"], (T_BASE_CAM @ np.r_[p_cam, 1])[:3], atol=1e-4)
    assert out["world_xyz"] == out["point_base"] and out["coordinate_frame"] == "nero_base"
    assert out["pixel"] == [240, 320] and out["source"] == "single_view_rgbd"
    assert out["valid_depth_pixels_in_window"] == 25
    assert out["cam2world_source"].startswith("static_high_extrinsics:")


def test_observation_camera_map_alias_resolves(env):
    meta_, depths = env
    out = LG.back_project(meta_, depths["cam_high"], camera="main", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is True and out["camera"] == "cam_high"


def test_missing_workspace_bounds_is_unavailable_not_defaulted(env):
    meta_, depths = env
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=240, col=320)
    assert out["ok"] is False and out["state"] == "UNAVAILABLE" and out["point_base"] is None
    assert out["tier"] == "camera" and out["point_camera"] is not None
    assert out["reason"].startswith("UNAVAILABLE:workspace_unset")


def test_missing_handeye_keeps_camera_point_but_no_base_point():
    meta_, depths = roundtrip(LG.loom_observation_artifacts(views_for(high_art=False)))
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and out["tier"] == "camera" and out["point_base"] is None
    assert out["world_xyz"] is None and out["reason"].startswith("missing_or_invalid_high_handeye")


@pytest.mark.parametrize("field,value", [("projection_valid", True), ("cam2world_cv", np.eye(4).tolist()),
                                         ("K_quality", "factory"), ("intrinsic_K", (2 * CK).tolist())])
def test_hand_edited_meta_is_rejected(field, value):
    meta_, depths = roundtrip(LG.loom_observation_artifacts(views_for(high_art=False, note=MEASURED_NOTE)))
    meta_["cameras"]["cam_high"][field] = value
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and out["tier"] == "none" and "meta_digest" in out["reason"]


def test_depth_from_another_step_is_rejected(env):
    meta_, depths = env
    other = depths["cam_high"].copy()
    other[0, 0] = 0.5
    out = LG.back_project(meta_, other, camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and "depth_sha256" in out["reason"]
    out = LG.back_project(meta_, depths["cam_high"].astype(np.float64), camera="cam_high", row=240, col=320,
                          base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and "depth_sha256" in out["reason"]
    out = LG.back_project(meta_, None, camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and "depth artifact missing" in out["reason"]


def test_measured_k_gives_no_points_at_all():
    meta_, depths = roundtrip(LG.loom_observation_artifacts(views_for(note=MEASURED_NOTE)))
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and out["tier"] == "none" and out["point_camera"] is None
    assert "COLOR_K_UNVERIFIED" in out["reason"]


def test_unknown_camera_and_out_of_bounds_pixel_are_unavailable(env):
    meta_, depths = env
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_side", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and "cam_high" in out["reason"]
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=480, col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and "out of image bounds" in out["reason"]


def test_window_without_enough_valid_depth_is_unavailable(env):
    meta_, depths = env
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=20, col=20, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and out["tier"] == "none" and "valid depth pixels" in out["reason"]


def test_base_point_outside_bounds_is_unavailable(env):
    meta_, depths = env
    tight = ((5.0, 5.0, 5.0), (6.0, 6.0, 6.0))
    out = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=240, col=320, base_xyz_bounds=tight)
    assert out["ok"] is False and out["tier"] == "camera" and "outside base_xyz_bounds" in out["reason"]


def test_optional_age_recheck(env):
    meta_, depths = env
    kw = dict(camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert LG.back_project(meta_, depths["cam_high"], now_monotonic_s=100.1, max_observation_age_s=0.5, **kw)["ok"]
    out = LG.back_project(meta_, depths["cam_high"], now_monotonic_s=130.0, max_observation_age_s=0.5, **kw)
    assert out["ok"] is False and "age" in out["reason"]
    with pytest.raises(ValueError, match="together"):
        LG.back_project(meta_, depths["cam_high"], now_monotonic_s=130.0, **kw)


@pytest.mark.parametrize("kw", [dict(row=1.5), dict(row=True), dict(window_radius=-1), dict(min_valid_pixels=0),
                                dict(min_valid_pixels=26)])
def test_bad_parameters_raise(env, kw):
    meta_, depths = env
    args = dict(camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    args.update(kw)
    with pytest.raises(ValueError):
        LG.back_project(meta_, depths["cam_high"], **args)


# ---------------------------------------------------------------- back_project_correspondence
def test_correspondence_on_real_views_wrist_only_and_disagreeing_pair(env):
    meta_, depths = env
    w = LG.back_project(meta_, depths["cam_wrist"], camera="cam_wrist", row=240, col=320, base_xyz_bounds=BOUNDS)
    assert w["ok"], w["reason"]
    out = LG.back_project_correspondence(meta_, depths, wrist_row=240, wrist_col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is True and out["source"] == "wrist_only" and out["point_base"] == w["point_base"]
    assert out["confidence"]["level"] == "unavailable"
    assert out["pixel_correspondence"] == {"third_person": None, "wrist": [240, 320]}
    # 合成场景里两台相机看到的不是同一个面，基座系点相差很远 -> 不融合，仍用腕部点
    h = LG.back_project(meta_, depths["cam_high"], camera="cam_high", row=240, col=320, base_xyz_bounds=BOUNDS)
    out = LG.back_project_correspondence(meta_, depths, wrist_row=240, wrist_col=320, third_person_row=240,
                                         third_person_col=320, base_xyz_bounds=BOUNDS)
    dlt = float(np.linalg.norm(np.subtract(h["point_base"], w["point_base"])))
    assert dlt > 0.06 and out["confidence"]["level"] == "very_low"
    assert out["source"] == "wrist_with_low_confidence_third_person_check" and out["point_base"] == w["point_base"]
    assert out["point_base_wrist"] == w["point_base"] and out["point_base_third_person"] == h["point_base"]
    assert abs(out["base_point_delta_m"] - round(dlt, 5)) < 1e-5


@pytest.mark.parametrize("offset_m,source", [(0.010, "multi_view_fused"), (0.025, "multi_view_fused"),
                                             (0.050, "wrist_with_low_confidence_third_person_check")])
def test_correspondence_fusion_rule(monkeypatch, offset_m, source):
    pw, pt = [0.5, 0.0, 0.1], [0.5 + offset_m, 0.0, 0.1]

    def fake(camera_meta, depth, *, camera, row, col, **kw):
        p = pw if camera == "cam_wrist" else pt
        return {"ok": True, "state": "OK", "tier": "base", "camera": camera, "pixel": [row, col], "point_base": p,
                "reason": None}
    monkeypatch.setattr(LG, "back_project", fake)
    out = LG.back_project_correspondence({}, {}, wrist_row=1, wrist_col=2, third_person_row=3, third_person_col=4)
    assert out["ok"] is True and out["source"] == source
    if source == "multi_view_fused":
        assert np.allclose(out["point_base"], np.add(pw, pt) / 2) and out["diagnostics"]["fusion_enabled"] is True
    else:
        assert out["point_base"] == pw and out["diagnostics"]["fusion_enabled"] is False


def test_confidence_levels_match_loom_thresholds():
    assert [LG.confidence_from_delta(d)["level"] for d in (0.01, 0.02, 0.05, 0.07)] == \
        ["high", "medium", "low", "very_low"]


def test_correspondence_never_falls_back_to_third_person_when_wrist_unavailable():
    meta_, depths = roundtrip(LG.loom_observation_artifacts(views_for(wrist_art=False)))
    out = LG.back_project_correspondence(meta_, depths, wrist_row=240, wrist_col=320, third_person_row=240,
                                         third_person_col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and out["state"] == "UNAVAILABLE" and out["point_base"] is None
    assert out["reason"].startswith("wrist:") and "missing_or_invalid_wrist_handeye" in out["reason"]
    assert out["diagnostics"]["third_person"]["ok"] is True       # cam_high 本身可用，但不拿来替代


def test_wrist_not_bracketed_makes_correspondence_unavailable():
    meta_, depths = roundtrip(LG.loom_observation_artifacts(views_for(bracket=None)))
    out = LG.back_project_correspondence(meta_, depths, wrist_row=240, wrist_col=320, base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and "no qpos bracket" in out["reason"]


def test_correspondence_requires_both_third_person_coordinates(env):
    meta_, depths = env
    with pytest.raises(ValueError):
        LG.back_project_correspondence(meta_, depths, wrist_row=240, wrist_col=320, third_person_row=10,
                                       base_xyz_bounds=BOUNDS)


# ---------------------------------------------------------------- segment
def sam3_response(mask=None, found=True):
    if not found:
        return {"found": False, "score": None, "box": None, "mask_png_base64": None, "mask_shape": None,
                "reason": "no instance above min_score"}
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(buf, format="PNG")
    return {"found": True, "score": 0.91, "box": [300.0, 220.0, 340.0, 260.0],
            "mask_png_base64": base64.b64encode(buf.getvalue()).decode("ascii"), "mask_shape": list(mask.shape),
            "reason": None}


def block_mask():
    m = np.zeros((480, 640), bool)
    m[220:260, 300:340] = True
    return m


def test_segment_gives_base_point_only_when_everything_passes(env):
    meta_, depths = env
    out = LG.localize_segment(sam3_response(block_mask()), meta_, depths["cam_high"], camera="cam_high",
                              base_xyz_bounds=BOUNDS)
    assert out["ok"] is True and out["found"] is True and out["state"] == "OK" and out["tier"] == "base"
    assert out["mask_pixels"] == 1600 and out["valid_depth_pixels"] > 0 and out["valid_localization_pixels"] > 0
    assert out["world_error"] is None and out["score"] == 0.91 and out["mask_shape"] == [480, 640]
    pts = depths["cam_high"][220:260, 300:340]
    z = float(np.nanmedian(pts))
    assert abs(out["point_camera_xyz"][2] - z) < 1e-3
    assert out["point_xyz"] is not None and len(out["point_xyz"]) == 3


def test_segment_without_bounds_or_handeye_returns_no_point_xyz(env):
    meta_, depths = env
    out = LG.localize_segment(sam3_response(block_mask()), meta_, depths["cam_high"], camera="cam_high")
    assert out["ok"] is False and out["point_xyz"] is None and out["point_camera_xyz"] is not None
    assert out["world_error"].startswith("UNAVAILABLE:workspace_unset")
    meta2, depths2 = roundtrip(LG.loom_observation_artifacts(views_for(high_art=False)))
    out = LG.localize_segment(sam3_response(block_mask()), meta2, depths2["cam_high"], camera="cam_high",
                              base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and out["point_xyz"] is None and out["tier"] == "camera"
    assert out["world_error"].startswith("missing_or_invalid_high_handeye")


def test_segment_not_found_and_tampered_meta(env):
    meta_, depths = env
    out = LG.localize_segment(sam3_response(found=False), meta_, depths["cam_high"], camera="cam_high",
                              base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and out["found"] is False and out["world_error"] == "no instance above min_score"
    meta_["cameras"]["cam_high"]["cam2world_cv"] = np.eye(4).tolist()
    out = LG.localize_segment(sam3_response(block_mask()), meta_, depths["cam_high"], camera="cam_high",
                              base_xyz_bounds=BOUNDS)
    assert out["ok"] is False and out["found"] is True and "meta_digest" in out["world_error"]


# ---------------------------------------------------------------- perception_setup
def test_perception_setup_summarises_each_camera():
    meta_, _ = roundtrip(LG.loom_observation_artifacts(views_for(wrist_art=False)))
    s = LG.perception_setup(meta_)
    assert s["observation_camera_map"]["main"] == "cam_high"
    hi, wr = s["cameras"]["cam_high"], s["cameras"]["cam_wrist"]
    assert hi["meta_digest_ok"] is True and hi["projection_valid"] is True and hi["cam2world_translation_m"]
    assert wr["projection_valid"] is False and wr["projection_limitation"].startswith("missing_or_invalid_wrist")
    assert wr["cam2world_translation_m"] is None
    assert "UNAVAILABLE" in s["current_policy"]


def test_segment_checks_the_segmented_image_when_given():
    arts = LG.loom_observation_artifacts(views_for())
    meta_, depths = roundtrip(arts)
    kw = dict(camera="cam_high", base_xyz_bounds=BOUNDS)
    ok = LG.localize_segment(sam3_response(block_mask()), meta_, depths["cam_high"], image_rgb=arts["cam_high.png"], **kw)
    assert ok["ok"] is True
    raw = arts["cam_high.png"].copy()
    raw[0, 0, 0] ^= 1                                          # 例如未去畸变的原图、或另一步的图
    out = LG.localize_segment(sam3_response(block_mask()), meta_, depths["cam_high"], image_rgb=raw, **kw)
    assert out["ok"] is False and "rgb_sha256" in out["world_error"] and out["point_xyz"] is None

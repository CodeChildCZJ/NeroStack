"""realstack/perception/rpent_segment.py —— SAM3 mask -> 二维 / 相机系 / 基座系三层定位（无硬件、无 GPU）。"""
import base64
import io

import numpy as np
import pytest

from realstack.perception import rpent_segment as SG
from realstack.perception import rpent_upstream_views as UV
from realstack.tests.test_rpent_upstream_views import FS, T_BASE_CAM, artifact, capture
from realstack.tests.test_rpent_views import CK, MEASURED_NOTE, Cam, meta


def upstream_encode_mask_png(mask):
    """与上游 rpent/robots/components/sam3_server.py:65-70 `_encode_mask_png` 逐行相同。"""
    from PIL import Image
    image = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L")
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def block_mask(r0=220, r1=260, c0=300, c1=340, shape=(480, 640)):
    m = np.zeros(shape, bool)
    m[r0:r1, c0:c1] = True
    return m


def view_for(note="ok (test: factory)", art=True, depth_mm=900):
    d = np.zeros((480, 640), np.uint16)
    d[150:330, 230:410] = depth_mm
    vs = capture({"high": Cam(depth=d, m=meta(K_note=note))})
    a = artifact("T_base_cam_high", T_BASE_CAM) if art else None
    return UV.upstream_view(vs, "high", UV.cam2world_static(a, sensor_serial="CHADB420053", flange_source=FS), now_monotonic_s=100.0)


def test_decode_matches_upstream_encoder():
    m = block_mask()
    got = SG.decode_mask_png_base64(upstream_encode_mask_png(m), mask_shape=[480, 640])
    assert got.dtype == bool and np.array_equal(got, m)
    with pytest.raises(ValueError, match="shape"):
        SG.decode_mask_png_base64(upstream_encode_mask_png(m), mask_shape=[100, 100])


def test_mask_summary_needs_only_the_mask():
    s = SG.mask_summary(block_mask())
    assert s["mask_pixels"] == 40 * 40 and s["box_rc"] == [220, 300, 259, 339] and s["centroid_pixel"] == [240, 320]
    assert SG.mask_summary(np.zeros((4, 4), bool))["mask_pixels"] == 0


def test_factory_k_and_validated_handeye_gives_all_three_tiers():
    v = view_for()
    out = SG.localize_mask(block_mask(), v)
    assert out["mask"]["mask_pixels"] == 1600
    cam, base = out["camera"], out["base"]
    assert cam["state"] == "AVAILABLE" and base["state"] == "AVAILABLE", (cam, base)
    z = float(np.nanmedian(v["depth"][220:260, 300:340]))
    r, c = 239.5, 319.5                                       # 40x40 块的中位像素
    p_cam = np.array([(c - CK[0, 2]) / CK[0, 0] * z, (r - CK[1, 2]) / CK[1, 1] * z, z])
    assert np.allclose(cam["point_xyz"], p_cam, atol=2e-3)
    assert np.allclose(base["point_xyz"], (T_BASE_CAM @ np.r_[p_cam, 1])[:3], atol=2e-3)
    assert base["frame"] == "nero_base" and cam["frame"] == "cam_high_color_optical"


def test_missing_handeye_keeps_camera_tier_but_base_unavailable():
    out = SG.localize_mask(block_mask(), view_for(art=False))
    assert out["camera"]["state"] == "AVAILABLE"
    assert out["base"]["state"] == "UNAVAILABLE" and out["base"]["point_xyz"] is None
    assert out["base"]["reason"].startswith("missing_or_invalid_high_handeye")


def test_measured_k_blocks_camera_points_unless_explicitly_allowed():
    v = view_for(note=MEASURED_NOTE)
    out = SG.localize_mask(block_mask(), v)
    assert out["camera"]["state"] == "UNAVAILABLE" and out["camera"]["point_xyz"] is None
    assert "COLOR_K_UNVERIFIED" in out["camera"]["reason"]
    assert out["base"]["state"] == "UNAVAILABLE"
    assert out["mask"]["mask_pixels"] == 1600                 # 二维部分不受影响
    diag = SG.localize_mask(block_mask(), v, allow_degraded=True)
    assert diag["camera"]["state"] == "DEGRADED" and diag["camera"]["point_xyz"] is not None
    assert diag["base"]["state"] == "UNAVAILABLE"             # 诊断模式也不给基座系点


def test_too_few_valid_depth_pixels_and_shape_mismatch():
    m = np.zeros((480, 640), bool)
    m[0:3, 0:3] = True                                        # 深度为 0 的角落
    out = SG.localize_mask(m, view_for())
    assert out["camera"]["state"] == "UNAVAILABLE" and "too few valid depth pixels" in out["camera"]["reason"]
    out = SG.localize_mask(np.ones((10, 10), bool), view_for())
    assert out["camera"]["state"] == "UNAVAILABLE" and "shape" in out["camera"]["reason"]
    assert out["mask"]["mask_pixels"] == 100


def test_depth_range_and_workspace_bounds_filter():
    v = view_for(depth_mm=2500)                               # 超出默认 0.15-2.0 m
    out = SG.localize_mask(block_mask(), v)
    assert out["camera"]["state"] == "UNAVAILABLE" and "depth range" in out["camera"]["reason"]
    v = view_for()
    out = SG.localize_mask(block_mask(), v, base_xyz_bounds=((5.0, 5.0, 5.0), (6.0, 6.0, 6.0)))
    assert out["camera"]["state"] == "AVAILABLE"
    assert out["base"]["state"] == "UNAVAILABLE" and "workspace" in out["base"]["reason"]


def test_sam3_not_found_result_gives_only_reason():
    out = SG.localize_sam3_result({"found": False, "reason": "no match above min_score"}, view_for())
    assert out["found"] is False and out["mask"] is None and "no match" in out["reason"]
    m = block_mask()
    res = {"found": True, "score": 0.9, "box": [300, 220, 340, 260], "mask_png_base64": upstream_encode_mask_png(m),
           "mask_shape": [480, 640]}
    out = SG.localize_sam3_result(res, view_for())
    assert out["found"] is True and out["score"] == 0.9 and out["base"]["state"] == "AVAILABLE"


# ---------------------------------------------------------------- Codex OFFLINE-R2 对 45a777e 的评审 #1-#4
def _with_meta(v, **over):
    return {**v, "camera_meta": {**v["camera_meta"], **over}}


@pytest.mark.parametrize("mutate", ["fx0", "fy0", "fx_neg", "skew", "k10", "k22", "k20"])
def test_invalid_pinhole_K_never_gives_points(mutate):
    v = view_for()
    K = np.array(v["camera_meta"]["intrinsic_K"], dtype=np.float64)
    if mutate == "fx0":
        K[0, 0] = 0.0
    elif mutate == "fy0":
        K[1, 1] = 0.0
    elif mutate == "fx_neg":
        K[0, 0] = -K[0, 0]
    elif mutate == "skew":
        K[0, 1] = 0.5
    elif mutate == "k10":
        K[1, 0] = 0.5
    elif mutate == "k22":
        K[2, 2] = 2.0
    else:
        K[2, 0] = 1e-3
    out = SG.localize_mask(block_mask(), _with_meta(v, intrinsic_K=K))
    assert out["camera"]["state"] == "UNAVAILABLE" and out["camera"]["point_xyz"] is None
    assert "pinhole" in out["camera"]["reason"]
    assert out["base"]["state"] == "UNAVAILABLE"


def test_camera_tier_requires_camera_geometry_valid():
    v = view_for()
    stale = _with_meta(v, camera_geometry_valid=False, camera_geometry_limitation="depth age 0.5 s > 0.2 s")
    out = SG.localize_mask(block_mask(), stale)
    assert out["camera"]["state"] == "UNAVAILABLE" and "depth age" in out["camera"]["reason"]
    legacy = {**v, "camera_meta": {k: x for k, x in v["camera_meta"].items() if k != "camera_geometry_valid"}}
    out = SG.localize_mask(block_mask(), legacy)                      # 不是 upstream_view 产出的视图：拒绝
    assert out["camera"]["state"] == "UNAVAILABLE" and "camera_geometry_valid" in out["camera"]["reason"]


def test_explicit_max_frame_age_rechecks_each_stream():
    v = view_for()                                                    # rgb 99.95, depth 99.94
    ok = SG.localize_mask(block_mask(), v, now_monotonic_s=100.1, max_frame_age_s=0.5)
    assert ok["camera"]["state"] == "AVAILABLE"
    old = SG.localize_mask(block_mask(), v, now_monotonic_s=100.5, max_frame_age_s=0.5)
    assert old["camera"]["state"] == "UNAVAILABLE" and "depth" in old["camera"]["reason"]
    fut = SG.localize_mask(block_mask(), v, now_monotonic_s=99.0, max_frame_age_s=0.5)
    assert fut["camera"]["state"] == "UNAVAILABLE"
    with pytest.raises(ValueError, match="together"):
        SG.localize_mask(block_mask(), v, now_monotonic_s=100.1)


@pytest.mark.parametrize("kw", [
    {"min_valid_depth_pixels": 0}, {"min_valid_depth_pixels": -3}, {"min_valid_depth_pixels": 2.5},
    {"min_valid_depth_pixels": True},
    {"depth_range_m": (2.0, 0.15)}, {"depth_range_m": (float("nan"), 1.0)}, {"depth_range_m": (-0.1, 1.0)},
    {"depth_range_m": (0.1,)},
    {"base_xyz_bounds": ((0, 0, 0), (1, -1, 1))}, {"base_xyz_bounds": ((0, 0, float("nan")), (1, 1, 1))},
    {"base_xyz_bounds": ((0, 0), (1, 1))},
    {"max_frame_age_s": -1.0, "now_monotonic_s": 100.0}, {"max_frame_age_s": float("nan"), "now_monotonic_s": 100.0},
])
def test_invalid_parameters_raise(kw):
    with pytest.raises(ValueError):
        SG.localize_mask(block_mask(), view_for(), **kw)


@pytest.mark.parametrize("bad", ["scaled", "reflection", "not_homogeneous"])
def test_base_tier_requires_proper_se3_even_if_flag_says_valid(bad):
    v = view_for()
    T = np.array(v["camera_meta"]["cam2world_cv"], dtype=np.float64)
    if bad == "scaled":
        T[:3, :3] *= 1.01
    elif bad == "reflection":
        T[:3, 0] *= -1.0
    else:
        T[3] = [0.0, 0.0, 0.1, 1.0]
    out = SG.localize_mask(block_mask(), _with_meta(v, cam2world_cv=T, projection_valid=True))
    assert out["camera"]["state"] == "AVAILABLE"
    assert out["base"]["state"] == "UNAVAILABLE" and "SE(3)" in out["base"]["reason"]

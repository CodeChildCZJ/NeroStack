"""realstack/hw/cameras/rpent_views.py —— RPent 相机/深度观测层（无硬件）。"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.core.types import DepthImage, Image, Stamped
from realstack.hw.cameras.depth_register import (
    intrinsic_matrix, register_depth_to_color, t_color_depth_from_orbbec)
from realstack.hw.cameras.rpent_views import CameraViewBuilder, capability_ids_for

# cam_high 出厂值 (CHADB420053) + 实测 640x480 彩色 K
DK = intrinsic_matrix(384.63079833984375, 384.63079833984375, 309.9573974609375, 240.33560180664062)
CK = intrinsic_matrix(480.55, 480.55, 320.04, 236.33)
DIST = {"k1": -0.022507, "k2": 0.003179, "k3": 0.0, "p1": -0.000145, "p2": -0.000275}
T = t_color_depth_from_orbbec([1, 0, 0, 0, 1, 0, 0, 0, 1], [-12.49, 0.144, -1.102])

DESCRIPTOR_FIELDS = {"t_capture_monotonic_s", "t_receive_monotonic_s", "sequence", "age_s", "fresh", "shape", "dtype",
                     "unit", "frame", "color_order", "invalid_value", "metadata"}


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def now(self):
        return self.t


def meta(**over):
    m = {"serial": "CHADB420053", "K": CK.tolist(), "color_distortion": dict(DIST), "K_note": "ok (test: factory)",
         "depth_K": DK.tolist(), "depth_K_note": "ok", "T_color_depth": T.tolist(), "T_color_depth_note": "factory",
         "depth_aligned_to": "depth"}
    m.update(over)
    return m


class Cam:
    def __init__(self, name="high", rgb=None, depth=None, t_rgb=99.95, t_depth=99.94, m=None, depth_error=None):
        self.name = name
        self._rgb = rgb if rgb is not None else np.full((480, 640, 3), 128, np.uint8)
        self._depth = depth if depth is not None else np.full((480, 640), 1000, np.uint16)
        self.t_rgb, self.t_depth = t_rgb, t_depth
        self._meta = meta() if m is None else m
        self._depth_error = depth_error

    def read(self):
        return Stamped(Image(self._rgb, self.name), t_capture=self.t_rgb, t_receive=self.t_rgb + 0.002, seq=7)

    def read_depth(self):
        if self._depth_error:
            raise self._depth_error
        return Stamped(DepthImage(self._depth, self.name), t_capture=self.t_depth, t_receive=self.t_depth + 0.002,
                       seq=3)

    def camera_meta(self):
        return dict(self._meta)


def build(cams, **kw):
    return CameraViewBuilder(cams, clock=Clock(), **kw).capture()


def test_views_and_descriptor_fields_match_observation_descriptor():
    vs = build({"high": Cam()})
    assert set(vs.views) == {"high/rgb", "high/rgb_rectified", "high/depth_raw", "high/depth_registered",
                             "high/depth_registered_rect"}
    rgb = vs.views["high/rgb"]
    f = rgb.descriptor_fields()
    assert set(f) == DESCRIPTOR_FIELDS
    assert f["shape"] == (480, 640, 3) and f["dtype"] == "uint8" and f["color_order"] == "RGB"
    assert f["frame"] == "cam_high_color_optical" and f["fresh"] and f["age_s"] == pytest.approx(0.05)
    assert f["t_receive_monotonic_s"] >= f["t_capture_monotonic_s"] and f["sequence"] == 7
    d = vs.views["high/depth_raw"].descriptor_fields()
    assert d["unit"] == "mm" and d["invalid_value"] == 0 and d["frame"] == "cam_high_depth_optical"
    assert d["metadata"]["grid"] == "depth_sensor" and d["metadata"]["depth_K"][0][0] == pytest.approx(DK[0, 0])


def test_registered_views_equal_depth_register_outputs():
    depth = np.zeros((480, 640), np.uint16)
    depth[100:300, 200:400] = 800
    depth[350:420, 50:600] = 1500
    vs = build({"high": Cam(depth=depth)})
    exp = register_depth_to_color(depth, DK, CK, T, (640, 480), color_dist=DIST, fill_holes=1)
    exp_r = register_depth_to_color(depth, DK, CK, T, (640, 480), color_dist=None, fill_holes=1)
    assert np.array_equal(vs.views["high/depth_registered"].array, exp)
    assert np.array_equal(vs.views["high/depth_registered_rect"].array, exp_r)
    reg = vs.views["high/depth_registered"]
    assert reg.frame == "cam_high_color_optical" and reg.metadata["grid"] == "color_raw"
    assert vs.views["high/depth_registered_rect"].metadata["distortion_coeffs"] == [0.0] * 5
    c = vs.capabilities
    assert c["observe.depth.registered_color.high"]["state"] == "AVAILABLE"
    assert c["observe.depth.registered_color"]["state"] == "AVAILABLE"           # 全局 id 取 cam_high
    assert c["observe.depth.registered_color"]["constraints"]["source_camera"] == "high"
    assert c["calibration.color_intrinsics"]["calibration"] == "VALID"
    assert c["calibration.color_intrinsics"]["constraints"]["source"] == "ok (test: factory)"
    assert c["calibration.color_intrinsics"]["constraints"]["calibration_quality"] == "factory"


def test_rectified_rgb_moves_distorted_dot_to_pinhole_location():
    # 一个 3D 点: 原始图里在"带畸变"位置, 去畸变图里应在针孔投影位置
    X = np.array([0.25, -0.18, 0.6])
    xn, yn = X[0] / X[2], X[1] / X[2]
    big = {"k1": -0.2, "k2": 0.05, "p1": 0.0, "p2": 0.0, "k3": 0.0}   # 放大畸变好测
    r2 = xn * xn + yn * yn
    rad = 1 + big["k1"] * r2 + big["k2"] * r2 * r2
    ud, vd = CK[0, 0] * xn * rad + CK[0, 2], CK[1, 1] * yn * rad + CK[1, 2]
    up, vp = CK[0, 0] * xn + CK[0, 2], CK[1, 1] * yn + CK[1, 2]
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[int(round(vd)) - 2:int(round(vd)) + 3, int(round(ud)) - 2:int(round(ud)) + 3] = 255
    vs = build({"high": Cam(rgb=rgb, m=meta(color_distortion=big))})
    rect = vs.views["high/rgb_rectified"].array[..., 0].astype(float)
    ys, xs = np.nonzero(rect > 100)
    assert abs(xs.mean() - up) < 1.0 and abs(ys.mean() - vp) < 1.0
    assert abs(up - ud) > 5          # 确实挪了


def test_stale_rgb_is_unavailable_and_blocks_registration():
    vs = build({"high": Cam(t_rgb=99.0, t_depth=99.0)})
    assert not vs.views["high/rgb"].fresh
    c = vs.capabilities
    assert c["observe.rgb.high"]["state"] == "UNAVAILABLE" and c["observe.rgb.high"]["reason_code"] == "STALE"
    assert c["observe.depth.registered_color.high"]["state"] == "UNAVAILABLE"
    assert "high/depth_registered" not in vs.views


def test_missing_color_k_is_explicit_and_never_approximated():
    vs = build({"high": Cam(m=meta(K=None, color_distortion=None))})
    c = vs.capabilities
    assert c["calibration.color_intrinsics.high"]["calibration"] == "MISSING"
    assert c["calibration.color_intrinsics.high"]["state"] == "UNAVAILABLE"
    reg = c["observe.depth.registered_color.high"]
    assert reg["state"] == "UNAVAILABLE" and "color K MISSING" in reg["detail"]
    assert "high/depth_registered" not in vs.views and "high/rgb_rectified" not in vs.views
    assert "high/depth_raw" in vs.views                     # 原始深度不依赖彩色 K, 照出


def test_invalid_extrinsic_rotation_is_invalid():
    bad = T.copy()
    bad[0, 0] = 2.0
    c = build({"high": Cam(m=meta(T_color_depth=bad.tolist()))}).capabilities
    assert c["calibration.T_color_depth.high"]["calibration"] == "INVALID"
    assert c["observe.depth.registered_color.high"]["state"] == "UNAVAILABLE"


def test_depth_rgb_pair_dt_limit():
    vs = build({"high": Cam(t_rgb=99.95, t_depth=99.80)}, max_pair_dt_s=0.1, max_depth_age_s=0.5)
    reg = vs.capabilities["observe.depth.registered_color.high"]
    assert reg["state"] == "UNAVAILABLE" and "capture dt" in reg["detail"]


def test_depth_read_failure_is_faulted_but_rgb_survives():
    vs = build({"high": Cam(depth_error=RuntimeError("no depth frame"))})
    assert vs.capabilities["observe.depth.raw.high"]["state"] == "FAULTED"
    assert vs.capabilities["observe.depth.raw"]["state"] == "FAULTED"
    assert "high/rgb" in vs.views and "high/depth_raw" in vs.errors


def test_already_aligned_depth_is_not_reregistered():
    vs = build({"high": Cam(m=meta(depth_aligned_to="color"))})
    reg = vs.capabilities["observe.depth.registered_color.high"]
    assert reg["state"] == "UNAVAILABLE" and "not applicable" in reg["detail"]
    assert vs.views["high/depth_raw"].frame == "cam_high_color_optical"


def test_wrist_only_builder_reports_no_global_depth_ids():
    vs = build({"wrist": Cam(name="wrist")})
    assert "observe.rgb.wrist" in vs.capabilities and "observe.depth.raw" not in vs.capabilities
    assert vs.views["wrist/rgb"].frame == "cam_wrist_color_optical"


def test_rgb_only_camera_without_depth_stream():
    cam = NS(name="wrist", _want_depth=False, read=Cam(name="wrist").read, camera_meta=lambda: None,
             read_depth=lambda: (_ for _ in ()).throw(AssertionError("must not read")))
    vs = build({"wrist": cam})
    ids = capability_ids_for("wrist")
    assert vs.capabilities[ids["depth_raw"]]["reason_code"] == "NOT_CONFIGURED"
    assert vs.capabilities[ids["color_K"]]["calibration"] == "MISSING"
    assert set(vs.views) == {"wrist/rgb"}


def _codex_rpent():
    """按文件路径加载 Codex 工作树里的 realstack.rpent（我只读，不改）；不在本机就返回 None。"""
    import importlib.util
    import sys
    from pathlib import Path
    pkg = Path("G:/VLA/new_machine/real_machine_wt_rpent/realstack/rpent")
    if not (pkg / "capabilities.py").exists():
        return None
    if "rpent_codex_views" not in sys.modules:
        spec = importlib.util.spec_from_file_location("rpent_codex_views", pkg / "__init__.py",
                                                      submodule_search_locations=[str(pkg)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["rpent_codex_views"] = mod
        spec.loader.exec_module(mod)
    from rpent_codex_views import capabilities  # noqa: PLC0415
    return capabilities


def _to_codex_status(caps_mod, rep):
    return caps_mod.CapabilityStatus(**{**rep, "state": caps_mod.CapabilityState(rep["state"]),
                                        "calibration": caps_mod.CalibrationState(rep["calibration"]),
                                        "health": caps_mod.HealthState(rep["health"])})


def test_capability_reports_resolve_with_codex_contracts():
    caps_mod = _codex_rpent()
    if caps_mod is None:
        pytest.skip("Codex worktree (realstack.rpent) not available")
    vs = build({"high": Cam(), "wrist": Cam(name="wrist")})
    declared = {cid: _to_codex_status(caps_mod, rep) for cid, rep in vs.capabilities.items()}
    contracts = caps_mod.nero_capability_contracts()
    known = {c.capability_id for c in contracts}
    assert set(declared) <= known, f"本层报了合约里没有的 id: {sorted(set(declared) - known)}"
    snap = caps_mod.CapabilityResolver(contracts).resolve(declared, revision=1, captured_at_monotonic_s=100.0)
    camera_ids = [i for c in ("high", "wrist") for i in capability_ids_for(c).values()]
    aliases = ["observe.depth.raw", "observe.depth.registered_color", "calibration.color_intrinsics",
               "calibration.depth_intrinsics", "calibration.T_color_depth"]
    for cid in camera_ids + aliases:
        st = snap.items[cid]
        assert st.state is caps_mod.CapabilityState.AVAILABLE, (cid, st.reason_code, st.detail, st.causes)
    # 依赖手眼 / FK / TCP 的必须明确不可用（D1：未标定不许近似）
    for cid in ("observe.point_base.high", "observe.point_base.wrist", "observe.tcp_pose"):
        assert snap.items[cid].state is caps_mod.CapabilityState.UNAVAILABLE, cid


def test_stale_depth_propagates_unavailable_through_codex_resolver():
    caps_mod = _codex_rpent()
    if caps_mod is None:
        pytest.skip("Codex worktree (realstack.rpent) not available")
    vs = build({"high": Cam(t_depth=99.0)})                       # 深度 1 s 前 -> 陈旧
    declared = {cid: _to_codex_status(caps_mod, rep) for cid, rep in vs.capabilities.items()}
    snap = caps_mod.CapabilityResolver(caps_mod.nero_capability_contracts()).resolve(
        declared, revision=1, captured_at_monotonic_s=100.0)
    for cid in ("observe.depth.raw.high", "observe.depth.registered_color.high", "observe.depth.registered_color"):
        assert snap.items[cid].state is caps_mod.CapabilityState.UNAVAILABLE, cid
    assert snap.items["observe.rgb.high"].state is caps_mod.CapabilityState.AVAILABLE


MEASURED_NOTE = "measured: DCW 640x480 <- 640x360 x0.755 (+77.8, +0.35 px), SIFT"


def test_measured_color_k_is_degraded_not_valid_d18():
    vs = build({"high": Cam(m=meta(K_note=MEASURED_NOTE))})
    c = vs.capabilities
    k = c["calibration.color_intrinsics.high"]
    assert k["state"] == "DEGRADED" and k["calibration"] == "UNVERIFIED" and k["health"] == "HEALTHY"
    assert k["reason_code"] == "COLOR_K_UNVERIFIED" and k["constraints"]["calibration_quality"] == "measured_unverified"
    reg = c["observe.depth.registered_color.high"]
    assert reg["state"] == "DEGRADED" and reg["reason_code"] == "COLOR_K_UNVERIFIED" and reg["calibration"] == "UNVERIFIED"
    assert "high/depth_registered_rect" in vs.views                         # 视图照出，只是能力降级
    assert vs.views["high/rgb_rectified"].metadata["K_quality"] == "measured_unverified"
    assert c["observe.rgb.high"]["state"] == "AVAILABLE"                    # VLA 用的原图不受影响


def test_measured_color_k_propagates_degraded_through_codex_resolver():
    caps_mod = _codex_rpent()
    if caps_mod is None:
        pytest.skip("Codex worktree (realstack.rpent) not available")
    vs = build({"high": Cam(m=meta(K_note=MEASURED_NOTE)), "wrist": Cam(name="wrist", m=meta(K_note=MEASURED_NOTE))})
    declared = {cid: _to_codex_status(caps_mod, rep) for cid, rep in vs.capabilities.items()}
    snap = caps_mod.CapabilityResolver(caps_mod.nero_capability_contracts()).resolve(
        declared, revision=1, captured_at_monotonic_s=100.0)
    D = caps_mod.CapabilityState.DEGRADED
    for cid in ("calibration.color_intrinsics.high", "observe.depth.registered_color.high",
                "observe.depth.registered_color.wrist", "observe.depth.registered_color", "calibration.color_intrinsics"):
        assert snap.items[cid].state is D, (cid, snap.items[cid].state, snap.items[cid].reason_code)
    assert snap.items["observe.point_base.high"].state is caps_mod.CapabilityState.UNAVAILABLE
    assert snap.items["policy.vla_joint"].state is not D                     # 不依赖彩色 K
    with pytest.raises(Exception):
        snap.require("observe.depth.registered_color.high")                  # 默认不接受 DEGRADED
    assert snap.require("observe.depth.registered_color.high", allow_degraded=True).state is D



@pytest.mark.parametrize("note,quality", [
    ("ok", "factory"), ("按 0.5 缩放自 1280x720", "factory"), ("ok (test: factory)", "factory"),
    ("measured: SIFT", "measured_unverified"), ("Measured mapping", "measured_unverified"),
    ("", "unknown_unverified"), (None, "unknown_unverified"), ("hand-typed K from a blog", "unknown_unverified"),
    ("okay-ish", "unknown_unverified"),
])
def test_color_k_quality_whitelist(note, quality):
    from realstack.hw.cameras.rpent_views import color_k_quality
    assert color_k_quality(note) == quality


def test_unknown_k_source_is_unverified_not_factory():
    vs = build({"high": Cam(m=meta(K_note="hand-typed K"))})
    k = vs.capabilities["calibration.color_intrinsics.high"]
    assert k["calibration"] == "UNVERIFIED" and k["state"] == "DEGRADED"
    assert k["constraints"]["calibration_quality"] == "unknown_unverified"

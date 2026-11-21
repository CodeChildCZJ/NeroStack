"""realstack/perception/rpent_upstream_views.py —— CameraViewSet -> 上游 RPent YAM obs["views"][cam]（无硬件）。"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from realstack.perception import rpent_upstream_views as UV
from realstack.hw.cameras.rpent_views import CameraViewBuilder
from realstack.perception import handeye as HE
from realstack.tests.test_rpent_views import CK, Cam, Clock

# 上游 robots/yam/cameras.py:_camera_meta 的键 + rlinf_env.py:1085-1089 补的三个 + geometry.py 的 cam2world_source
UPSTREAM_KEYS = {"name", "serial", "intrinsic_K", "distortion_model", "distortion_coeffs", "cam2world_cv", "width",
                 "height", "timestamps", "world_frame", "sync_mode", "cam2world_source", "frame_age_s",
                 "projection_valid", "projection_limitation"}
TS_KEYS = {"host_before_time_s", "host_after_time_s", "host_before_monotonic_s", "host_after_monotonic_s",
           "color_sensor_timestamp_ms", "depth_sensor_timestamp_ms"}

T_BASE_CAM = np.array([[0.0, -0.6, 0.8, 0.10], [-1.0, 0.0, 0.0, 0.02], [0.0, -0.8, -0.6, 0.75], [0, 0, 0, 1.0]])
T_FLANGE_CAM = np.array([[1.0, 0, 0, 0.0], [0, 1.0, 0, -0.06], [0, 0, 1.0, 0.04], [0, 0, 0, 1.0]])
T_BASE_FLANGE = np.array([[1.0, 0, 0, 0.40], [0, -1.0, 0, 0.0], [0, 0, -1.0, 0.30], [0, 0, 0, 1.0]])


FS = {"kind": "solver_fk", "solver_id": "ikrt-nero-test", "profile_hash": "p0"}     # 法兰位姿来源（#32 P1-3）


def artifact(kind, M, *, status="validated", serial="CHADB420053", flange_source=FS):
    k = HE.KINDS[kind]
    payload = {"schema": k["schema"], "kind": kind, "unit": "m", "from_frame": k["from_frame"],
               "to_frame": k["to_frame"], "matrix": np.asarray(M).tolist(), "status": status}
    if flange_source is not None:
        payload["flange_source"] = dict(flange_source)
    return HE.make_artifact(kind, payload, source="test", sensor_serial=serial,
                            uncertainty={"translation_m": 0.002, "rotation_deg": 0.2})


def capture(cams, now=100.0, **kw):
    return CameraViewBuilder(cams, clock=Clock(now), **kw).capture()


def test_high_view_matches_upstream_schema_and_projects():
    depth = np.zeros((480, 640), np.uint16)
    depth[200:280, 280:360] = 900
    vs = capture({"high": Cam(depth=depth)})
    c2w = UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM), sensor_serial="CHADB420053", flange_source=FS)
    assert c2w.ok and c2w.source.startswith("static_high_extrinsics:T_base_cam_high-")
    v = UV.upstream_view(vs, "high", c2w, now_monotonic_s=100.0)
    m = v["camera_meta"]
    assert set(m) >= UPSTREAM_KEYS and set(m["timestamps"]) >= TS_KEYS
    assert m["name"] == "cam_high" and m["serial"] == "CHADB420053" and m["world_frame"] == "nero_base"
    assert m["distortion_model"] == "none" and m["distortion_coeffs"] == [0.0] * 5
    assert np.allclose(m["intrinsic_K"], CK) and (m["width"], m["height"]) == (640, 480)
    assert np.allclose(m["cam2world_cv"], T_BASE_CAM)
    assert m["projection_valid"] is True and m["projection_limitation"] is None
    assert np.array_equal(v["rgb"], vs.views["high/rgb_rectified"].array)
    d = v["depth"]
    assert d.dtype == np.float32 and d.shape == (480, 640)
    reg = vs.views["high/depth_registered_rect"].array
    assert np.isnan(d[reg == 0]).all() and np.allclose(d[reg > 0], reg[reg > 0] / 1000.0)
    # 时间戳: before = min(t_capture) - 余量, after = max(t_capture); 年龄按 after 算
    ts = m["timestamps"]
    assert ts["host_after_monotonic_s"] == pytest.approx(99.95)
    assert ts["host_before_monotonic_s"] == pytest.approx(99.94 - 0.1)
    assert m["frame_age_s"] == pytest.approx(0.05)


def _upstream_projection():
    root = os.environ.get("NERO_UPSTREAM_RPENT_ROOT")
    if not root:
        return None
    p = Path(root).expanduser() / "robots/yam/projection.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("yam_projection_upstream", p)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:  # noqa: BLE001 — 上游依赖缺就跳过
        return None
    return mod


def test_upstream_world_from_depth_accepts_our_view():
    proj = _upstream_projection()
    if proj is None:
        pytest.skip("upstream RPent checkout not available")
    depth = np.zeros((480, 640), np.uint16)
    depth[230:250, 310:330] = 1200
    vs = capture({"high": Cam(depth=depth)})
    v = UV.upstream_view(vs, "high", UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM),
                                                        sensor_serial="CHADB420053", flange_source=FS), now_monotonic_s=100.0)
    world = proj.world_from_depth(v["depth"], v["camera_meta"])
    r, c = 240, 320
    z = float(v["depth"][r, c])
    p_cam = np.array([(c - CK[0, 2]) / CK[0, 0] * z, (r - CK[1, 2]) / CK[1, 1] * z, z, 1.0])
    assert np.allclose(world[r, c], (T_BASE_CAM @ p_cam)[:3], atol=1e-4)
    assert np.isnan(world[0, 0]).all()


@pytest.mark.parametrize("art,why", [(None, "artifact missing"),
                                     ("candidate", "not 'validated'"),
                                     ("wrong_serial", "serial")])
def test_high_without_validated_handeye_is_loudly_unavailable(art, why):
    a = {None: None,
         "candidate": artifact("T_base_cam_high", T_BASE_CAM, status="candidate_requires_independent_validation"),
         "wrong_serial": artifact("T_base_cam_high", T_BASE_CAM, serial="OTHER")}[art]
    c2w = UV.cam2world_static(a, sensor_serial="CHADB420053", flange_source=FS)
    assert not c2w.ok and c2w.source.startswith("unavailable_")
    v = UV.upstream_view(capture({"high": Cam()}), "high", c2w, now_monotonic_s=100.0)
    m = v["camera_meta"]
    assert np.isnan(m["cam2world_cv"]).all() and m["projection_valid"] is False
    assert m["projection_limitation"].startswith("missing_or_invalid_high_handeye") and why in m["projection_limitation"]


def test_stale_frame_invalidates_projection():
    vs = capture({"high": Cam()})
    v = UV.upstream_view(vs, "high", UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM),
                                                        sensor_serial="CHADB420053", flange_source=FS),
                         now_monotonic_s=102.0, camera_timeout_s=1.0)
    assert v["camera_meta"]["projection_valid"] is False and "stale" in v["camera_meta"]["projection_limitation"]


def test_missing_registered_depth_gives_nan_depth_and_reason():
    vs = capture({"high": Cam(t_depth=99.0)}, max_depth_age_s=5.0)          # 深度与彩色差 0.95 s > 0.3 s
    v = UV.upstream_view(vs, "high", UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM),
                                                        sensor_serial="CHADB420053", flange_source=FS), now_monotonic_s=100.0)
    assert np.isnan(v["depth"]).all() and v["depth"].shape == (480, 640)
    m = v["camera_meta"]
    assert m["projection_valid"] is False and m["projection_limitation"].startswith("registered depth unavailable")


def wrist_cam():
    return Cam(name="wrist", m={**Cam()._meta, "serial": "CH2SA33006E"})


def wrist_c2w(T_base_flange=T_BASE_FLANGE, art="ok"):
    a = None if art is None else artifact("T_ee_cam_wrist", T_FLANGE_CAM, serial="CH2SA33006E")
    return UV.cam2world_wrist(a, T_base_flange, sensor_serial="CH2SA33006E", flange_source=FS)


def test_wrist_valid_only_when_bracketed_and_static():
    vs = capture({"wrist": wrist_cam()})                         # rgb 99.95, depth 99.94, 余量 0.1 -> [99.84, 99.95]
    ok_b = UV.QposBracket(before_host_after_monotonic_s=99.80, after_host_before_monotonic_s=99.96,
                          delta_linf_rad=2e-4)
    v = UV.upstream_view(vs, "wrist", wrist_c2w(), now_monotonic_s=100.0, qpos_bracket=ok_b)
    m = v["camera_meta"]
    assert m["name"] == "cam_wrist" and m["projection_valid"] is True, m["projection_limitation"]
    assert np.allclose(m["cam2world_cv"], T_BASE_FLANGE @ T_FLANGE_CAM)
    assert m["cam2world_source"].startswith("dynamic_fk_qpos:T_ee_cam_wrist-")
    cases = {
        "no bracket": (None, "no qpos bracket"),
        "late qpos read": (UV.QposBracket(99.90, 99.96, 2e-4), "not bracketed"),
        "moving": (UV.QposBracket(99.80, 99.96, 5e-3), "joints moved"),
    }
    for name, (b, why) in cases.items():
        m = UV.upstream_view(vs, "wrist", wrist_c2w(), now_monotonic_s=100.0, qpos_bracket=b)["camera_meta"]
        assert m["projection_valid"] is False and why in m["projection_limitation"], name


def test_wrist_missing_handeye_or_fk_uses_upstream_prefix():
    vs = capture({"wrist": wrist_cam()})
    b = UV.QposBracket(99.80, 99.96, 0.0)
    m = UV.upstream_view(vs, "wrist", wrist_c2w(art=None), now_monotonic_s=100.0, qpos_bracket=b)["camera_meta"]
    assert m["projection_limitation"].startswith("missing_or_invalid_wrist_handeye")   # 上游等待循环按此子串提前退出
    assert m["cam2world_source"] == "unavailable_missing_wrist_handeye" and np.isnan(m["cam2world_cv"]).all()
    m = UV.upstream_view(vs, "wrist", wrist_c2w(T_base_flange=None), now_monotonic_s=100.0,
                         qpos_bracket=b)["camera_meta"]
    assert m["projection_limitation"].startswith("missing_or_invalid_wrist_fk") and m["projection_valid"] is False


class AdvancingCam(Cam):
    """每次 read 时 t_capture = 当前假时钟 - 0.01（模拟持续出帧）。"""

    def __init__(self, clock, **kw):
        super().__init__(**kw)
        self.clock = clock

    def read(self):
        self.t_rgb = self.clock.t - 0.01
        return super().read()

    def read_depth(self):
        self.t_depth = self.clock.t - 0.012
        return super().read_depth()


def test_builder_waits_for_frames_after_not_before():
    clk = Clock(100.0)

    def sleep(s):
        clk.t += s

    b = CameraViewBuilder({"wrist": AdvancingCam(clk, name="wrist")}, clock=clk, sleep=sleep)
    vs = b.capture(not_before_monotonic_s=100.05, wait_timeout_s=1.0)
    rgb_t = vs.views["wrist/rgb"].t_capture_monotonic_s
    d_t = vs.views["wrist/depth_raw"].t_capture_monotonic_s
    assert rgb_t - b.capture_latency_margin_s >= 100.05 and d_t - b.capture_latency_margin_s >= 100.05
    assert vs.captured_at_monotonic_s >= rgb_t


def test_builder_not_before_timeout_returns_latest_and_bracket_fails():
    clk = Clock(100.0)

    def sleep(s):
        clk.t += s

    cam = Cam(name="wrist", t_rgb=99.95, t_depth=99.94)                     # 不出新帧（未陈旧，但早于 not_before）
    b = CameraViewBuilder({"wrist": cam}, clock=clk, sleep=sleep, max_rgb_age_s=5, max_depth_age_s=5)
    vs = b.capture(not_before_monotonic_s=100.0, wait_timeout_s=0.2)
    assert vs.views["wrist/rgb"].t_capture_monotonic_s == 99.95
    assert 100.2 <= clk.t < 100.3                                            # 等到超时就停
    m = UV.upstream_view(vs, "wrist", wrist_c2w(), now_monotonic_s=clk.t,
                         qpos_bracket=UV.QposBracket(100.0, clk.t, 0.0))["camera_meta"]
    assert m["projection_valid"] is False and "not bracketed" in m["projection_limitation"]


def test_camera_obs_part_frames_raw_views_rectified():
    vs = capture({"high": Cam(), "wrist": wrist_cam()})
    c2w = {"high": UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM), sensor_serial="CHADB420053", flange_source=FS),
           "wrist": wrist_c2w()}
    frames, views = UV.camera_obs_part(vs, c2w, now_monotonic_s=100.0,
                                       qpos_bracket=UV.QposBracket(99.80, 99.96, 0.0))
    assert set(frames) == set(views) == {"cam_high", "cam_wrist"}
    assert frames["cam_high"] is vs.views["high/rgb"].array                     # 原始图给 VLA（D12）
    assert np.array_equal(views["cam_high"]["rgb"], vs.views["high/rgb_rectified"].array)
    assert views["cam_high"]["camera_meta"]["projection_valid"] and views["cam_wrist"]["camera_meta"]["projection_valid"]
    with pytest.raises(ValueError, match="no cam2world"):
        UV.camera_obs_part(vs, {"high": c2w["high"]}, now_monotonic_s=100.0)



def test_measured_color_k_blocks_projection_even_with_validated_handeye_d18():
    from realstack.tests.test_rpent_views import MEASURED_NOTE, meta
    vs = capture({"high": Cam(m=meta(K_note=MEASURED_NOTE))})
    c2w = UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM), sensor_serial="CHADB420053", flange_source=FS)
    assert c2w.ok
    m = UV.upstream_view(vs, "high", c2w, now_monotonic_s=100.0)["camera_meta"]
    assert m["projection_valid"] is False and m["K_quality"] == "measured_unverified"
    assert m["projection_limitation"].startswith("color intrinsics unverified")



def test_unknown_k_source_blocks_projection():
    from realstack.tests.test_rpent_views import meta
    vs = capture({"high": Cam(m=meta(K_note=""))})
    c2w = UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM), sensor_serial="CHADB420053", flange_source=FS)
    m = UV.upstream_view(vs, "high", c2w, now_monotonic_s=100.0)["camera_meta"]
    assert m["projection_valid"] is False and "unknown_unverified" in m["projection_limitation"]


# ---------------------------------------------------------------- Codex OFFLINE-R2 对 45a777e 的评审 #2 / #4
def test_rgb_fresh_but_depth_stale_is_not_fresh():
    """RGB 新、深度旧：不能只看 max(t_capture)。每路分别判年龄。"""
    vs = capture({"high": Cam(t_rgb=99.95, t_depth=99.72)})          # builder 时刻两路都在门限内
    assert "high/depth_registered_rect" in vs.views
    a = artifact("T_base_cam_high", T_BASE_CAM)
    v = UV.upstream_view(vs, "high", UV.cam2world_static(a, sensor_serial="CHADB420053", flange_source=FS), now_monotonic_s=100.0,
                         camera_timeout_s=0.2)
    m = v["camera_meta"]
    assert m["frame_age_s"] == pytest.approx(0.05)                   # 上游语义不变：按 host_after 算
    assert m["rgb_age_s"] == pytest.approx(0.05) and m["depth_age_s"] == pytest.approx(0.28)
    assert m["camera_geometry_valid"] is False and "depth" in m["camera_geometry_limitation"]
    assert m["projection_valid"] is False
    assert m["projection_limitation"].startswith("cached RGBD frame is stale or lacks host timestamp")


@pytest.mark.parametrize("now", [99.0, float("nan")])
def test_future_or_nan_capture_age_is_rejected(now):
    vs = capture({"high": Cam()})
    v = UV.upstream_view(vs, "high", UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM),
                                                         sensor_serial="CHADB420053", flange_source=FS), now_monotonic_s=now)
    m = v["camera_meta"]
    assert m["camera_geometry_valid"] is False and m["projection_valid"] is False


def test_camera_geometry_valid_without_handeye():
    """没有手眼时只挡基座系，相机系几何照样有效。"""
    v = UV.upstream_view(capture({"high": Cam()}), "high", UV.cam2world_static(None, sensor_serial="CHADB420053", flange_source=FS),
                         now_monotonic_s=100.0)
    m = v["camera_meta"]
    assert m["camera_geometry_valid"] is True and m["camera_geometry_limitation"] is None
    assert m["projection_valid"] is False


@pytest.mark.parametrize("bad", ["scaled", "reflection", "not_homogeneous"])
def test_non_se3_handeye_matrix_is_invalid(bad):
    M = T_BASE_CAM.copy()
    if bad == "scaled":
        M[:3, :3] *= 1.01
    elif bad == "reflection":
        M[:3, 0] *= -1.0
    else:
        M[3] = [0.0, 0.0, 0.1, 1.0]
    c2w = UV.cam2world_static(artifact("T_base_cam_high", M), sensor_serial="CHADB420053", flange_source=FS)
    assert not c2w.ok and c2w.error.startswith("missing_or_invalid_high_handeye") and "SE(3)" in c2w.error
    bad_fk = M.copy()
    w = UV.cam2world_wrist(artifact("T_ee_cam_wrist", T_FLANGE_CAM), bad_fk, sensor_serial="CHADB420053", flange_source=FS)
    assert not w.ok and w.error.startswith("missing_or_invalid_wrist_fk")


def test_camera_timeout_must_be_positive_finite():
    vs = capture({"high": Cam()})
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="camera_timeout_s"):
            UV.upstream_view(vs, "high", UV.cam2world_static(None, sensor_serial="x", flange_source=FS), now_monotonic_s=100.0,
                             camera_timeout_s=bad)


@pytest.mark.parametrize("runtime,art_fs,why", [
    ({**FS, "profile_hash": "p1"}, FS, "flange_source mismatch"),
    (None, FS, "runtime flange_source missing"),
    (FS, None, "artifact flange_source missing"),
])
def test_cam2world_requires_matching_flange_source(runtime, art_fs, why):
    hi = UV.cam2world_static(artifact("T_base_cam_high", T_BASE_CAM, flange_source=art_fs),
                             sensor_serial="CHADB420053", flange_source=runtime)
    assert not hi.ok and why in hi.error and hi.error.startswith("missing_or_invalid_high_handeye")
    wr = UV.cam2world_wrist(artifact("T_ee_cam_wrist", T_FLANGE_CAM, serial="CH2SA33006E", flange_source=art_fs),
                            T_BASE_FLANGE, sensor_serial="CH2SA33006E", flange_source=runtime)
    assert not wr.ok and why in wr.error and wr.error.startswith("missing_or_invalid_wrist_handeye")


def _ivs(*rows):
    return [{"seq_first": i, "seq_last": i, "q": [q] * 7, "t_first": a, "t_last": b, "chain": c}
            for i, (q, a, b, c) in enumerate(rows)]


def test_bracket_from_q_history_single_interval_and_after_margin():
    ivs = _ivs((0.10, 99.70, 100.10, 1))
    b, q, why = UV.qpos_bracket_from_history(ivs, 99.84, 99.95, arm_delay_max_s=0.05)
    assert why is None and np.allclose(q, 0.10) and b.delta_linf_rad == 0.0
    assert b.before_host_after_monotonic_s == 99.70 and abs(b.after_host_before_monotonic_s - 100.05) < 1e-12
    # 后侧余量不够：t_last 只比 host_after 晚 0.03 s，但臂延迟上限 0.05 s
    b, q, why = UV.qpos_bracket_from_history(_ivs((0.10, 99.70, 99.98, 1)), 99.84, 99.95, arm_delay_max_s=0.05)
    assert b is None and q is None and "host_after + arm_delay_max_s" in why
    with pytest.raises(ValueError):
        UV.qpos_bracket_from_history(ivs, 99.84, 99.95, arm_delay_max_s=float("nan"))


def test_bracket_bridges_lsb_jitter_only_within_one_chain():
    lsb = 1.7e-5
    same = _ivs((0.10, 99.70, 99.88, 4), (0.10 + lsb, 99.91, 100.10, 4))
    b, q, why = UV.qpos_bracket_from_history(same, 99.84, 99.95, arm_delay_max_s=0.05)
    assert why is None and abs(b.delta_linf_rad - lsb) < 1e-12 and np.allclose(q, 0.10)
    broken = _ivs((0.10, 99.70, 99.88, 4), (0.10, 99.91, 100.10, 5))
    b, q, why = UV.qpos_bracket_from_history(broken, 99.84, 99.95, arm_delay_max_s=0.05)
    assert b is None and "chain broke" in why
    late = _ivs((0.10, 99.90, 100.10, 1))
    assert "starts after the frame" in UV.qpos_bracket_from_history(late, 99.84, 99.95, arm_delay_max_s=0.0)[2]
    assert "empty" in UV.qpos_bracket_from_history([], 99.84, 99.95, arm_delay_max_s=0.0)[2]


def test_bracket_from_history_feeds_upstream_view_moving_is_rejected():
    vs = capture({"wrist": wrist_cam()})                         # rgb 99.95, depth 99.94, 余量 0.1 -> [99.84, 99.95]
    still = _ivs((0.10, 99.70, 100.10, 2))
    b, q, _ = UV.qpos_bracket_from_history(still, 99.84, 99.95, arm_delay_max_s=0.05)
    m = UV.upstream_view(vs, "wrist", wrist_c2w(), now_monotonic_s=100.0, qpos_bracket=b)["camera_meta"]
    assert m["projection_valid"] is True, m["projection_limitation"]
    moving = _ivs((0.10, 99.70, 99.88, 2), (0.105, 99.91, 100.10, 2))   # 同一条链但动了 5 mrad
    b, q, _ = UV.qpos_bracket_from_history(moving, 99.84, 99.95, arm_delay_max_s=0.05)
    m = UV.upstream_view(vs, "wrist", wrist_c2w(), now_monotonic_s=100.0, qpos_bracket=b)["camera_meta"]
    assert m["projection_valid"] is False and "joints moved" in m["projection_limitation"]


def test_capture_interval_matches_upstream_view_timestamps():
    vs = capture({"wrist": wrist_cam(), "high": Cam()})
    for cam in ("wrist", "high"):
        hb, ha = UV.capture_interval(vs, cam)
        ts = UV.upstream_view(vs, cam, wrist_c2w(), now_monotonic_s=100.0)["camera_meta"]["timestamps"]
        assert (hb, ha) == (ts["host_before_monotonic_s"], ts["host_after_monotonic_s"])

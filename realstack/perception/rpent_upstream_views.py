"""把 CameraViewSet 转成上游 RPent（RLinf/RPent@b96cbc1）YAM 格式的观测视图 obs["views"][cam]。

new-machine-6a 负责；决策见 docs/rpent_coordination/decisions.md 的 D12 和 D25。

输出 {"rgb", "depth", "camera_meta"}。字段和语义逐条照上游：
  - camera_meta 的键：robots/yam/cameras.py:_camera_meta（:293-345）。
  - cam2world_source：robots/yam/geometry.py:camera_meta_for_qpos（:857-886）。
  - frame_age_s / projection_valid / projection_limitation：robots/yam/rlinf_env.py:_capture_observation_once_locked（:1015-1089）。
  - 消费方：robots/yam/projection.py:world_from_depth（:78-120）。它要求 cam2world_cv 是有限的 4x4，
    且 projection_valid 不能为 False；distortion_model 为 "none" 且系数全 0 时走纯针孔，不需要 pyrealsense2。

与上游的差别（D12）：
  - rgb 用去畸变后的图（<cam>/rgb_rectified），depth 用对齐到去畸变网格的深度（<cam>/depth_registered_rect，
    转成 float32 米，无效记 NaN），所以 intrinsic_K = K_rect，畸变为 0。
    原始 rgb（给 VLA）由组合根放进 obs["frames"]，不在这里。
  - 时间戳是 realstack MonotonicClock（perf_counter）。上游只在 env 侧比较这些时间戳，Agent 侧只看
    projection_valid / cam2world_cv，所以 WSL 里的 Agent 不会拿它和自己的时钟比较。

cam2world 只认 status == "validated" 的标定产物（D23/D24），并且产物记录的法兰位姿来源（flange_source：求解器 FK
加 profile_hash，或固件 FK）必须和运行时传入的来源一致（#32 P1-3），否则同样不可用。缺失、校验失败或只是 candidate 时，cam2world_cv 全 NaN，
projection_valid=False，projection_limitation 以 "missing_or_invalid_<cam>_handeye" 开头
（上游 rlinf_env.py:1201 的等待循环按这个子串判断是配置错误、提前退出）。不做任何近似，也不用单位阵兜底。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from realstack.hw.cameras.rpent_views import SPEC_NAME, TIME_BASE, CameraViewSet
from realstack.hw.cameras.intrinsics_calib import k_quality_problem
from realstack.perception.geometry_checks import age_problem, check_positive_finite, pinhole_k_problem, se3_problem
from realstack.perception.handeye import flange_source_mismatch, verify_artifact

__all__ = ["WORLD_FRAME", "SYNC_MODE", "STATIC_CAMERAS", "Cam2World", "QposBracket", "cam2world_static",
           "cam2world_wrist", "upstream_view", "depth_mm_to_m", "camera_obs_part", "qpos_bracket_from_history",
           "capture_interval"]

WORLD_FRAME = "nero_base"
SYNC_MODE = "realstack_cam_service_hold_last_rgbd"
STATIC_CAMERAS = frozenset({"high"})       # 固定在场景里的相机；其余一律按装在臂上处理（要 qpos 夹住且静止，偏保守）
_NAN44 = np.full((4, 4), np.nan, dtype=np.float64)


@dataclass(frozen=True)
class Cam2World:
    """T_world_cam（OpenCV 光学系，world = nero_base）。matrix 为 None 时 error 写明原因。"""
    matrix: np.ndarray | None
    source: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.matrix is not None and self.error is None


@dataclass(frozen=True)
class QposBracket:
    """同一次观测前后两次读 qpos 的时刻与差值（对应上游 timestamps_before / timestamps_after / qpos_delta）。"""
    before_host_after_monotonic_s: float     # 第一次读 qpos 结束的时刻
    after_host_before_monotonic_s: float     # 第二次读 qpos 开始的时刻
    delta_linf_rad: float                    # 两次读数的关节差，取无穷范数


def _iv(x, key):
    return x[key] if isinstance(x, Mapping) else getattr(x, key)


def qpos_bracket_from_history(intervals, host_before: float, host_after: float, *,
                              arm_delay_max_s: float) -> tuple[QposBracket | None, np.ndarray | None, str | None]:
    """用 a7 get_robot_state 的 q_history 区间（seq_first, seq_last, q, t_first, t_last, chain；r7）构造腕部夹住判定。
    -> (QposBracket, 用于 FK 的 q, None)，或 (None, None, 原因)。

    规则（to_codex #33 / #39）：
      - 区间时刻是 SDK 解析时刻，比物理采集晚 d（0 <= d <= arm_delay_max_s）。所以前侧只需 t_first <= host_before；
        后侧要求 t_last >= host_after + arm_delay_max_s。arm_delay_max_s 没测过，必须显式传（不设默认值）。
      - 只能用一个区间，或**同一条 chain** 上相邻的若干区间（chain 内首尾相接、没断过流）；chain 不同一律不桥接。
      - delta_linf_rad = 所用区间的 q 相对第一个区间的最大偏差（编码器 ±1 LSB 抖动会把静止切成几段），
        是否足够静止由 upstream_view 按 qpos_static_tolerance_rad 判定。
      - 返回的 q 是覆盖 host_before 的那个区间的 q（区间内读数逐元素相同）；FK 必须用它，不能用"现在"的 q。"""
    d = float(arm_delay_max_s)
    hb, ha = float(host_before), float(host_after)
    if not (np.isfinite(d) and d >= 0):
        raise ValueError(f"arm_delay_max_s must be finite and >= 0, got {arm_delay_max_s!r}")
    if not (np.isfinite(hb) and np.isfinite(ha) and hb <= ha):
        raise ValueError(f"need finite host_before <= host_after, got {host_before!r}, {host_after!r}")
    ivs = list(intervals or [])
    if not ivs:
        return None, None, "q_history empty (rx_freshness off or no proven samples yet)"
    starts = [i for i, x in enumerate(ivs) if float(_iv(x, "t_first")) <= hb]
    if not starts:
        return None, None, f"q_history starts after the frame (earliest t_first {float(_iv(ivs[0], 't_first')):.4f} > {hb:.4f})"
    i = starts[-1]
    chain = _iv(ivs[i], "chain")
    need = ha + d
    for j in range(i, len(ivs)):
        if _iv(ivs[j], "chain") != chain:
            return None, None, (f"q_history chain broke between the frame and t >= {need:.4f} "
                                f"(chain {chain} -> {_iv(ivs[j], 'chain')})")
        if float(_iv(ivs[j], "t_last")) >= need:
            q0 = np.asarray(_iv(ivs[i], "q"), dtype=np.float64)
            dq = max(float(np.max(np.abs(np.asarray(_iv(ivs[k], "q"), dtype=np.float64) - q0)))
                     for k in range(i, j + 1))
            return (QposBracket(before_host_after_monotonic_s=float(_iv(ivs[i], "t_first")),
                                after_host_before_monotonic_s=float(_iv(ivs[j], "t_last")) - d,
                                delta_linf_rad=dq), q0, None)
    return None, None, (f"no proven joint reading at/after host_after + arm_delay_max_s ({need:.4f}); "
                        f"latest t_last {float(_iv(ivs[-1], 't_last')):.4f}")


def _checked_matrix(art: Mapping[str, Any] | None, kind: str, sensor_serial: str | None,
                    prefix: str, flange_source: Mapping[str, Any] | None) -> tuple[np.ndarray | None, str | None]:
    if art is None:
        return None, f"{prefix}: {kind} artifact missing"
    try:
        verify_artifact(art, kind=kind, sensor_serial=sensor_serial, require_validated=True)
        if art.get("sensor_serial") is None or sensor_serial is None:
            raise ValueError("sensor serial not recorded / not supplied")
        if art["sensor_serial"] != sensor_serial:
            raise ValueError("sensor serial mismatch")
        M = np.asarray(art["payload"]["matrix"], dtype=np.float64)
        bad = se3_problem(M)
        if bad:
            raise ValueError(f"matrix {bad}")
        bad = flange_source_mismatch(art["payload"].get("flange_source"), flange_source)
        if bad:
            raise ValueError(bad)
    except (ValueError, KeyError, TypeError) as e:
        return None, f"{prefix}: {kind} {e}"
    return M, None


def cam2world_static(artifact: Mapping[str, Any] | None, *, sensor_serial: str | None,
                     flange_source: Mapping[str, Any] | None = None) -> Cam2World:
    """cam_high（eye-to-hand）：cam2world = T_base_cam_high，必须是 validated 产物，序列号和法兰位姿来源都对得上。
    flange_source：运行时的法兰位姿来源（a7 get_robot_state 的 flange_source）；不传就不可用。"""
    M, err = _checked_matrix(artifact, "T_base_cam_high", sensor_serial, "missing_or_invalid_high_handeye",
                             flange_source)
    if err:
        src = "unavailable_missing_high_handeye" if artifact is None else "unavailable_invalid_high_handeye"
        return Cam2World(None, src, err)
    return Cam2World(M, f"static_high_extrinsics:{artifact['artifact_id']}")


def cam2world_wrist(artifact: Mapping[str, Any] | None, T_base_flange: np.ndarray | None, *,
                    sensor_serial: str | None, flange_source: Mapping[str, Any] | None = None) -> Cam2World:
    """cam_wrist（eye-in-hand）：cam2world = T_base_flange(qpos) @ T_flange_cam。
    T_base_flange 由机械臂侧按本次观测夹住的 qpos 用 flange_source 指明的模型算 FK 给出；FK 不可用时传 None。
    flange_source 必须和产物记录的来源一致。"""
    M, err = _checked_matrix(artifact, "T_ee_cam_wrist", sensor_serial, "missing_or_invalid_wrist_handeye",
                             flange_source)
    if err:
        src = "unavailable_missing_wrist_handeye" if artifact is None else "unavailable_invalid_wrist_handeye"
        return Cam2World(None, src, err)
    if T_base_flange is None:
        return Cam2World(None, "unavailable_missing_wrist_fk", "missing_or_invalid_wrist_fk: flange pose unavailable")
    F = np.asarray(T_base_flange, dtype=np.float64)
    bad = se3_problem(F)
    if bad:
        return Cam2World(None, "unavailable_invalid_wrist_fk", f"missing_or_invalid_wrist_fk: T_base_flange {bad}")
    return Cam2World(F @ M, f"dynamic_fk_qpos:{artifact['artifact_id']}")


def depth_mm_to_m(depth_mm: np.ndarray) -> np.ndarray:
    """uint16 mm（0 = 无效） -> float32 米（无效 = NaN）。"""
    d = np.asarray(depth_mm).astype(np.float32)
    d *= np.float32(0.001)
    d[np.asarray(depth_mm) == 0] = np.nan
    return d


def capture_interval(vs: CameraViewSet, cam: str) -> tuple[float, float]:
    """这一路相机本次观测的主机采集区间 (host_before, host_after)，与 upstream_view 的判定完全一致：
    host_before = min(RGB, 深度原始帧的 t_capture) - capture_latency_margin_s，host_after = max(...)。
    腕部夹住判定（qpos_bracket_from_history）用它。没有 RGB 视图时抛 ValueError。"""
    rgb_v = vs.views.get(f"{cam}/rgb_rectified") or vs.views.get(f"{cam}/rgb")
    if rgb_v is None:
        raise ValueError(f"camera {cam!r} has no rgb view in this capture: {vs.errors.get(f'{cam}/rgb')}")
    margin = float(dict(rgb_v.metadata).get("capture_latency_margin_s", 0.0))
    t_caps = [rgb_v.t_capture_monotonic_s]
    if vs.views.get(f"{cam}/depth_registered_rect") is not None:
        raw_d = vs.views.get(f"{cam}/depth_raw")
        t_caps.append((raw_d or vs.views[f"{cam}/depth_registered_rect"]).t_capture_monotonic_s)
    return float(min(t_caps) - margin), float(max(t_caps))


def upstream_view(vs: CameraViewSet, cam: str, cam2world: Cam2World, *, now_monotonic_s: float,
                  camera_timeout_s: float = 1.0, qpos_bracket: QposBracket | None = None,
                  qpos_static_tolerance_rad: float = 1e-3, wall_now_s: float | None = None) -> dict[str, Any]:
    """-> {"rgb": uint8 HxWx3, "depth": float32 HxW 米, "camera_meta": dict}。
    camera_timeout_s 和 qpos_static_tolerance_rad 的默认值同上游（camera_frame_timeout_s=1.0，qpos_static_tolerance_rad=1e-3）。
    wall_now_s：与 now_monotonic_s 同一时刻的 time.time()。给了就换算出 host_*_time_s，不给就填 None（上游不读这两个字段）。

    除上游字段外，camera_meta 还带 camera_geometry_valid / camera_geometry_limitation：相机系三维（反投影）的前提，
    不含手眼。要求有去畸变 rgb、零斜切针孔 K、配准深度，且 RGB 和深度**各自**的年龄有限、非负、不超过 camera_timeout_s。
    frame_age_s 仍照上游按 host_after（两路中较新的一路）算；新鲜度判定另按两路分别算，避免 RGB 新、深度旧时误判为新鲜。
    K 是否为出厂值（K_quality）不在这里判，单独给出，由调用方决定是否接受 DEGRADED。"""
    camera_timeout_s = check_positive_finite("camera_timeout_s", camera_timeout_s)
    spec = SPEC_NAME.get(cam, cam)
    rgb_v = vs.views.get(f"{cam}/rgb_rectified")
    raw_v = vs.views.get(f"{cam}/rgb")
    dep_v = vs.views.get(f"{cam}/depth_registered_rect")
    src_v = rgb_v or raw_v
    if src_v is None:
        raise ValueError(f"camera {cam!r} has no rgb view in this capture: {vs.errors.get(f'{cam}/rgb')}")
    md = dict(src_v.metadata)
    h, w = src_v.array.shape[:2]
    margin = float(md.get("capture_latency_margin_s", 0.0))

    if rgb_v is not None:
        rgb = rgb_v.array
        K = np.asarray(rgb_v.metadata["K"], dtype=np.float64)
        dist_model, dist_coeffs = "none", [0.0] * 5
    else:                                   # 彩色 K 无效：只能给原图，内参记 NaN，投影不可用
        rgb = raw_v.array
        K = np.full((3, 3), np.nan, dtype=np.float64)
        dist_model, dist_coeffs = None, None
    if dep_v is not None:
        depth = depth_mm_to_m(dep_v.array)
        t_caps = [rgb_v.t_capture_monotonic_s if rgb_v is not None else raw_v.t_capture_monotonic_s,
                  dep_v.t_capture_monotonic_s]
        # 配准视图的 t_capture 取的是 max(rgb, depth)，所以深度原始时刻从 depth_raw 视图里拿
        raw_d = vs.views.get(f"{cam}/depth_raw")
        if raw_d is not None:
            t_caps[1] = raw_d.t_capture_monotonic_s
    else:
        depth = np.full((h, w), np.nan, dtype=np.float32)
        t_caps = [src_v.t_capture_monotonic_s]
    host_before = min(t_caps) - margin
    host_after = max(t_caps)
    frame_age_s = float(now_monotonic_s - host_after)
    t_rgb = float(t_caps[0])
    t_depth = float(t_caps[1]) if dep_v is not None else None
    rgb_age_s = float(now_monotonic_s - t_rgb)
    depth_age_s = None if t_depth is None else float(now_monotonic_s - t_depth)

    def wall(t):
        return None if wall_now_s is None else float(wall_now_s - (now_monotonic_s - t))

    timestamps = {"host_before_time_s": wall(host_before), "host_after_time_s": wall(host_after),
                  "host_before_monotonic_s": float(host_before), "host_after_monotonic_s": float(host_after),
                  "color_sensor_timestamp_ms": None, "depth_sensor_timestamp_ms": None}

    # 相机系几何（不含手眼）的各项前提
    rgb_lim = "rectified rgb unavailable (color intrinsics invalid)" if rgb_v is None else None
    k_lim = None if rgb_v is None else pinhole_k_problem(K)
    # 去畸变网格 K_rect = K：validated 产物按序列号、宽高、K 核对（intrinsics_calib.k_quality_problem）
    k_quality_lim = None if rgb_v is None else k_quality_problem(
        rgb_v.metadata.get("K_quality"), rgb_v.metadata.get("K_evidence"), serial=md.get("serial"), width=w, height=h,
        K=K, distortion_coeffs=dist_coeffs)
    depth_lim = None
    if dep_v is None:
        cap = next((c for c in vs.capabilities.values()
                    if c.get("capability_id") == f"observe.depth.registered_color.{cam}"), None)
        depth_lim = "registered depth unavailable: " + str((cap or {}).get("detail") or vs.errors.get(f"{cam}/depth_raw")
                                                           or "not captured")
    stale = "; ".join(p for p in (age_problem("rgb", rgb_age_s, camera_timeout_s),
                                  None if dep_v is None else age_problem("depth", depth_age_s, camera_timeout_s))
                      if p) or None
    geometry_lim = rgb_lim or k_lim or depth_lim or stale

    # projection_valid / projection_limitation：判定顺序与上游 rlinf_env.py:1057-1083 一致，
    # 另加本层特有的前提（去畸变 rgb、针孔 K、配准深度、两路分别判新鲜）
    static = cam in STATIC_CAMERAS
    limitation = None
    if not cam2world.ok:
        limitation = cam2world.error or "cam2world unavailable"
    elif rgb_lim or k_lim:
        limitation = rgb_lim or k_lim
    elif k_quality_lim:                    # D18：实测 / 来源不明 / 只改了 tag 的 K 不许用于投影
        limitation = f"color intrinsics unverified ({k_quality_lim}): {rgb_v.metadata.get('K_note')}"
    elif depth_lim:
        limitation = depth_lim
    elif stale:
        limitation = f"cached RGBD frame is stale or lacks host timestamp ({stale})"   # 前缀同上游
    elif not static:
        if qpos_bracket is None:
            limitation = "wrist frame not bracketed: no qpos bracket supplied"
        elif not (qpos_bracket.before_host_after_monotonic_s <= host_before
                  and host_after <= qpos_bracket.after_host_before_monotonic_s):
            limitation = ("camera frame host capture interval is not bracketed by qpos-before and qpos-after "
                          "host timestamps")
        elif not qpos_bracket.delta_linf_rad <= qpos_static_tolerance_rad:
            limitation = (f"wrist cam2world uses FK at the observed qpos while joints moved "
                          f"{qpos_bracket.delta_linf_rad:.6g} rad; require <= {qpos_static_tolerance_rad:.6g}")

    camera_meta = {
        "name": spec, "serial": md.get("serial"), "intrinsic_K": K,
        "distortion_model": dist_model, "distortion_coeffs": dist_coeffs,
        "cam2world_cv": np.array(cam2world.matrix, dtype=np.float64) if cam2world.ok else _NAN44.copy(),
        "cam2world_source": cam2world.source,
        "width": int(w), "height": int(h), "timestamps": timestamps,
        "world_frame": WORLD_FRAME, "sync_mode": SYNC_MODE,
        "frame_age_s": frame_age_s, "projection_valid": limitation is None, "projection_limitation": limitation,
        "camera_geometry_valid": geometry_lim is None, "camera_geometry_limitation": geometry_lim,
        "rgb_t_capture_monotonic_s": t_rgb, "depth_t_capture_monotonic_s": t_depth,
        "rgb_age_s": rgb_age_s, "depth_age_s": depth_age_s, "camera_timeout_s": camera_timeout_s,
        # 本层附加（上游忽略未知键）
        "time_base": TIME_BASE, "capture_latency_margin_s": margin, "K_note": md.get("K_note"),
        "K_quality": md.get("K_quality"), "K_evidence": md.get("K_evidence"),
        "depth_unit": "m", "depth_invalid": "nan",
        "rgb_seq": int(src_v.sequence), "depth_seq": None if dep_v is None else int(dep_v.metadata.get("depth_seq", -1)),
        "pair_dt_s": None if dep_v is None else dep_v.metadata.get("pair_dt_s"),
    }
    return {"rgb": rgb, "depth": depth, "camera_meta": camera_meta}


def camera_obs_part(vs: CameraViewSet, cam2world: Mapping[str, Cam2World], *, now_monotonic_s: float,
                    camera_timeout_s: float = 1.0, qpos_bracket: QposBracket | None = None,
                    qpos_static_tolerance_rad: float = 1e-3, wall_now_s: float | None = None,
                    qpos_brackets: Mapping[str, QposBracket | None] | None = None,
                    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """组合根 observation_mapper 的相机部分。返回 (obs["frames"], obs["views"])，键用 RobotSpec 的相机名（cam_high / cam_wrist）。
    frames 放原始 rgb，给 VLA（与训练分布一致）；views 放去畸变的 rgb + 配准深度 + camera_meta（D12）。
    cam2world 每路相机都必须给；未标定就传 cam2world_static(None, ...) 这类 Cam2World，不能省略。
    关节、snapshot_id 不归本函数管。
    qpos_brackets：按相机给的夹住判定（例如腕部用 qpos_bracket_from_history 的结果）；给了就按相机名取（缺的相机为 None），
    覆盖 qpos_bracket。"""
    cams = sorted({v.split("/", 1)[0] for v in vs.views if v.endswith("/rgb")})
    missing = [c for c in cams if c not in cam2world]
    if missing:
        raise ValueError(f"no cam2world given for cameras {missing} (pass an explicit unavailable Cam2World)")
    frames: dict[str, np.ndarray] = {}
    views: dict[str, dict[str, Any]] = {}
    for cam in cams:
        spec = SPEC_NAME.get(cam, cam)
        frames[spec] = vs.views[f"{cam}/rgb"].array
        b = qpos_bracket if qpos_brackets is None else qpos_brackets.get(cam)
        views[spec] = upstream_view(vs, cam, cam2world[cam], now_monotonic_s=now_monotonic_s,
                                    camera_timeout_s=camera_timeout_s, qpos_bracket=b,
                                    qpos_static_tolerance_rad=qpos_static_tolerance_rad, wall_now_s=wall_now_s)
    return frames, views

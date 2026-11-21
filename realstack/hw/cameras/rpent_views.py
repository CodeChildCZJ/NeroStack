"""RPent 真机后端的相机 / 深度观测层（new-machine-6a 负责；决策见 docs/rpent_coordination/decisions.md D12, D17-D20）。

只读取 ServiceCamera / OrbbecV1Camera 风格的相机：read() / read_depth() / camera_meta()。不管相机的打开、关闭等生命周期，
也不 import realstack.rpent（Codex 的适配包），只产出普通数据：
  * 视图 CameraView：数组 + 与 realstack.rpent.contracts.ObservationDescriptor 同名的描述字段
    （artifact_ref 由组合根分配；可直接 ObservationDescriptor(artifact_ref=…, **view.descriptor_fields())）
      <cam>/rgb                    uint8 HxWx3 RGB，原始（未去畸变）—— 给 VLA，与训练分布一致
      <cam>/depth_raw              uint16 mm，0 = 无效，深度传感器网格（depth_K）
      <cam>/depth_registered       uint16 mm，0 = 无效，原始彩色网格（K + 彩色畸变），与 <cam>/rgb 逐像素对应
      <cam>/rgb_rectified          uint8，去畸变针孔网格（K_rect = K，畸变 0）
      <cam>/depth_registered_rect  uint16 mm，去畸变彩色网格，与 rgb_rectified 逐像素对应（上游 projection 只认零畸变）
  * 能力报告 capability_reports()：{capability_id: dict}，字段与 realstack.rpent.capabilities.CapabilityStatus 同名，
    枚举用其 .value 字符串（CapabilityState("AVAILABLE") 可直接还原）。

不做的事（PARKED / UNAVAILABLE，在别处）：cam2world、基座系点、手眼。这里的标定只指相机自身的出厂内参，
以及深度到彩色的外参；640x480 彩色 K 用的是实测映射（K_note 以 "measured" 开头），来源原样写进 constraints。
彩色 K 的等级（K_quality）判定见 intrinsics_calib：给了 intrinsics_artifacts[cam]（validated 内参产物），
并且产物与本相机的序列号、出图尺寸一致，就用产物里的 K 和畸变，K_quality 记为 "validated"，同时把产物作为
K_evidence 带进视图元数据；产物不合格时不用它，保持原来的 K 和等级，并把原因写进 color_K 能力的 detail。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.hw.cameras.depth_register import register_depth_to_color_multi
from realstack.hw.cameras.intrinsics_calib import (
    K_QUALITIES_EXECUTABLE, IntrinsicsGates, dist_coeffs, dist_dict, k_quality_problem)

__all__ = [
    "CameraView", "CameraViewSet", "CameraViewBuilder", "TIME_BASE", "SPEC_NAME", "capability_ids_for",
    "color_k_quality",
]

TIME_BASE = "realstack.core.clock.MonotonicClock (time.perf_counter, host-wide)"
SPEC_NAME = {"high": "cam_high", "wrist": "cam_wrist"}          # realstack 相机名 -> NERO RobotSpec 相机名
DIST_KEYS = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")    # OpenCV 畸变向量顺序


class _Camera(Protocol):
    name: str

    def read(self): ...

    def read_depth(self): ...

    def camera_meta(self) -> dict | None: ...


@dataclass(frozen=True)
class CameraView:
    name: str                      # "<cam>/<kind>"
    array: np.ndarray
    t_capture_monotonic_s: float
    t_receive_monotonic_s: float
    sequence: int
    age_s: float
    fresh: bool
    unit: str | None
    frame: str
    color_order: str | None
    invalid_value: int | float | None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def descriptor_fields(self) -> dict[str, Any]:
        """ObservationDescriptor 除 artifact_ref 外的字段。"""
        return {"t_capture_monotonic_s": self.t_capture_monotonic_s, "t_receive_monotonic_s": self.t_receive_monotonic_s,
                "sequence": self.sequence, "age_s": self.age_s, "fresh": self.fresh,
                "shape": tuple(int(s) for s in self.array.shape), "dtype": str(self.array.dtype), "unit": self.unit,
                "frame": self.frame, "color_order": self.color_order, "invalid_value": self.invalid_value,
                "metadata": dict(self.metadata)}


@dataclass(frozen=True)
class CameraViewSet:
    captured_at_monotonic_s: float
    views: Mapping[str, CameraView]
    capabilities: Mapping[str, dict]
    errors: Mapping[str, str]       # 某路视图没出来的原因（不抛异常；能力报告里同样体现）


def capability_ids_for(cam: str) -> dict[str, str]:
    """realstack 相机名 -> 本层上报的能力 id。全局 id 与 Codex 的 nero_capability_contracts 一致，
    另加按相机细分的 id（.<cam> 后缀；资源图里没有声明的会被 resolver 忽略，只作诊断）。"""
    return {"rgb": f"observe.rgb.{cam}", "depth_raw": f"observe.depth.raw.{cam}",
            "depth_registered": f"observe.depth.registered_color.{cam}",
            "color_K": f"calibration.color_intrinsics.{cam}", "depth_K": f"calibration.depth_intrinsics.{cam}",
            "T_color_depth": f"calibration.T_color_depth.{cam}"}


def color_k_quality(note: Any) -> str:
    """D18（Codex 定）：彩色 K 的来源。用白名单正向识别出厂来源，认不出的一律按"未复核"处理。
    词表取自 orbbec_cam.calib_to_meta 和 scale_K：
      "ok"                         -> 出厂内参，原分辨率          -> "factory"
      "按 <s> 缩放自 <w>x<h>"        -> 出厂内参按同宽高比缩放      -> "factory"
      "measured: ..."              -> 640x480 的 SIFT 实测映射，没经标定板复核 -> "measured_unverified"
      其他（空串、手填、来源不明）     -> "unknown_unverified"
    非 factory 的 K 只作诊断用：能力报 UNVERIFIED/DEGRADED，投影一律不可用。"""
    n = str(note or "").strip()
    if n.lower().startswith("measured"):
        return "measured_unverified"
    if n == "ok" or n.startswith("ok ") or n.startswith("ok(") or (n.startswith("按 ") and "缩放自" in n):
        return "factory"
    return "unknown_unverified"


def _mat(x, shape) -> np.ndarray | None:
    if x is None:
        return None
    try:
        a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return a if a.shape == shape else None


def _k_state(k: np.ndarray | None) -> tuple[str, str | None]:
    """-> (CalibrationState 值, reason)。"""
    if k is None:
        return "MISSING", "absent"
    if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0 or k[2, 2] != 1.0:
        return "INVALID", "non-finite or non-positive focal length"
    return "VALID", None


def _t_state(t: np.ndarray | None) -> tuple[str, str | None]:
    if t is None:
        return "MISSING", "absent"
    if not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]):
        return "INVALID", "non-finite or not homogeneous"
    r = t[:3, :3]
    if not np.allclose(r @ r.T, np.eye(3), atol=1e-4) or abs(np.linalg.det(r) - 1.0) > 1e-4:
        return "INVALID", "rotation not orthonormal"
    return "VALID", None


def _dist_vec(dist: Mapping | None) -> np.ndarray:
    if not dist:
        return np.zeros(8)
    return np.array([float(dist.get(k, 0.0) or 0.0) for k in DIST_KEYS], dtype=np.float64)


class CameraViewBuilder:
    """把若干相机（realstack 名 -> 相机对象）的最新帧做成视图 + 能力报告。线程不安全；每次 capture() 只读一次各相机。

    max_rgb_age_s / max_depth_age_s：视图 fresh 的上限（以 clock.now() 计）。
    max_pair_dt_s：深度与彩色采集时刻之差的上限。配对方式是 hold-last，超出上限时不出配准视图，能力降为 UNAVAILABLE。
    fill_holes：配准后补规则小洞的轮数。深度焦距 384 px 投到约 480 px 的彩色焦距时要补 1 轮，见 depth_register。
    capture_latency_margin_s：帧的 t_capture 是取帧线程拿到 frameset 的时刻，曝光发生在这之前。
      not_before 判断和"帧被 qpos 读取夹住"的判断都按 t_capture - 余量 来算，偏保守（默认 0.1 s，约 3 帧）。
    sleep：等新帧时用的 sleep 函数，测试可注入。
    intrinsics_artifacts：realstack 相机名 -> validated 彩色内参产物（intrinsics_calib）。不给 = 沿用相机 meta 的 K。
    """

    def __init__(self, cameras: Mapping[str, _Camera], clock: Clock | None = None, *, max_rgb_age_s: float = 0.2,
                 max_depth_age_s: float = 0.3, max_pair_dt_s: float = 0.3, fill_holes: int = 1,
                 capture_latency_margin_s: float = 0.1, poll_s: float = 0.005,
                 sleep: Callable[[float], None] | None = None,
                 intrinsics_artifacts: Mapping[str, Mapping[str, Any]] | None = None,
                 intrinsics_gates: IntrinsicsGates | None = None):
        self.cameras = dict(cameras)
        self.clock = clock or MonotonicClock()
        self.max_rgb_age_s = float(max_rgb_age_s)
        self.max_depth_age_s = float(max_depth_age_s)
        self.max_pair_dt_s = float(max_pair_dt_s)
        self.fill_holes = int(fill_holes)
        self.capture_latency_margin_s = float(capture_latency_margin_s)
        self.poll_s = float(poll_s)
        self._sleep = sleep or time.sleep
        self._undistort_maps: dict[str, tuple] = {}
        self.intrinsics_artifacts = dict(intrinsics_artifacts or {})
        self.intrinsics_gates = intrinsics_gates or IntrinsicsGates()

    # ------------------------------------------------------------------ public
    def capture(self, *, register: bool = True, rectify: bool = True, not_before_monotonic_s: float | None = None,
                wait_timeout_s: float = 1.0) -> CameraViewSet:
        """not_before_monotonic_s：只要 t_capture - 余量 >= 该时刻的帧，最多等 wait_timeout_s（所有相机共用一个截止时刻）。
        对应上游 snapshot(not_before_monotonic_s=第一次读 qpos 结束时刻)。等不到时返回最新帧，不报错；
        由下游的"是否被夹住"判断给出 projection_valid=False。"""
        deadline = self.clock.now() + float(wait_timeout_s)
        views: dict[str, CameraView] = {}
        caps: dict[str, dict] = {}
        errors: dict[str, str] = {}
        for cam, dev in self.cameras.items():
            self._capture_one(cam, dev, register, rectify, views, caps, errors, not_before_monotonic_s, deadline)
        now = self.clock.now()
        caps.update(self._global_caps(caps, now))
        return CameraViewSet(captured_at_monotonic_s=now, views=views, capabilities=caps, errors=errors)

    def _read_after(self, read: Callable[[], Any], not_before: float | None, deadline: float):
        st = read()
        while (not_before is not None and float(st.t_capture) - self.capture_latency_margin_s < not_before
               and self.clock.now() < deadline):
            self._sleep(self.poll_s)
            st = read()
        return st

    # ------------------------------------------------------------------ internals
    def _status(self, cap_id: str, state: str, now: float, *, calibration: str = "NOT_REQUIRED",
                health: str = "HEALTHY", reason: str | None = None, detail: str | None = None,
                constraints: Mapping[str, Any] | None = None) -> dict:
        return {"capability_id": cap_id, "state": state, "calibration": calibration, "health": health,
                "reason_code": reason, "detail": detail, "checked_at_monotonic_s": float(now),
                "constraints": dict(constraints or {})}

    def _capture_one(self, cam, dev, register, rectify, views, caps, errors, not_before, deadline) -> None:
        ids = capability_ids_for(cam)
        spec = SPEC_NAME.get(cam, cam)
        meta = dev.camera_meta() if hasattr(dev, "camera_meta") else None
        meta = dict(meta or {})
        base_md = {"camera": spec, "realstack_camera": cam, "serial": meta.get("serial"), "time_base": TIME_BASE,
                   "capture_latency_margin_s": self.capture_latency_margin_s}

        # ---- RGB
        try:
            st = self._read_after(dev.read, not_before, deadline)
        except Exception as e:  # noqa: BLE001 — 相机不可读 = 能力 FAULTED, 不让整次 capture 失败
            now = self.clock.now()
            errors[f"{cam}/rgb"] = repr(e)
            caps[ids["rgb"]] = self._status(ids["rgb"], "FAULTED", now, health="FAULTED", reason="READ_FAILED",
                                            detail=repr(e))
            return
        now = self.clock.now()
        rgb = np.asarray(st.value.rgb)
        rgb_age = max(0.0, now - float(st.t_capture))
        rgb_fresh = rgb_age <= self.max_rgb_age_s
        K = _mat(meta.get("K"), (3, 3))
        dist = meta.get("color_distortion") if K is not None else None
        k_note = meta.get("K_note")
        k_quality = color_k_quality(k_note) if K is not None else None
        k_evidence, k_ev_problem = None, None
        if cam in self.intrinsics_artifacts:           # validated 内参产物：核对通过才替换 K / 畸变
            k_evidence, k_ev_problem = self._validated_k(self.intrinsics_artifacts[cam], meta.get("serial"), rgb.shape)
            if k_evidence is not None:
                K = np.asarray(k_evidence["payload"]["K"], dtype=np.float64)
                dist = dist_dict(k_evidence["payload"]["distortion_coeffs"])
                k_note, k_quality = f"validated: {k_evidence['artifact_id']}", "validated"
        k_cal, k_why = _k_state(K)
        k_unverified = k_cal == "VALID" and k_quality not in K_QUALITIES_EXECUTABLE
        color_md = {**base_md, "grid": "color_raw", "K": None if K is None else K.tolist(), "distortion": dist,
                    "distortion_model": "opencv_radtan" if dist else None, "K_note": k_note,
                    "K_quality": k_quality, "K_evidence": k_evidence}
        k_constraints = {"source": k_note, "grid": "color_raw", "calibration_quality": k_quality,
                         "intrinsics_artifact_id": None if k_evidence is None else k_evidence["artifact_id"],
                         "intrinsics_artifact_problem": k_ev_problem}
        views[f"{cam}/rgb"] = CameraView(f"{cam}/rgb", rgb, float(st.t_capture), float(st.t_receive), int(st.seq),
                                         rgb_age, rgb_fresh, None, f"{spec}_color_optical", "RGB", None, color_md)
        caps[ids["rgb"]] = self._status(
            ids["rgb"], "AVAILABLE" if rgb_fresh else "UNAVAILABLE", now,
            reason=None if rgb_fresh else "STALE", detail=None if rgb_fresh else f"age {rgb_age:.3f}s > {self.max_rgb_age_s}s",
            constraints={"age_s": rgb_age, "max_age_s": self.max_rgb_age_s, "shape": list(rgb.shape)})
        if k_unverified:
            # D18：没经标定板复核的实测 K 不报 VALID，报 CalibrationState.UNVERIFIED（Codex 已加）且 state=DEGRADED。
            # resolver 会把依赖它的能力也降为 DEGRADED，require() 默认不接受；相机本身健康，所以 health 仍是 HEALTHY。
            caps[ids["color_K"]] = self._status(
                ids["color_K"], "DEGRADED", now, calibration="UNVERIFIED",
                reason="COLOR_K_UNVERIFIED", detail=f"{k_quality}: not factory / not board-calibrated (D18)"
                + (f"; intrinsics artifact rejected: {k_ev_problem}" if k_ev_problem else ""),
                constraints=k_constraints)
        else:
            caps[ids["color_K"]] = self._status(
                ids["color_K"], "AVAILABLE" if k_cal == "VALID" else "UNAVAILABLE", now, calibration=k_cal,
                reason=None if k_cal == "VALID" else f"COLOR_K_{k_cal}", detail=k_why,
                constraints=k_constraints)

        # ---- rectified RGB（只要 K 有效）
        if rectify and K is not None and k_cal == "VALID":
            rect = self._rectify_rgb(cam, rgb, K, dist)
            views[f"{cam}/rgb_rectified"] = CameraView(
                f"{cam}/rgb_rectified", rect, float(st.t_capture), float(st.t_receive), int(st.seq), rgb_age, rgb_fresh,
                None, f"{spec}_color_optical", "RGB", None,
                {**base_md, "grid": "color_rectified", "K": K.tolist(), "distortion_model": "none",
                 "distortion_coeffs": [0.0] * 5, "K_note": k_note, "K_quality": k_quality, "K_evidence": k_evidence})

        # ---- 深度
        if not hasattr(dev, "read_depth") or not getattr(dev, "_want_depth", True):
            caps[ids["depth_raw"]] = self._status(ids["depth_raw"], "UNAVAILABLE", now, health="UNKNOWN",
                                                  reason="NOT_CONFIGURED", detail="camera has no depth stream")
            return
        try:
            ds = self._read_after(dev.read_depth, not_before, deadline)
        except Exception as e:  # noqa: BLE001
            now = self.clock.now()
            errors[f"{cam}/depth_raw"] = repr(e)
            caps[ids["depth_raw"]] = self._status(ids["depth_raw"], "FAULTED", now, health="FAULTED",
                                                  reason="READ_FAILED", detail=repr(e))
            return
        now = self.clock.now()
        depth = np.asarray(ds.value.depth_mm)
        d_age = max(0.0, now - float(ds.t_capture))
        d_fresh = d_age <= self.max_depth_age_s
        aligned_to = meta.get("depth_aligned_to", "depth")
        DK = _mat(meta.get("depth_K"), (3, 3))
        T = _mat(meta.get("T_color_depth"), (4, 4))
        dk_cal, dk_why = _k_state(DK)
        t_cal, t_why = _t_state(T)
        depth_frame = f"{spec}_depth_optical" if aligned_to == "depth" else f"{spec}_color_optical"
        views[f"{cam}/depth_raw"] = CameraView(
            f"{cam}/depth_raw", depth, float(ds.t_capture), float(ds.t_receive), int(ds.seq), d_age, d_fresh, "mm",
            depth_frame, None, 0,
            {**base_md, "grid": "depth_sensor" if aligned_to == "depth" else "color_raw", "depth_aligned_to": aligned_to,
             "depth_K": None if DK is None else DK.tolist(), "T_color_depth": None if T is None else T.tolist(),
             "depth_scale_m": 0.001})
        caps[ids["depth_raw"]] = self._status(
            ids["depth_raw"], "AVAILABLE" if d_fresh else "UNAVAILABLE", now,
            reason=None if d_fresh else "STALE", detail=None if d_fresh else f"age {d_age:.3f}s > {self.max_depth_age_s}s",
            constraints={"age_s": d_age, "valid_fraction": float((depth > 0).mean()) if depth.size else 0.0,
                         "aligned_to": aligned_to})
        caps[ids["depth_K"]] = self._status(ids["depth_K"], "AVAILABLE" if dk_cal == "VALID" else "UNAVAILABLE", now,
                                            calibration=dk_cal, reason=None if dk_cal == "VALID" else f"DEPTH_K_{dk_cal}",
                                            detail=dk_why, constraints={"source": meta.get("depth_K_note")})
        caps[ids["T_color_depth"]] = self._status(
            ids["T_color_depth"], "AVAILABLE" if t_cal == "VALID" else "UNAVAILABLE", now, calibration=t_cal,
            reason=None if t_cal == "VALID" else f"T_COLOR_DEPTH_{t_cal}", detail=t_why,
            constraints={"source": meta.get("T_color_depth_note"), "convention": "p_color = T @ p_depth, meters"})

        # ---- 配准（深度 -> 彩色）：全部前提满足才出视图；否则显式 UNAVAILABLE，不近似
        pair_dt = abs(float(st.t_capture) - float(ds.t_capture))
        why = []
        if aligned_to != "depth":
            why.append(f"depth already aligned_to={aligned_to}; registration not applicable")
        if not d_fresh:
            why.append("raw depth stale")
        if not rgb_fresh:
            why.append("rgb stale")
        if pair_dt > self.max_pair_dt_s:
            why.append(f"depth/rgb capture dt {pair_dt:.3f}s > {self.max_pair_dt_s}s")
        for name, cal in (("color K", k_cal), ("depth K", dk_cal), ("T_color_depth", t_cal)):
            if cal != "VALID":
                why.append(f"{name} {cal}")
        all_valid = all(c == "VALID" for c in (k_cal, dk_cal, t_cal))
        reg_constraints = {"pair_dt_s": pair_dt, "max_pair_dt_s": self.max_pair_dt_s, "pairing": "hold_last",
                           "method": "depth_register.register_depth_to_color z-buffer", "fill_holes": self.fill_holes,
                           "color_K_quality": k_quality}
        if not why and k_unverified:            # D18：视图照常出，但能力降为 DEGRADED
            caps[ids["depth_registered"]] = self._status(
                ids["depth_registered"], "DEGRADED", now, calibration="UNVERIFIED",
                reason="COLOR_K_UNVERIFIED", detail=f"color K {k_quality}: not factory / not board-calibrated (D18)",
                constraints=reg_constraints)
        else:
            caps[ids["depth_registered"]] = self._status(
                ids["depth_registered"], "AVAILABLE" if not why else "UNAVAILABLE", now,
                calibration="VALID" if all_valid else "MISSING",
                reason=None if not why else "PRECONDITION_FAILED", detail="; ".join(why) or None,
                constraints=reg_constraints)
        if not register or why:
            return
        t_cap = max(float(st.t_capture), float(ds.t_capture))
        t_rcv = max(float(st.t_receive), float(ds.t_receive), t_cap)
        age = max(rgb_age, d_age)
        h, w = rgb.shape[:2]
        reg_md = {**base_md, "depth_seq": int(ds.seq), "rgb_seq": int(st.seq), "pair_dt_s": pair_dt,
                  "depth_scale_m": 0.001, "K": K.tolist(), "K_quality": k_quality}
        # 原始网格（带彩色畸变）和去畸变网格各配准一次，反投影只算一遍
        regs = register_depth_to_color_multi(depth, DK, K, T, (w, h), [dist, None] if rectify else [dist],
                                             fill_holes=self.fill_holes)
        reg = regs[0]
        views[f"{cam}/depth_registered"] = CameraView(
            f"{cam}/depth_registered", reg, t_cap, t_rcv, int(ds.seq), age, True, "mm", f"{spec}_color_optical", None, 0,
            {**reg_md, "grid": "color_raw", "distortion": dist})
        if rectify:
            reg_r = regs[1]
            views[f"{cam}/depth_registered_rect"] = CameraView(
                f"{cam}/depth_registered_rect", reg_r, t_cap, t_rcv, int(ds.seq), age, True, "mm",
                f"{spec}_color_optical", None, 0,
                {**reg_md, "grid": "color_rectified", "distortion_model": "none", "distortion_coeffs": [0.0] * 5})

    def _validated_k(self, art: Mapping[str, Any], serial: Any, shape) -> tuple[Mapping[str, Any] | None, str | None]:
        """-> (产物, None) 可用；(None, 原因) 不可用。判定与下游相同（intrinsics_calib.k_quality_problem）。"""
        try:
            p = art["payload"]
            K, coeffs = p["K"], dist_coeffs(p["distortion_coeffs"])
        except (TypeError, KeyError, ValueError) as e:
            return None, f"intrinsics artifact unreadable: {e!r}"
        why = k_quality_problem("validated", art, serial=serial, width=shape[1], height=shape[0], K=K,
                                distortion_coeffs=coeffs, gates=self.intrinsics_gates)
        return (None, why) if why else (art, None)

    def _rectify_rgb(self, cam: str, rgb: np.ndarray, K: np.ndarray, dist: Mapping | None) -> np.ndarray:
        dv = _dist_vec(dist)
        if not dv.any():
            return rgb.copy()
        import cv2  # 延迟 import: 纯能力/元数据路径不需要 cv2
        h, w = rgb.shape[:2]
        key = (cam, w, h, tuple(K.ravel()), tuple(dv))
        maps = self._undistort_maps.get(cam)
        if maps is None or maps[0] != key:
            m1, m2 = cv2.initUndistortRectifyMap(K, dv, None, K, (w, h), cv2.CV_16SC2)
            maps = (key, m1, m2)
            self._undistort_maps[cam] = maps
        return cv2.remap(rgb, maps[1], maps[2], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def _global_caps(self, caps: Mapping[str, dict], now: float) -> dict[str, dict]:
        """Codex 资源图里的全局 id（不分相机）：observe.depth.raw / observe.depth.registered_color /
        calibration.{depth_intrinsics,color_intrinsics,T_color_depth} 取 **cam_high**（第三人称，Agent 3D 定位用）；
        cam_high 不在本 builder 里则全局 id 不报（resolver 记 NOT_PROBED -> UNAVAILABLE）。"""
        if "high" not in self.cameras:
            return {}
        ids = capability_ids_for("high")
        out = {}
        for gid, key in (("observe.depth.raw", "depth_raw"), ("observe.depth.registered_color", "depth_registered"),
                         ("calibration.color_intrinsics", "color_K"), ("calibration.depth_intrinsics", "depth_K"),
                         ("calibration.T_color_depth", "T_color_depth")):
            s = caps.get(ids[key])
            if s is not None:
                out[gid] = {**s, "capability_id": gid, "constraints": {**s["constraints"], "source_camera": "high"}}
        return out

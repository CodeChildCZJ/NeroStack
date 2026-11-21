"""Connect the D28 mapper to RPent without reading arm or RGB hardware."""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping

import numpy as np

from realstack.core.clock import Clock
from realstack.perception.rpent_observation import NeroObservationMapper, ObservationSources
from realstack.policy.loop import ControlLoop
from realstack.rpent.contracts import EnvState
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.upstream import _validate_observation_pair


class NeroRPentObservation:
    """Shared observe/inference camera ports over the control-loop snapshot cache.

    Geometry registration stays in the calling RPC/inference worker. FK defaults
    to unavailable and may be supplied only after the b8 hardware validation gate.
    """

    def __init__(
        self,
        *,
        loop: ControlLoop,
        clock: Clock,
        depth_cameras: Mapping[str, Any],
        calibration: Callable[[str], Mapping[str, Any] | None],
        serials: Mapping[str, str],
        fk_flange: Callable[[np.ndarray], np.ndarray] | None = None,
        max_observation_age_s: float = 1.0,
        mapper_options: Mapping[str, Any] | None = None,
    ) -> None:
        if clock is not loop.clock:
            raise ValueError("observation clock must be the control-loop clock")
        if not np.isfinite(max_observation_age_s) or max_observation_age_s <= 0:
            raise ValueError("max_observation_age_s must be finite and positive")
        self._loop = loop
        self._clock = clock
        self._max_age_s = float(max_observation_age_s)
        self._lock = threading.RLock()
        self._last_snapshot = None
        self._last_obs: dict[str, Any] | None = None
        self._mapper = NeroObservationMapper(
            ObservationSources(
                latest_snapshot=self._latest_snapshot,
                depth_cameras=depth_cameras,
                calibration=calibration,
                fk_flange=fk_flange,
                serials=serials,
            ),
            clock=clock,
            **dict(mapper_options or {}),
        )

    def _latest_snapshot(self):
        snapshot = self._loop.latest_snapshot()
        if snapshot is None:
            raise RPentError(
                ErrorCode.OBSERVATION_STALE,
                "control loop has not produced a sensor snapshot yet",
            )
        self._last_snapshot = snapshot
        return snapshot

    def _capture(self) -> tuple[dict[str, Any], dict[str, Any]]:
        obs, info = _validate_observation_pair(self._mapper.observe())
        self._last_obs = obs
        return obs, info

    def observe(self, state: EnvState) -> tuple[dict[str, Any], dict[str, Any]]:
        """Match the composition callback; the facade merges episode metadata."""
        del state
        with self._lock:
            return self._capture()

    def capture_inference(self) -> Mapping[str, Any]:
        """Supply raw RGB and age-gated state to the server-side orchestrator."""
        with self._lock:
            obs, info = self._capture()
            snapshot = self._last_snapshot
            sensing = info.get("sensing", {})
            times = sensing.get("rgb_t_capture", {})
            rgb_stale = sensing.get("rgb_stale", {})
            captures = [snapshot.arm.t_capture]
            captures.extend(times.get(camera, float("nan")) for camera in ("high", "wrist"))
            ages = self._clock.now() - np.asarray(captures, dtype=np.float64)
            return {
                **obs,
                "fresh": bool(
                    np.all(np.isfinite(ages))
                    and np.all((ages >= 0) & (ages <= self._max_age_s))
                    and all(rgb_stale.get(camera, True) is False for camera in ("high", "wrist"))
                ),
                "observation_ref": obs["snapshot_id"],
                "sequence": snapshot.arm.seq,
            }

    def camera_meta(self, camera_name: str) -> Mapping[str, Any]:
        with self._lock:
            return self._view(camera_name)["camera_meta"]

    def render_camera(self, camera_name: str, depth: bool = False) -> Any:
        with self._lock:
            return self._view(camera_name)["depth" if depth else "rgb"]

    def _view(self, camera_name: str) -> Mapping[str, Any]:
        if camera_name not in ("cam_high", "cam_wrist"):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "unknown NERO camera")
        if self._last_obs is None:
            self._capture()
        view = self._last_obs["views"].get(camera_name)
        if view is None:
            raise RPentError(ErrorCode.CAPABILITY_UNAVAILABLE, "NERO camera view is unavailable")
        return view

"""realstack/perception/rpent_observation.py —— 控制环快照缓存 + 共享内存深度 -> 上游 RPent (obs, info)（无硬件）。"""
import numpy as np
import pytest

from realstack.core.types import ArmState, DepthImage, Image, Stamped
from realstack.perception.hub import SensorSnapshot
from realstack.perception.rpent_observation import NeroObservationMapper, ObservationSources
from realstack.tests.test_rpent_upstream_views import FS, T_BASE_CAM, T_BASE_FLANGE, T_FLANGE_CAM, artifact
from realstack.tests.test_rpent_views import meta

DT = 1 / 30


class World:
    """假时钟 + 30 Hz 控制环快照缓存 + 共享内存深度。sleep 推进时间。"""

    def __init__(self, t=100.0, gripper_m=0.05, moving=False, rgb_lag=0.02, depth_lag=0.03):
        self.t = t
        self.gripper_m, self.moving = gripper_m, moving
        self.rgb_lag, self.depth_lag = rgb_lag, depth_lag
        self.rgb = {c: np.full((480, 640, 3), 100 + i, np.uint8) for i, c in enumerate(("high", "wrist"))}

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def q(self, t):
        q = np.array([0.1, -0.5, 0.2, 1.0, 0.0, 0.3, 0.0])
        if self.moving:
            q = q + 0.05 * (t - 100.0)                 # 0.05 rad/s
        return q

    def q_history(self):
        """假 hub 的 q_history：从 t=100 到当前这一拍的每个样本（proven）；q 逐元素相同就并进同一区间，同一条 chain。"""
        last = int(round((self.t - 100.0) / DT))
        ivs = []
        for k in range(0, last + 1):
            ta = 100.0 + k * DT
            q = [float(x) for x in self.q(ta)]
            if ivs and ivs[-1]["q"] == q:
                ivs[-1].update(seq_last=k + 1, t_last=ta)
            else:
                ivs.append({"seq_first": k + 1, "seq_last": k + 1, "q": q, "t_first": ta, "t_last": ta, "chain": 1})
        return ivs

    def snapshot(self):
        tick = int(round((self.t - 100.0) / DT))
        ta = 100.0 + tick * DT                         # 最近一拍的时刻
        arm = Stamped(ArmState(q=self.q(ta), gripper=self.gripper_m, status={}), ta, ta, tick + 1)
        imgs = {c: Stamped(Image(self.rgb[c], c), ta - self.rgb_lag, ta, tick) for c in self.rgb}
        return SensorSnapshot(tick=tick, t=ta, arm=arm, images=imgs, stale={c: False for c in imgs})


class DepthCam:
    def __init__(self, world, name, serial):
        self.w, self.name, self.serial = world, name, serial

    def read_depth(self):
        t = self.w.t - self.w.depth_lag
        return Stamped(DepthImage(np.full((480, 640), 900, np.uint16), self.name), t, t + 0.001, int(t * 30))

    def camera_meta(self):
        return meta(serial=self.serial)


def mapper(world, *, wrist_art=False, fk=True, history=True, arm_delay_max_s=0.02, **kw):
    arts = {"T_base_cam_high": artifact("T_base_cam_high", T_BASE_CAM)}
    if wrist_art:
        arts["T_ee_cam_wrist"] = artifact("T_ee_cam_wrist", T_FLANGE_CAM, serial="CH2SA33006E")
    src = ObservationSources(
        latest_snapshot=world.snapshot,
        depth_cameras={"high": DepthCam(world, "high", "CHADB420053"), "wrist": DepthCam(world, "wrist", "CH2SA33006E")},
        calibration=arts.get,
        fk_flange=(lambda q: T_BASE_FLANGE) if fk else None,
        serials={"high": "CHADB420053", "wrist": "CH2SA33006E"},
        flange_source=FS,
        q_history=world.q_history if history else None,
    )
    return NeroObservationMapper(src, clock=world, sleep=world.sleep, arm_delay_max_s=arm_delay_max_s, **kw)


def test_observe_static_high_valid_wrist_missing_handeye():
    w = World(gripper_m=0.090)                         # 开口 90 mm > 76 mm
    obs, info = mapper(w).observe()
    assert set(obs) == {"frames", "state", "views", "snapshot_id"} and isinstance(obs["snapshot_id"], str)
    q8 = obs["state"]["joint_position"]
    assert q8.dtype == np.float64 and q8.shape == (8,) and q8[7] == 1.0          # D6: 超过 76 mm 记 1
    assert info["gripper_opening_m"] == pytest.approx(0.090)                      # 未截断的实测值另存（D5）
    assert np.allclose(q8[:7], w.q(w.t))                                            # 静止: 任一拍 q 相同
    assert np.array_equal(obs["frames"]["cam_high"], w.rgb["high"])                            # 原始图给 VLA（D12）
    hi, wr = obs["views"]["cam_high"]["camera_meta"], obs["views"]["cam_wrist"]["camera_meta"]
    assert hi["projection_valid"] is True, hi["projection_limitation"]
    assert np.allclose(hi["cam2world_cv"], T_BASE_CAM)
    assert wr["projection_valid"] is False
    assert wr["projection_limitation"].startswith("missing_or_invalid_wrist_handeye")
    s = info["sensing"]
    assert s["qpos_endpoints"]["before_t_capture"] <= hi["timestamps"]["host_before_monotonic_s"]
    assert hi["timestamps"]["host_after_monotonic_s"] <= s["qpos_endpoints"]["after_t_capture"]


def test_wrist_valid_when_static_with_handeye_and_fk():
    w = World()
    obs, info = mapper(w, wrist_art=True).observe()
    wr = obs["views"]["cam_wrist"]["camera_meta"]
    assert wr["projection_valid"] is True, wr["projection_limitation"]
    assert np.allclose(wr["cam2world_cv"], T_BASE_FLANGE @ T_FLANGE_CAM)
    h = info["sensing"]["wrist_q_history"]["wrist"]
    assert h["delta_linf_rad"] == 0.0 and np.allclose(h["q_rad"], w.q(100.0))
    ts = wr["timestamps"]
    assert h["before_host_after_monotonic_s"] <= ts["host_before_monotonic_s"]
    assert ts["host_after_monotonic_s"] <= h["after_host_before_monotonic_s"]       # 已扣掉 arm_delay_max_s


def test_wrist_fk_uses_history_q_not_current_q():
    seen = []
    w = World()
    m = mapper(w, wrist_art=True)
    m.src = type(m.src)(**{**m.src.__dict__, "fk_flange": lambda q: (seen.append(np.array(q)), T_BASE_FLANGE)[1]})
    m.observe()
    assert len(seen) == 1 and np.allclose(seen[0], w.q(100.0))


@pytest.mark.parametrize("kw,why", [(dict(history=False), "q_history source not configured"),
                                    (dict(arm_delay_max_s=None), "arm_delay_max_s not configured")])
def test_wrist_unavailable_without_history_even_if_endpoints_agree(kw, why):
    obs, info = mapper(World(), wrist_art=True, **kw).observe()
    wr = obs["views"]["cam_wrist"]["camera_meta"]
    assert wr["projection_valid"] is False and why in wr["projection_limitation"]
    assert info["sensing"]["qpos_endpoints"]["delta_linf_rad"] == 0.0       # 两端读数相同也不兜底
    assert obs["views"]["cam_high"]["camera_meta"]["projection_valid"] is True   # 固定相机不受影响


def test_wrist_unavailable_when_history_chain_breaks():
    w = World()
    orig = w.q_history

    # 静止时只有一个区间：把它在"图像之后"切成两段，后一段换 chain（中间断过流）
    def split():
        iv = orig()[0]
        mid = 100.0 + 2 * DT
        return [dict(iv, t_last=mid), dict(iv, t_first=mid + DT, chain=2)]
    m = mapper(w, wrist_art=True)
    m.src = type(m.src)(**{**m.src.__dict__, "q_history": split})
    obs, info = m.observe()
    wr = obs["views"]["cam_wrist"]["camera_meta"]
    assert wr["projection_valid"] is False and "not bracketed by q_history" in wr["projection_limitation"]


def test_wrist_invalid_when_arm_moves_or_fk_missing():
    obs, info = mapper(World(moving=True), wrist_art=True).observe()
    wr = obs["views"]["cam_wrist"]["camera_meta"]
    assert wr["projection_valid"] is False and "joints moved" in wr["projection_limitation"]
    assert obs["views"]["cam_high"]["camera_meta"]["projection_valid"] is True       # 固定相机不受臂动影响
    obs, _ = mapper(World(), wrist_art=True, fk=False).observe()
    assert obs["views"]["cam_wrist"]["camera_meta"]["projection_limitation"].startswith("missing_or_invalid_wrist_fk")


def test_waits_for_frames_after_first_qpos_read():
    w = World(rgb_lag=0.0)
    t_start = w.t
    obs, info = mapper(w).observe()
    s = info["sensing"]
    margin = obs["views"]["cam_high"]["camera_meta"]["capture_latency_margin_s"]
    # 用到的 rgb 帧的 t_capture - 余量 >= 第一次读 qpos 的时刻
    assert s["rgb_t_capture"]["high"] - margin >= s["qpos_endpoints"]["before_t_capture"]
    assert w.t - t_start < 0.5                                                     # 30 Hz 下几拍就够


def test_timeout_still_returns_obs_with_projection_invalid():
    w = World(rgb_lag=5.0)                             # 相机冻帧（5 s 前）
    obs, info = mapper(w, wait_timeout_s=0.3).observe()
    for cam in ("cam_high", "cam_wrist"):
        assert obs["views"][cam]["camera_meta"]["projection_valid"] is False
    assert info["sensing"]["waited_for_fresh_frames"] is False


def _codex_upstream():
    from realstack.rpent import upstream
    return upstream


def test_output_passes_codex_observation_validator():
    up = _codex_upstream()
    if up is None:
        pytest.skip("Codex worktree not available")
    obs, info = mapper(World(gripper_m=0.120)).observe()
    o2, i2 = up._validate_observation_pair((obs, info))
    assert set(o2) >= {"frames", "state", "views", "snapshot_id"}


def test_no_snapshot_yet_raises_clear_error():
    w = World()
    m = mapper(w)
    m.src = ObservationSources(latest_snapshot=lambda: None, depth_cameras={}, calibration=lambda k: None,
                               fk_flange=None, serials={})
    with pytest.raises(RuntimeError, match="not produced a sensor snapshot"):
        m.observe()


class FrozenWorld(World):
    """同步推理期间控制环阻塞：快照停在 t_freeze 那一拍，时间继续走（b8 提醒的情况，1-4 s，首推 20-30 s）。"""

    def __init__(self, t_freeze=100.0, **kw):
        super().__init__(t=t_freeze, **kw)
        self._snap = super().snapshot()
        self._hist = super().q_history()

    def snapshot(self):
        return self._snap

    def q_history(self):                                 # 控制环卡住 -> hub 也不再 feed
        return self._hist


def test_frozen_control_loop_gives_explicit_invalid_projection_not_old_frames():
    w = FrozenWorld()
    w.t += 2.0                                          # 控制环已经卡了 2 s
    t0 = w.t
    obs, info = mapper(w, wrist_art=True, wait_timeout_s=0.3).observe()
    assert w.t - t0 < 0.7                               # 等到超时就返回，不会一直卡住
    assert info["sensing"]["waited_for_fresh_frames"] is False
    for cam in ("cam_high", "cam_wrist"):
        m = obs["views"][cam]["camera_meta"]
        assert m["projection_valid"] is False, cam
        assert m["frame_age_s"] > 1.0                   # 新鲜度按 t_capture 算，不是按读取时刻
    # 深度是现读的，RGB 是 2 s 前的，配对时间差超限 -> 不出配准深度（不拿新深度配旧图）
    assert np.isnan(obs["views"]["cam_high"]["depth"]).all()

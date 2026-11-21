"""`python -m realstack.apps.calib_auto`: automatic capture for the chain hand-eye calibration (6a, 2026-11-16).

czj asked 6a to drive the arm for the capture. The script never invents unknown poses:
  1. Seeds = follower joint poses the operator actually reached by teleop with the board in view (previous recordings).
  2. Candidates = seeds + small joint perturbations, mostly wrist j5/j6/j7 (j7 sits near its 98.1 deg upper limit,
     so it only turns negative).
  3. Predictive filter with the current calibration (X = T_flange_wrist, T_base_board, wrist K): the whole board must
     project inside the image with a margin, distance 0.25-0.50 m, tilt <= 40 deg.
  4. Safety = gravity_check's checks unchanged: joint limits with a 1.5 deg margin, flange / wrist-centre / elbow height
     floors (MDH FK) for every pose AND along every leg; legs > 25 deg go via SAFE_HOME; HomeMover (move_cpv) per leg,
     timeout -> freeze in place; Ctrl+C -> stop sending, firmware holds position. Speed 10% by default.
  5. At each pose: settle, then record follower q at ~20 Hz for --sample-s and one frame per camera (from cam-service)
     captured inside that window. Output uses the agilex_raw8 layout, so calib_chain reads it directly.
--plan-only prints and checks the plan without connecting to the arm.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from realstack.perception import chessboard_chain as cc


def _load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


_MASK = None   # (H,W) bool: wrist pixels hidden by the gripper (set from --occlusion-mask)


def predict_view(q_deg, fk, X, Y, K, spec: cc.ChessboardSpec, img_wh=(640, 480), margin_px=25.0) -> dict | None:
    """Predicted wrist view of the board for joint pose q_deg (None if not fully visible / out of range)."""
    A = fk.link_transforms(np.radians(q_deg))["link7"]
    T_cb = np.linalg.inv(A @ X) @ Y
    obj = cc.object_points(spec)
    p = (T_cb[:3, :3] @ obj.T).T + T_cb[:3, 3]
    if np.any(p[:, 2] <= 0.05):
        return None
    uv = (K @ p.T).T
    uv = uv[:, :2] / uv[:, 2:]
    w, h = img_wh
    m = float(min(uv[:, 0].min(), uv[:, 1].min(), w - uv[:, 0].max(), h - uv[:, 1].max()))
    ctr = T_cb[:3, :3] @ np.array([(spec.cols - 1) * spec.square_m / 2, (spec.rows - 1) * spec.square_m / 2, 0]) + T_cb[:3, 3]
    dist = float(np.linalg.norm(ctr))
    tilt = float(np.degrees(np.arccos(min(1.0, abs(T_cb[2, 2])))))
    occluded = False
    if _MASK is not None and m > 0:
        # board outline (outer squares) must stay clear of the gripper
        import cv2
        s_ = spec.square_m
        h_ = 0.5 * s_
        outline = np.array([[-h_, -h_, 0], [(spec.cols - 1) * s_ + h_, -h_, 0], [(spec.cols - 1) * s_ + h_, (spec.rows - 1) * s_ + h_, 0], [-h_, (spec.rows - 1) * s_ + h_, 0]])
        po = (T_cb[:3, :3] @ outline.T).T + T_cb[:3, 3]
        uvo = (K @ po.T).T
        uvo = (uvo[:, :2] / uvo[:, 2:]).astype(np.int32)
        poly = np.zeros(_MASK.shape, np.uint8)
        cv2.fillConvexPoly(poly, uvo, 1)
        occluded = bool(np.any(poly.astype(bool) & _MASK))
    return {"margin_px": m, "dist_m": dist, "tilt_deg": tilt, "T_cam_board": T_cb, "occluded": occluded,
            "ok": m >= margin_px and not occluded}


def generate(seeds_deg, fk, X, Y, K, spec, limits_deg, *, n_target=24, n_cand=20000, seed=0,
             dist_range=(0.25, 0.50), max_tilt=40.0, j7_max_deg=None, wide=False) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    lim = np.asarray(limits_deg, float)
    cands = []
    seeds = [np.asarray(s, float) for s in seeds_deg]
    for k in range(n_cand):
        q = seeds[k % len(seeds)].copy()
        q[:3] += rng.uniform(-6, 6, 3) if not wide else np.r_[rng.uniform(-6, 6), rng.uniform(-12, 12, 2)]
        q[3] += rng.uniform(-10, 10) if not wide else rng.uniform(-18, 18)
        q[4] += rng.uniform(-30, 30)
        q[5] += rng.uniform(-25, 25)
        q[6] += rng.uniform(-55, 0)
        if j7_max_deg is not None:
            q[6] = min(q[6], j7_max_deg)
        if np.any(q < lim[:, 0] + 3.0) or np.any(q > lim[:, 1] - 3.0):
            continue
        v = predict_view(q, fk, X, Y, K, spec)
        if v is None or not v["ok"] or not (dist_range[0] <= v["dist_m"] <= dist_range[1]) or v["tilt_deg"] > max_tilt:
            continue
        cands.append((q, v["T_cam_board"]))
    if not cands:
        return []
    # Greedy farthest-point selection on camera orientation (+ a little position), for rotation diversity
    def dist(a, b):
        ra = cc.rot_angle_deg(a[1][:3, :3] @ b[1][:3, :3].T)
        return ra + 100.0 * float(np.linalg.norm(a[1][:3, 3] - b[1][:3, 3]))
    chosen = [cands[0]]
    dmin = np.array([dist(c, chosen[0]) for c in cands])
    while len(chosen) < min(n_target, len(cands)):
        i = int(np.argmax(dmin))
        chosen.append(cands[i])
        dmin = np.minimum(dmin, [dist(c, cands[i]) for c in cands])
    # Nearest-neighbour ordering in joint space (keeps legs short)
    rest = [c[0] for c in chosen]
    order = [rest.pop(0)]
    while rest:
        j = int(np.argmin([np.max(np.abs(r - order[-1])) for r in rest]))
        order.append(rest.pop(j))
    return order


def main(argv: list[str] | None = None) -> int:
    from realstack.apps import gravity_check as gc
    from realstack.config.calib import load_joint_limits, load_safe_home
    from realstack.config.loader import load_profile
    from realstack.dynamics.gravity import GravityModel, default_urdf_path

    ap = argparse.ArgumentParser(prog="calib_auto", description=__doc__.split("\n")[0])
    ap.add_argument("--profile", default="bench_ref")
    ap.add_argument("--calib", required=True, help="calib_chain report.json giving T_flange_wrist / T_base_board (current board)")
    ap.add_argument("--intr-wrist", required=True)
    ap.add_argument("--seeds", nargs="+", required=True, help="calib_chain samples.json files (teleop poses with the board in view)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--min-poses", type=int, default=12)
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--settle", type=float, default=1.5)
    ap.add_argument("--sample-s", type=float, default=1.2)
    ap.add_argument("--tol-deg", type=float, default=1.0)
    ap.add_argument("--move-timeout", type=float, default=60.0)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--fake", action="store_true", help="dry run with the fake arm + fake cameras (no hardware)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--occlusion-mask", default=None, help="PNG, nonzero = wrist pixels hidden by the gripper")
    ap.add_argument("--wide", action="store_true", help="larger j2/j3/j4 perturbations (joint-offset identifiability)")
    a = ap.parse_args(argv)
    say = print
    spec = cc.ChessboardSpec(8, 6, 0.038)
    if a.occlusion_mask:
        import cv2
        global _MASK
        _MASK = cv2.imread(a.occlusion_mask, cv2.IMREAD_GRAYSCALE) > 0
    rep = _load_json(a.calib)
    X, Y = np.asarray(rep["T_flange_wrist"], float), np.asarray(rep["T_base_board"], float)
    K = np.asarray(_load_json(a.intr_wrist)["K"], float)
    fk = GravityModel.from_urdf(default_urdf_path(), payload=None)
    profile = load_profile(a.profile, [])
    limits_rad = np.asarray(load_joint_limits(profile.safety.joint_limits_file), float)
    q_home_rad, _ = load_safe_home(profile.safe_home_file)
    q_home_rad = np.asarray(q_home_rad, float)[:7]

    seeds = []
    for f in a.seeds:
        for s in _load_json(f):
            v = predict_view(s["q_deg"], fk, X, Y, K, spec)
            if v is not None and v["margin_px"] > 0:
                seeds.append(np.asarray(s["q_deg"], float))
    say(f"[calib_auto] {len(seeds)} seed poses with the board predicted in view")
    if not seeds:
        return 2
    poses_deg = generate(seeds, fk, X, Y, K, spec, np.degrees(limits_rad), n_target=a.n, seed=a.seed, wide=a.wide)
    if len(poses_deg) < a.min_poses:
        say(f"[calib_auto] only {len(poses_deg)} poses pass the view filter; not running")
        return 2
    poses = [gc.PoseSpec("SAFE_HOME", q_home_rad.copy(), {})] + [
        gc.PoseSpec(f"c{i:02d}", np.radians(q), {"source": "calib_auto"}) for i, q in enumerate(poses_deg)]
    probs = gc.validate_poses(poses, q_home_rad, limits_rad, direct_max_deg=25.0)
    if probs:
        say("[calib_auto] plan fails the gravity_check safety checks; dropping the offending poses:\n  " + "\n  ".join(probs[:20]))
        bad = {p.split(":")[0].replace("行程 -> ", "").strip() for p in probs}
        poses = [poses[0]] + [p for p in poses[1:] if p.name not in bad]
        probs = gc.validate_poses(poses, q_home_rad, limits_rad, direct_max_deg=25.0)
        if probs or len(poses) < a.min_poses + 1:
            say("[calib_auto] still failing / too few poses after dropping; not running:\n  " + "\n  ".join(probs[:20]))
            return 2
    legs = gc.plan_legs(poses, 25.0)
    n_home = sum(1 for lg in legs if lg.pose_index is None)
    say(f"[calib_auto] plan: {len(poses) - 1} poses, {len(legs)} legs ({n_home} via SAFE_HOME), speed {a.speed}%")
    for p in poses[1:]:
        v = predict_view(np.degrees(p.q), fk, X, Y, K, spec)
        say(f"  {p.name} q={np.round(np.degrees(p.q), 1).tolist()}  dist {v['dist_m']:.2f} m  tilt {v['tilt_deg']:.0f}  "
            f"margin {v['margin_px']:.0f}px")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "plan.json").write_text(json.dumps({"poses_deg": [np.degrees(p.q).tolist() for p in poses],
                                                 "names": [p.name for p in poses], "calib": a.calib}, indent=1))
    if a.plan_only:
        say("[calib_auto] --plan-only: not connecting to the arm")
        return 0

    # ---- real run
    from realstack.control.home import HomeMover
    from realstack.core.clock import MonotonicClock
    from realstack.hw.cameras.factory import make_cameras
    import cv2
    clock = MonotonicClock()
    if a.fake:
        import realstack.hw.fake.camera  # noqa: F401  registers "fake"
    cams = make_cameras(profile.hardware, clock, **({"kind": "fake"} if a.fake else {"source": "service"}))
    for c in cams.values():
        c.open()
    ep = a.out / "episode_0"
    dj = ep / "arm" / "jointState" / "puppet"
    dc = {n: ep / "camera" / "color" / f"cam_{n}" for n in ("wrist", "high")}
    for d in (dj, *dc.values()):
        d.mkdir(parents=True, exist_ok=True)
    sess = (gc._DirectSession(*gc._fake_hw(q_home_rad, None, clock)) if a.fake else gc._real_session(profile, clock))
    status = "ok"
    with sess as s:
        arm = s.arm
        q_now = np.asarray(arm.read().q, float)
        first = gc.path_problems(q_now, q_home_rad)
        if first:
            say("[calib_auto] path from the current pose to SAFE_HOME fails the height check; not moving:\n  " + "\n  ".join(first))
            return 2
        arm.set_speed_percent(int(a.speed))
        moving = False
        try:
            k = 0
            for leg in legs + [gc.Leg(q_home_rad, "SAFE_HOME (end)", None)]:
                say(f"[calib_auto] -> {leg.label}")
                moving = True
                res = HomeMover(arm, None, 0.0, clock, tol_rad=math.radians(a.tol_deg), timeout_s=a.move_timeout).go(leg.target, None)
                moving = False
                if not res.reached:
                    say(f"[calib_auto] not reached: {leg.label}, max err {math.degrees(res.max_err_rad):.2f} deg; freezing")
                    gc._freeze(arm, say)
                    status = "timeout"
                    break
                if leg.pose_index is None or leg.pose_index == 0:
                    continue
                k += 1
                clock.sleep_until(clock.now() + a.settle)
                t0 = clock.now()
                got = {}
                while clock.now() - t0 < a.sample_s:
                    t = clock.now()
                    q = np.asarray(arm.read().q, float)
                    (dj / f"{t:.6f}.json").write_text(json.dumps({"position": np.degrees(q).tolist() + [0.0]}))
                    if clock.now() - t0 > 0.3:
                        for n, cam in cams.items():
                            if n in got:
                                continue
                            try:
                                fr = cam.read()
                            except Exception:  # noqa: BLE001
                                continue
                            if fr.t_capture >= t0:
                                got[n] = fr
                                cv2.imwrite(str(dc[n] / f"{fr.t_capture:.6f}.jpg"),
                                            cv2.cvtColor(fr.value.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 100])
                    clock.sleep_until(t + 0.05)
                say(f"[calib_auto]   [{k}/{len(poses) - 1}] {leg.label}: q={np.round(np.degrees(q), 2).tolist()} "
                    f"frames {sorted(got)}")
                # gap in the joint stream so windows stay separate for calib_chain
        except KeyboardInterrupt:
            if moving:
                gc._freeze(arm, say)
            status = "interrupted"
        finally:
            try:
                arm.set_speed_percent(int(profile.hardware.speed_percent))
            except Exception as e:  # noqa: BLE001
                say(f"[calib_auto] restoring speed failed: {e!r}")
            for c in cams.values():
                try:
                    c.close()
                except Exception:  # noqa: BLE001
                    pass
    say(f"[calib_auto] done ({status}); data in {ep}")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())

"""`python -m realstack.apps.calib_chain`: offline closed-chain calibration from a collect recording (6a, 2026-11-16).

Capture (czj option B): the operator moves the arm with the master arm (collect_linkage, firmware linkage, software
read-only) and holds it still for >= ~1.5 s at each pose. Record with
    python -m realstack collect --profile collect_linkage --set collect.writer=agilex_raw8 --dataset-dir <dir>
This tool reads one episode directory (arm/jointState/puppet/*.json + camera/color/{cam_high,cam_wrist}/*.jpg):
  1. Finds stationary segments from the follower joints and takes one wrist + one high frame inside each.
  2. Detects the chessboard and runs the flip layers (frame tracking across the wrist stream, then motion consistency).
  3. Solves the chain (chessboard_chain.solve_chain) and writes report.json, samples.json and review/*.jpg
     (origin = red dot, x axis = red arrow, y axis = green arrow; both cameras must put the origin on the SAME physical corner).
Intrinsics: --intr-wrist / --intr-high JSON {"K": 3x3, "dist": [5]}; or --fit-wrist-intrinsics (from this recording) and
--fit-high-intrinsics <episode dir with a hand-held board sequence>. Manual fixes: --flip-high, --flip-wrist-ref,
--flip-wrist i,j (sample indices from the report), --drop i,j.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from realstack.perception import chessboard_chain as cc
from realstack.perception import handeye as he


def _stamped(d: Path, ext: str) -> list[tuple[float, Path]]:
    out = []
    for p in d.glob(f"*{ext}"):
        try:
            out.append((float(p.stem), p))
        except ValueError:
            pass
    return sorted(out)


def load_episode(ep: Path) -> dict:
    j = _stamped(ep / "arm" / "jointState" / "puppet", ".json")
    if not j:
        raise SystemExit(f"[calib] {ep}: no puppet joints")
    t = np.array([x[0] for x in j])
    q = np.array([json.loads(p.read_text())["position"][:7] for _, p in j], float)   # deg
    cams = {c: _stamped(ep / "camera" / "color" / c, ".jpg") for c in ("cam_wrist", "cam_high")}
    for c, v in cams.items():
        if not v:
            raise SystemExit(f"[calib] {ep}: no {c} images")
    return {"t": t, "q_deg": q, "cams": cams}


def stationary_segments(t: np.ndarray, q_deg: np.ndarray, *, min_hold_s: float, tol_deg: float) -> list[tuple[float, float]]:
    """Maximal windows where every joint stays within tol_deg of the window start and the window lasts >= min_hold_s."""
    segs, i, n = [], 0, len(t)
    while i < n:
        j = i
        while j + 1 < n and np.max(np.abs(q_deg[j + 1] - q_deg[i])) <= tol_deg:
            j += 1
        if t[j] - t[i] >= min_hold_s:
            segs.append((float(t[i]), float(t[j])))
            i = j + 1
        else:
            i += 1
    return segs


def _nearest(stream: list[tuple[float, Path]], t0: float, t1: float, at: float):
    cand = [(abs(ts - at), ts, p) for ts, p in stream if t0 <= ts <= t1]
    return min(cand)[1:] if cand else None


def _load_intr(path: str | None) -> dict | None:
    if not path:
        return None
    d = json.loads(Path(path).read_text())
    return {"K": np.asarray(d["K"], float), "dist": np.asarray(d.get("dist", [0] * 5), float), "source": str(path)}


def _imread(p: Path):
    import cv2
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


def _draw(img, corners, spec: cc.ChessboardSpec, label: str):
    import cv2
    out = img.copy()
    cv2.drawChessboardCorners(out, spec.size, corners.reshape(-1, 1, 2).astype(np.float32), True)
    o, x, y = corners[0], corners[1], corners[spec.cols]
    cv2.circle(out, tuple(int(v) for v in o), 9, (0, 0, 255), -1)
    cv2.arrowedLine(out, tuple(int(v) for v in o), tuple(int(v) for v in o + 3 * (x - o)), (0, 0, 255), 3)
    cv2.arrowedLine(out, tuple(int(v) for v in o), tuple(int(v) for v in o + 3 * (y - o)), (0, 255, 0), 3)
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


def _ints(s: str | None) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()] if s else []


def _tracked_wrist_orders(stream, spec, t_targets, stride: int, say) -> dict[float, str]:
    """Layer 1: run the tracker over the wrist stream (every `stride` frames) -> per target timestamp:
    "same"/"reversed" relative to the first tracked frame's order, or "lost"."""
    tr = cc.FlipTracker(max_gap_s=0.5)
    ref_first = None
    result, targets = {}, set(t_targets)
    chain_ok = False
    for k, (ts, p) in enumerate(stream):
        if k % stride and ts not in targets:
            continue
        c = cc.detect_corners(_imread(p), spec)
        if c is None:
            continue
        cano, st = tr.update(c, ts)
        if st == "init":
            ref_first, chain_ok = cano, True
        elif st == "lost":
            chain_ok = False
            tr.reset()
            tr.update(c, ts)
        if ts in targets:
            result[ts] = (("reversed" if np.linalg.norm(cano[0] - c[0]) > 1e-6 else "same") if chain_ok else "lost")
    del ref_first
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m realstack calib-chain", description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path, nargs="+",
                    help="episode dir(s), or a parent dir containing episode_* (all are merged)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cols", type=int, default=8, help="inner corners per row (default 8)")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column (default 6)")
    ap.add_argument("--square", type=float, default=0.038, help="square size in metres, MEASURED (default 0.038)")
    ap.add_argument("--min-hold", type=float, default=1.2, help="minimum stationary seconds per sample")
    ap.add_argument("--tol-deg", type=float, default=0.05, help="max joint drift within a stationary window (deg)")
    ap.add_argument("--settle", type=float, default=0.4, help="skip this long after a window starts (camera latency)")
    ap.add_argument("--intr-wrist")
    ap.add_argument("--intr-high")
    ap.add_argument("--fit-wrist-intrinsics", action="store_true")
    ap.add_argument("--fit-high-intrinsics", type=Path, default=None, metavar="EPISODE_DIR")
    ap.add_argument("--flip-high", action="store_true")
    ap.add_argument("--flip-wrist-ref", action="store_true")
    ap.add_argument("--flip-wrist", default=None, help="force-flip these sample indices (after automatic resolution)")
    ap.add_argument("--drop", default=None, help="drop these sample indices")
    ap.add_argument("--track-stride", type=int, default=3)
    ap.add_argument("--method", default="PARK")
    ap.add_argument("--dedupe-deg", type=float, default=0.3, help="windows whose joints differ less than this are one pose")
    a = ap.parse_args(argv)
    say = print
    spec = cc.ChessboardSpec(a.cols, a.rows, a.square)
    eps: list[Path] = []
    for e in a.episode:
        kids = sorted((d for d in e.glob("episode_*") if d.is_dir()), key=lambda d: int(d.name.split("_")[-1]))             if not (e / "arm").exists() else []
        eps += kids or [e]
    out = a.out or (eps[0].parent / f"calib_chain_{time.strftime('%Y%m%d_%H%M%S')}")
    (out / "review").mkdir(parents=True, exist_ok=True)

    from realstack.dynamics.gravity import GravityModel, default_urdf_path
    fk = GravityModel.from_urdf(default_urdf_path(), payload=None)

    samples, episodes = [], {}
    for k, epdir in enumerate(eps):
        ep = load_episode(epdir)
        episodes[k] = ep
        segs = stationary_segments(ep["t"], ep["q_deg"], min_hold_s=a.min_hold, tol_deg=a.tol_deg)
        for (t0, t1) in segs:
            lo = t0 + a.settle
            if lo >= t1:
                continue
            mid = 0.5 * (lo + t1)
            w = _nearest(ep["cams"]["cam_wrist"], lo, t1, mid)
            h = _nearest(ep["cams"]["cam_high"], lo, t1, mid)
            if w is None or h is None:
                continue
            sel = (ep["t"] >= lo) & (ep["t"] <= t1)
            q_deg = ep["q_deg"][sel].mean(axis=0)
            samples.append({"episode": str(epdir), "ep_idx": k, "window": [t0, t1], "t_wrist": w[0], "t_high": h[0],
                            "wrist": w[1], "high": h[1], "q_deg": q_deg,
                            "T_base_flange": fk.link_transforms(np.radians(q_deg))["link7"]})
    say(f"[calib] {len(eps)} episode(s), {len(samples)} stationary windows (>= {a.min_hold}s, drift <= {a.tol_deg} deg)")
    # De-duplicate: the same pose split into several windows by tiny drift, or repeated across episodes
    kept = []
    for s_ in sorted(samples, key=lambda x: -(x["window"][1] - x["window"][0])):
        if all(np.max(np.abs(s_["q_deg"] - k_["q_deg"])) >= a.dedupe_deg for k_ in kept):
            kept.append(s_)
    samples = sorted(kept, key=lambda x: (x["ep_idx"], x["window"][0]))
    say(f"[calib] {len(samples)} distinct poses")

    # Detection
    for s in samples:
        s["c_wrist"] = cc.detect_corners(_imread(s["wrist"]), spec)
        s["c_high"] = cc.detect_corners(_imread(s["high"]), spec)
    miss = [i for i, s in enumerate(samples) if s["c_wrist"] is None]
    if miss:
        say(f"[calib] wrist board not fully detected in samples {miss} (dropped)")
    samples = [s for s in samples if s["c_wrist"] is not None]
    # --drop uses the indices printed in report.json / review images (after the detection filter)
    for i in sorted(_ints(a.drop), reverse=True):
        if 0 <= i < len(samples):
            samples.pop(i)
    nh = [i for i, s in enumerate(samples) if s["c_high"] is None]
    if nh:
        say(f"[calib] high camera did not see the full board in samples {nh} (used for the wrist solve only)")
    if len(samples) < 3:
        say("[calib] fewer than 3 usable samples; nothing to solve")
        return 2

    # Intrinsics
    intr_w, intr_h = _load_intr(a.intr_wrist), _load_intr(a.intr_high)
    report: dict = {"episodes": [str(e) for e in eps], "spec": vars(spec) | {"symmetric_180": spec.symmetric_180},
                    "n_samples": len(samples)}
    if a.fit_wrist_intrinsics:
        stream = [x for e in episodes.values() for x in e["cams"]["cam_wrist"]]
        picks = [stream[k][1] for k in range(0, len(stream), max(1, len(stream) // 80))]
        sets = [c for c in (cc.detect_corners(_imread(p), spec) for p in picks) if c is not None]
        sets += [s["c_wrist"] for s in samples]
        r = cc.calibrate_intrinsics(sets, (640, 480), spec)
        intr_w = {"K": np.asarray(r["K"]), "dist": np.asarray(r["dist"]), "source": "fit_wrist_intrinsics"}
        report["wrist_intrinsics_fit"] = r
        say(f"[calib] wrist intrinsics: rms {r['rms_px']:.3f}px from {r['n_images']} images")
    if a.fit_high_intrinsics is not None:
        d_h = a.fit_high_intrinsics
        hs = (_stamped(d_h / "camera" / "color" / "cam_high", ".jpg") if (d_h / "camera").exists()
              else _stamped(d_h, ".png") + _stamped(d_h, ".jpg"))    # plain folder from calib_preview --save-dir
        picks = [hs[k][1] for k in range(0, len(hs), max(1, len(hs) // 60))]
        sets = [c for c in (cc.detect_corners(_imread(p), spec) for p in picks) if c is not None]
        r = cc.calibrate_intrinsics(sets, (640, 480), spec)
        intr_h = {"K": np.asarray(r["K"]), "dist": np.asarray(r["dist"]), "source": "fit_high_intrinsics"}
        report["high_intrinsics_fit"] = r
        say(f"[calib] high intrinsics: rms {r['rms_px']:.3f}px from {r['n_images']} images")
    if intr_w is None:
        say("[calib] wrist intrinsics missing: give --intr-wrist or --fit-wrist-intrinsics")
        return 2
    if intr_h is None:
        say("[calib] no high intrinsics: solving the wrist (eye-in-hand) only; T_base_high needs --intr-high/--fit-high-intrinsics")
    report["intrinsics_source"] = {"wrist": intr_w["source"], "high": None if intr_h is None else intr_h["source"]}

    # High camera: static, canonical order = first sample's (or its reverse with --flip-high); align the rest by displacement
    hs_ = [s for s in samples if s["c_high"] is not None]
    if not hs_:
        intr_h = None
    ref_h = None if not hs_ else (hs_[0]["c_high"][::-1].copy() if a.flip_high else hs_[0]["c_high"])
    for s in samples:
        c = s["c_high"]
        if c is None:
            s["high_move_px"] = None
            continue
        s["c_high"] = c if np.mean(np.linalg.norm(c - ref_h, axis=1)) <= np.mean(np.linalg.norm(c[::-1] - ref_h, axis=1)) else c[::-1].copy()
        s["high_move_px"] = float(np.mean(np.linalg.norm(s["c_high"] - ref_h, axis=1)))
    # Wrist poses (raw order), then layer 1 (tracking) and layer 2 (motion consistency)
    if a.flip_wrist_ref:
        samples[0]["c_wrist"] = samples[0]["c_wrist"][::-1].copy()
    for s in samples:
        s["P_wrist"] = cc.pose_from_corners(s["c_wrist"], intr_w["K"], intr_w["dist"], spec)
        s["P_high"] = (None if intr_h is None or s["c_high"] is None
                       else cc.pose_from_corners(s["c_high"], intr_h["K"], intr_h["dist"], spec))
    track = {}
    for k, e in episodes.items():
        ts_k = [s["t_wrist"] for s in samples if s["ep_idx"] == k]
        if len(ts_k) >= 2:
            track.update({(k, t_): v for t_, v in _tracked_wrist_orders(e["cams"]["cam_wrist"], spec, ts_k,
                                                                          a.track_stride, say).items()})
    Fs = [s["T_base_flange"] for s in samples]
    res = cc.resolve_flips([s["P_wrist"]["T_cam_board"] for s in samples], Fs, spec)
    forced = set(_ints(a.flip_wrist))
    F = cc.flip_matrix(spec)
    Tw = [T @ F if i in forced else T for i, T in enumerate(res["T_cam_board"])]
    flip_final = [f ^ (i in forced) for i, f in enumerate(res["flip"])]
    # Layer-1 vs layer-2 agreement, only between samples of the same episode (tracking does not cross recordings)
    disagree = []
    for k in episodes:
        idx = [i for i, s in enumerate(samples) if s["ep_idx"] == k]
        for i in idx[1:]:
            t0_, ti_ = track.get((k, samples[idx[0]]["t_wrist"]), "lost"), track.get((k, samples[i]["t_wrist"]), "lost")
            if "lost" in (t0_, ti_):
                continue
            if (ti_ != t0_) != (res["flip"][i] != res["flip"][idx[0]]):
                disagree.append(i)
    sol = cc.solve_chain(Fs, Tw, None, method=a.method, loo=True)
    hidx = [i for i, s in enumerate(samples) if s["P_high"] is not None]
    if intr_h is not None and hidx:
        sub = cc.solve_chain([Fs[i] for i in hidx], [Tw[i] for i in hidx], [samples[i]["P_high"]["T_cam_board"] for i in hidx],
                             method=a.method, loo=False) if len(hidx) >= 3 else None
        if sub is not None:
            # keep the all-sample wrist solve; recompute the high link with it on the visible subset
            X_all = sol["wrist"]["T"]
            per = [Fs[i] @ X_all @ Tw[i] @ he._inv(samples[i]["P_high"]["T_cam_board"]) for i in hidx]
            T_bh = he._mean_pose(per)
            dt = [he._pose_diff(P_, T_bh) for P_ in per]
            sol["high"] = {"T": T_bh, "samples": hidx, "per_sample_mm": [d[0] for d in dt],
                           "per_sample_deg": [d[1] for d in dt], "spread_mm": he._stats([d[0] for d in dt]),
                           "spread_deg": he._stats([d[1] for d in dt])}

    # Review images (wrist drawn in the FINAL order)
    for i, s in enumerate(samples):
        import cv2
        cw = s["c_wrist"][::-1].copy() if flip_final[i] else s["c_wrist"]
        cv2.imwrite(str(out / "review" / f"s{i:02d}_wrist.jpg"),
                    _draw(_imread(s["wrist"]), cw, spec, f"s{i} wrist{' FLIPPED' if flip_final[i] else ''}"))
        if s["c_high"] is not None:
            cv2.imwrite(str(out / "review" / f"s{i:02d}_high.jpg"), _draw(_imread(s["high"]), s["c_high"], spec, f"s{i} high"))

    def _clean(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, dict):
            return {k: _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, Path):
            return str(x)
        return x
    report.update({
        "flip": {"auto": res["flip"], "forced": sorted(forced), "final": flip_final, "unsure": res["unsure"],
                 "pair_bad": res["pair_bad"], "tracking_disagrees": disagree,
                 "tracking_status": [track.get((s["ep_idx"], s["t_wrist"]), "lost") for s in samples]},
        "reprojection_px": {"wrist": [s["P_wrist"]["reprojection_rms_px"] for s in samples],
                            "high": [None if s["P_high"] is None else s["P_high"]["reprojection_rms_px"] for s in samples]},
        "high_board_motion_px": [s["high_move_px"] for s in samples],
        "T_flange_wrist": sol["wrist"]["T"], "T_base_board": sol["wrist"].get("T_other"),
        "wrist_solve": {k: v for k, v in sol["wrist"].items() if k not in ("T", "T_other")},
        "T_base_high": None if sol["high"] is None else sol["high"]["T"],
        "high_solve": None if sol["high"] is None else {k: v for k, v in sol["high"].items() if k != "T"},
    })
    (out / "report.json").write_text(json.dumps(_clean(report), indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "samples.json").write_text(json.dumps(_clean([{k: v for k, v in s.items() if k not in ("c_wrist", "c_high")}
                                                         for s in samples]), indent=1), encoding="utf-8")

    w = sol["wrist"]
    say(f"[calib] wrist X = T_flange_wrist: t = {np.round(w['T'][:3, 3] * 1000, 1)} mm")
    if "residual_translation_mm" in w:
        say(f"[calib]   chain residual median/p95: {w['residual_translation_mm']['median']:.2f}/"
            f"{w['residual_translation_mm']['p95']:.2f} mm, {w['residual_rotation_deg']['median']:.3f}/"
            f"{w['residual_rotation_deg']['p95']:.3f} deg; LOO p95 {w.get('loo_change_translation_mm', {}).get('p95', float('nan')):.2f} mm")
    if sol["high"] is not None:
        T = sol["high"]["T"]
        say(f"[calib] T_base_high: camera position in base = {np.round(T[:3, 3] * 1000, 0)} mm  "
            f"(check with a tape measure; a wrong cross-camera origin shows up here as a mirrored position)")
        say(f"[calib]   spread median/p95: {sol['high']['spread_mm']['median']:.2f}/{sol['high']['spread_mm']['p95']:.2f} mm")
    if res["unsure"] or res["pair_bad"] or disagree:
        say(f"[calib] CHECK flips: unsure {res['unsure']}, pair_bad {res['pair_bad']}, tracking disagrees {disagree}")
    say(f"[calib] report: {out / 'report.json'}; review images: {out / 'review'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

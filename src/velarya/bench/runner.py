"""Benchmark protocols + metrics.

Single-frame protocol: for every test frame and seed, the prior centre is truth + N(0, σ_prior) and the
attitude is what navigation would know (CK ∘ calibrated mount, optionally + noise). The head returns a
fix or stays silent. Scored in metres: error distribution, fix rate, *confident-wrong* rate (error
> gross threshold AND > 3σ claimed — the failure that crashes landers), and horizontal NEES (claimed
covariance honesty), all binned by altitude.

Sequence protocol: replay the truth trajectory through the ``TRNNavigator`` (IMU synthesised from the
truth with bias + noise, Doppler velocity + altimeter modelled from truth as v1 did), feeding the real
frames at their timestamps. Reports the nav error through the descent and at the last frame.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from velarya.bench.calibrate import CameraCalibration
from velarya.bench.dataset import BenchSequence
from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise
from velarya.geometry.se3 import exp_so3
from velarya.runtime.navigator import NavigatorConfig, TRNNavigator

DEFAULT_BINS = ((60, 500), (500, 1500), (1500, 4000), (4000, 15000))


@dataclass
class FrameResult:
    idx: int
    seed: int
    agl: float
    status: str  # "fix" | "silent" | "error"
    prior_err_h: float
    err_h: float = float("nan")
    sigma_h: float = float("nan")  # sqrt(max eigenvalue) of the claimed horizontal covariance
    nees_h: float = float("nan")
    diag: dict[str, Any] = field(default_factory=dict)


def run_single_frame(
    seq: BenchSequence,
    head: Callable,
    frame_idx: list[int],
    calib: CameraCalibration | None = None,
    *,
    prior_sigma_h: float = 150.0,
    prior_sigma_v: float = 10.0,
    att_sigma_rad: float = 0.0,
    seeds: int = 3,
    progress: Callable[[str], None] | None = None,
) -> list[FrameResult]:
    cam = seq.camera
    out: list[FrameResult] = []
    for i in frame_idx:
        f = seq.frames[i]
        img = calib.image(f.image, cam) if calib is not None else f.image
        R_nav = calib.attitude(f.R_wc_nav) if calib is not None else f.R_wc_nav
        for s in range(seeds):
            rng = np.random.default_rng(1000 * i + s)
            d = np.r_[rng.normal(0, prior_sigma_h, 2), rng.normal(0, prior_sigma_v)]
            C_prior = f.C_true + d
            cov_prior = np.diag([prior_sigma_h**2, prior_sigma_h**2, prior_sigma_v**2])
            R = R_nav @ exp_so3(rng.normal(0, att_sigma_rad, 3)) if att_sigma_rad > 0 else R_nav
            r = FrameResult(i, s, f.agl, "silent", float(np.linalg.norm(d[:2])))
            try:
                fix = head(img, R, C_prior, cov_prior)
            except Exception as e:  # noqa: BLE001 - a crashing head is a benchmark result, not a crash
                r.status = "error"
                r.diag = {"error": repr(e)[:200]}
                out.append(r)
                continue
            if fix is not None:
                e = np.asarray(fix.C[:2]) - f.C_true[:2]
                cxy = np.asarray(fix.cov)[:2, :2]
                r.status = "fix"
                r.err_h = float(np.linalg.norm(e))
                r.sigma_h = float(np.sqrt(np.max(np.linalg.eigvalsh(cxy))))
                try:
                    r.nees_h = float(e @ np.linalg.solve(cxy, e))
                except np.linalg.LinAlgError:
                    r.nees_h = float("inf")
                r.diag = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in fix.diag.items()}
            out.append(r)
        if progress:
            last = out[-1]
            progress(f"frame {i} agl {f.agl:7.0f} m  {last.status:6s} err {last.err_h:8.1f} m")
    return out


def _stats(err: np.ndarray) -> dict[str, float]:
    if len(err) == 0:
        return {"n_fix": 0}
    return {
        "n_fix": int(len(err)),
        "median_m": float(np.median(err)),
        "p90_m": float(np.percentile(err, 90)),
        "p95_m": float(np.percentile(err, 95)),
        "frac_lt10": float(np.mean(err < 10)),
        "frac_lt25": float(np.mean(err < 25)),
        "frac_lt50": float(np.mean(err < 50)),
    }


def summarize(results: list[FrameResult], *, gross_m: float = 50.0, bins=DEFAULT_BINS) -> dict[str, Any]:
    fixes = [r for r in results if r.status == "fix"]
    err = np.array([r.err_h for r in fixes])
    sig = np.array([r.sigma_h for r in fixes])
    nees = np.array([r.nees_h for r in fixes])
    confident_wrong = (err > gross_m) & (err > 3 * sig) if len(err) else np.zeros(0, bool)
    m: dict[str, Any] = {
        "n_trials": len(results),
        "fix_rate": len(fixes) / max(len(results), 1),
        "error_rate": float(np.mean([r.status == "error" for r in results])) if results else 0.0,
        "prior_median_m": float(np.median([r.prior_err_h for r in results])) if results else float("nan"),
        **_stats(err),
        "confident_wrong_rate": float(confident_wrong.mean()) if len(err) else float("nan"),
        "nees_h_mean": float(np.mean(nees[np.isfinite(nees)])) if len(nees) else float("nan"),
        "nees_h_median": float(np.median(nees)) if len(nees) else float("nan"),
        "nees_ideal": 2.0,
    }
    by = {}
    for lo, hi in bins:
        sel = [r for r in results if lo <= r.agl < hi]
        if not sel:
            continue
        e = np.array([r.err_h for r in sel if r.status == "fix"])
        by[f"{lo}-{hi}m"] = {"n": len(sel), "fix_rate": float(np.mean([r.status == "fix" for r in sel])), **_stats(e)}
    m["by_altitude"] = by
    return m


def results_table(results: list[FrameResult]) -> list[dict]:
    return [asdict(r) for r in results]


# ---------------------------------------------------------------------------------------------------
@dataclass
class SequenceConfig:
    prior_sigma_h: float = 150.0
    prior_sigma_v: float = 20.0
    accel_bias: tuple[float, float, float] = (0.03, -0.02, 0.04)
    accel_noise: float = 0.05
    velocity_sigma: float = 0.1  # TDS Doppler (M2020 had it)
    velocity_below_m: float = 4000.0
    velocity_every: int = 8
    altimeter_sigma: float = 1.0
    altimeter_every: int = 10
    vision_alt_window_m: tuple[float, float] = (60.0, 12000.0)
    map_tie_sigma_m: float = 0.0
    seed: int = 0


def run_sequence(
    seq: BenchSequence,
    head: Callable | None,
    calib: CameraCalibration | None = None,
    cfg: SequenceConfig | None = None,
) -> dict[str, Any]:
    """Replay the truth trajectory through the navigator with real frames at their timestamps."""
    cfg = cfg or SequenceConfig()
    if seq.t_truth is None or seq.P_truth is None or seq.V_truth is None:
        raise ValueError("sequence has no dense truth trajectory")
    t, P, V = seq.t_truth, seq.P_truth, seq.V_truth
    dt = float(np.median(np.diff(t)))
    A = np.gradient(V, dt, axis=0)
    Fsp = A + np.array([0.0, 0.0, MARS_G])  # body == nav (attitude supplied per frame from CK)
    rng = np.random.default_rng(cfg.seed)
    p0 = P[0] + np.r_[rng.normal(0, cfg.prior_sigma_h, 2), rng.normal(0, cfg.prior_sigma_v)]
    ins = ErrorStateINS(
        p=p0, v=V[0] + rng.normal(0, 2.0, 3), q=np.array([1.0, 0, 0, 0]),
        P=np.diag([cfg.prior_sigma_h**2] * 2 + [cfg.prior_sigma_v**2] + [2.0**2] * 3 + [0.01**2] * 3
                  + [0.05**2] * 3 + [1e-4**2] * 3),
        noise=IMUNoise(accel_noise=cfg.accel_noise),
    )
    nav = TRNNavigator(ins, head, NavigatorConfig(vision_alt_window_m=cfg.vision_alt_window_m, map_tie_sigma_m=cfg.map_tie_sigma_m))
    ba = np.asarray(cfg.accel_bias)
    cam = seq.camera
    frames = sorted(range(len(seq.frames)), key=lambda i: seq.frames[i].t)
    fi = 0
    track = []
    for k in range(1, len(t)):
        nav.imu(Fsp[k] + ba + rng.normal(0, cfg.accel_noise, 3), np.zeros(3), dt)
        if k % 10 == 0 or k == 1:  # terrain height under the true position (not a fixed reference height)
            try:
                gz = float(seq.terrain.height(np.array(P[k, 0]), np.array(P[k, 1])))
            except Exception:  # noqa: BLE001
                gz = seq.frames[0].ground_z if seq.frames else 0.0
        agl = P[k, 2] - gz
        if agl < cfg.velocity_below_m and k % cfg.velocity_every == 0:
            nav.velocity(V[k] + rng.normal(0, cfg.velocity_sigma, 3), np.eye(3) * cfg.velocity_sigma**2)
        if k % cfg.altimeter_every == 0:
            nav.altimeter(P[k, 2] + rng.normal(0, cfg.altimeter_sigma), cfg.altimeter_sigma)
        while fi < len(frames) and seq.frames[frames[fi]].t <= t[k]:
            f = seq.frames[frames[fi]]
            fi += 1
            if head is None:
                continue
            img = calib.image(f.image, cam) if calib is not None else f.image
            R = calib.attitude(f.R_wc_nav) if calib is not None else f.R_wc_nav
            ev = nav.image(img, R_wc=R)
            ev_err = float(np.linalg.norm(ev.fix.C[:2] - f.C_true[:2])) if ev.fix is not None else float("nan")
            track.append({"t": float(t[k]), "agl": float(agl), "accepted": ev.accepted, "reason": ev.reason,
                          "fix_err_h": ev_err, "nav_err_h": float(np.linalg.norm(ins.p[:2] - P[k, :2])),
                          # detail for the navigation demo
                          "frame": int(frames[fi - 1]), "prior_xyz": ev.prior_C.tolist(),
                          "fix_xy": None if ev.fix is None else np.asarray(ev.fix.C[:2]).tolist(),
                          "fix_cov": None if ev.fix is None else np.asarray(ev.fix.cov)[:2, :2].tolist(),
                          "est_xyz": ins.p.tolist(), "truth_xyz": P[k].tolist(), "P_xy": ins.P[:2, :2].tolist()})
        if k % 10 == 0:
            e = ins.p[:2] - P[k, :2]
            track.append({"t": float(t[k]), "agl": float(agl), "nav_err_h": float(np.linalg.norm(e)),
                          "sigma_h": float(np.sqrt(max(ins.P[0, 0], ins.P[1, 1]))),
                          "nees_h": float(e @ np.linalg.solve(ins.P[:2, :2], e)),
                          "est_xyz": ins.p.tolist(), "truth_xyz": P[k].tolist(), "P_xy": ins.P[:2, :2].tolist()})
    navs = [r for r in track if "sigma_h" in r]
    term = [r["nav_err_h"] for r in navs if r["agl"] < 2000]
    vis = [r for r in track if "accepted" in r]
    final = navs[-1] if navs else {}
    return {
        "vision_attempts": len(vis),
        "vision_accepted": int(sum(r["accepted"] for r in vis)),
        "terminal_median_m": float(np.median(term)) if term else float("nan"),
        "terminal_p90_m": float(np.percentile(term, 90)) if term else float("nan"),
        "final_err_h_m": final.get("nav_err_h", float("nan")),
        "final_sigma_h_m": final.get("sigma_h", float("nan")),
        "terminal_nees_h_mean": float(np.mean([r["nees_h"] for r in navs if r["agl"] < 2000])) if term else float("nan"),
        "track": track,
    }

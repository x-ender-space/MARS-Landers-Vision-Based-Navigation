"""Closed-loop powered-descent Monte-Carlo (port of v1 ``scripts/montecarlo_edl.py`` onto the runtime).

Same dynamics/guidance/propulsion/dispersions as v1 so results are comparable; the differences are
(1) the estimator is ``TRNNavigator`` (FDIR + χ² gates + sensor isolation, the code that would fly),
(2) vision fixes come from a ``VisionErrorModel`` (v1 Gaussian or the real-benchmark empirical model),
(3) statistics add estimator honesty (final horizontal NEES) next to the landing ellipse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_mult, quat_to_rot
from velarya.landing.guidance import choose_aimpoint, target_miss, zem_zev_accel
from velarya.landing.propulsion import Propulsion
from velarya.montecarlo.vision_models import VisionErrorModel
from velarya.runtime.navigator import NavigatorConfig, TRNNavigator, VisionFix

G = np.array([0.0, 0.0, -MARS_G])


@dataclass
class Dispersions:
    handover_nav_sigma_h: float = 60.0
    handover_nav_sigma_v: float = 15.0
    pos_sigma_h: float = 120.0
    alt0: float = 2000.0
    alt0_sigma: float = 80.0
    vel_sigma_h: float = 8.0
    vz0: float = -90.0
    imu_degraded_p: float = 0.15
    vision_outage_p: float = 0.05
    marconi_ok_p: float = 0.90
    target_hazard_p: float = 0.30
    budget_m: float = 50.0
    vision_alt: tuple[float, float] = (250.0, 4000.0)
    use_marconi: bool = True  # v1 included ESA MARCONI ranging (future infrastructure)


class _ModelHead:
    """Vision head driven by an error model + the current truth (Monte-Carlo only)."""

    name = "mc_vision"

    def __init__(self, model: VisionErrorModel, rng: np.random.Generator):
        self.model = model
        self.rng = rng
        self.truth = np.zeros(3)
        self.agl = 0.0

    def __call__(self, image, R_wc, C_prior, cov_prior):
        s = self.model.sample(self.rng, self.agl)
        if not s.ok:
            return None
        C = np.array([self.truth[0] + s.err_xy[0], self.truth[1] + s.err_xy[1], self.truth[2]])
        return VisionFix(C, np.diag([s.sigma**2, s.sigma**2, 1e6]), "mc")


def run_trial(seed: int, vision: VisionErrorModel, disp: Dispersions | None = None) -> dict:
    d = disp or Dispersions()
    rng = np.random.default_rng(seed)
    nav_err0 = np.r_[rng.normal(0, d.handover_nav_sigma_h, 2), rng.normal(0, d.handover_nav_sigma_v)]
    p_t = np.array([rng.normal(0, d.pos_sigma_h), rng.normal(0, d.pos_sigma_h), d.alt0 + rng.normal(0, d.alt0_sigma)])
    v_t = np.array([rng.normal(0, d.vel_sigma_h), rng.normal(0, d.vel_sigma_h), d.vz0 + rng.normal(0, 8)])
    q_t = np.array([1.0, 0, 0, 0])
    w_body = rng.normal(0, 0.002, 3)
    ba = rng.normal(0, 0.04, 3)
    bg = rng.normal(0, 1.5e-3, 3)
    imu_degraded = rng.random() < d.imu_degraded_p
    an, gn = 0.02 * (3 if imu_degraded else 1), 0.0015 * (3 if imu_degraded else 1)
    prop = Propulsion(1100.0, 400.0 * rng.uniform(0.9, 1.1), 220.0 * rng.uniform(0.98, 1.02), 16000.0)
    wind = rng.normal(0, 0.05, 3)
    vis_lost = rng.random() < d.vision_outage_p
    marconi_ok = d.use_marconi and rng.random() < d.marconi_ok_p
    target_safe = rng.random() > d.target_hazard_p
    ang = rng.uniform(0, 2 * np.pi)
    safe_site = rng.uniform(25, 45) * np.array([np.cos(ang), np.sin(ang)])
    ins = ErrorStateINS(p=p_t + nav_err0, v=v_t + rng.normal(0, 2, 3), q=q_t.copy(),
                        P=np.diag([80.0**2] * 3 + [3.0**2] * 3 + [0.03**2] * 3 + [0.04**2] * 3 + [1e-3**2] * 3),
                        noise=IMUNoise(an, gn))
    if hasattr(vision, "new_trial"):
        vision.new_trial(rng)
    head = _ModelHead(vision, rng)
    nav = TRNNavigator(ins, head, NavigatorConfig(vision_alt_window_m=d.vision_alt, cov_floor_m=0.0, gate_velocity=False,
                                                     gate_altimeter=False, isolate_sensors=("vision", "marconi"),
                                                     map_tie_sigma_m=float(np.sqrt(2) * getattr(vision, "map_tie_sigma_m", 0.0))))
    ap = choose_aimpoint(np.zeros(2), [safe_site], ins.p[:2], tgo=40.0, a_lateral_max=4.0, target_is_safe=target_safe)
    aim = ap.xy
    dt = 0.05
    abort = False
    tgo0 = 2.0 * ins.p[2] / max(-ins.v[2], 5.0)
    for i in range(int((tgo0 + 30.0) / dt)):
        tgo = max(tgo0 - i * dt, 1.5)
        a_cmd = zem_zev_accel(ins.p, ins.v, np.array([aim[0], aim[1], 0.0]), tgo, G)
        if ins.p[2] < 30.0:
            a_cmd[2] = MARS_G + 2.0 * (-1.2 - ins.v[2])
            a_cmd[:2] = -2.2 * ins.v[:2] - 0.8 * (ins.p[:2] - aim)
        a_cmd[2] = np.clip(a_cmd[2], -2, 9)
        a_cmd[:2] = np.clip(a_cmd[:2], -4, 4)
        a_del, info = prop.apply(a_cmd, dt)
        if info["depleted"]:
            abort = True
            break
        a_true = a_del + G + wind + rng.normal(0, 0.02, 3)
        v_t = v_t + a_true * dt
        p_t = p_t + v_t * dt
        th = np.linalg.norm(w_body) * dt + 1e-12
        q_t = quat_mult(q_t, np.array([np.cos(th / 2), *(np.sin(th / 2) * w_body / th)]))
        q_t /= np.linalg.norm(q_t)
        if p_t[2] <= 2.0:
            break
        f_body = quat_to_rot(q_t).T @ a_del + ba + rng.normal(0, an, 3)
        nav.imu(f_body, w_body + bg + rng.normal(0, gn, 3), dt)
        alt = p_t[2]
        if alt < 4000 and i % 4 == 0 and rng.random() > 0.02:
            nav.velocity(v_t + rng.normal(0, 0.1, 3), np.eye(3) * 0.1**2)
        if i % 2 == 0 and rng.random() > 0.02:
            nav.altimeter(p_t[2] + rng.normal(0, 1.0), 1.0)
        if marconi_ok and i % 20 == 0:
            z = np.array([p_t[0] + rng.normal(0, 80), p_t[1] + rng.normal(0, 80), ins.p[2]])
            ok, _ = nav._gated("marconi", (z - ins.p)[:2], ins.P[:2, :2] + np.diag([80**2, 80**2]))
            if ok:
                ins.update_position(z, np.diag([80**2, 80**2, 1e8]))
        if not vis_lost and i % 20 == 0:
            head.truth, head.agl = p_t.copy(), float(alt)
            nav.image(np.zeros((1, 1)), R_wc=np.eye(3))
    _, miss = target_miss(p_t, np.array([aim[0], aim[1], 0.0]))
    e = ins.p[:2] - p_t[:2]
    try:
        nees = float(e @ np.linalg.solve(ins.P[:2, :2], e))
    except np.linalg.LinAlgError:
        nees = float("inf")
    v_touch = float(np.linalg.norm(v_t))
    landed = p_t[2] <= 5.0 and not abort
    vis = [ev for ev in nav.events if ev.fix is not None]
    return dict(miss=float(miss), nav_err=float(np.linalg.norm(e)), nees_h=nees, fuel_pct=100 * prop.fuel_fraction,
                success=bool(landed and miss < d.budget_m and v_touch < 3.0), landed=landed, abort=abort,
                diverted=ap.diverted, vis_lost=vis_lost, imu_degraded=imu_degraded, v_touch=v_touch,
                vision_fixes=len(vis), vision_accepted=int(sum(ev.accepted for ev in vis)),
                vision_isolated=not nav.health.healthy("vision"))


def run_campaign(n: int, vision: VisionErrorModel, disp: Dispersions | None = None, seed0: int = 0) -> list[dict]:
    return [run_trial(seed0 + s, vision, disp) for s in range(n)]


def campaign_stats(R: list[dict]) -> dict:
    miss = np.array([r["miss"] for r in R])
    nav = np.array([r["nav_err"] for r in R])
    nees = np.array([r["nees_h"] for r in R])
    nom = [r for r in R if not r["vis_lost"]]
    nm = np.array([r["miss"] for r in nom]) if nom else np.array([np.nan])
    acc = sum(r["vision_accepted"] for r in R)
    att = sum(r["vision_fixes"] for r in R)
    return {
        "n": len(R),
        "success_rate": float(np.mean([r["success"] for r in R])),
        "miss_p50": float(np.percentile(miss, 50)),
        "miss_p90": float(np.percentile(miss, 90)),
        "miss_p99": float(np.percentile(miss, 99)),
        "miss_max": float(miss.max()),
        "miss_vision_p99": float(np.percentile(nm, 99)),
        "nav_err_p50": float(np.percentile(nav, 50)),
        "nav_err_p99": float(np.percentile(nav, 99)),
        "nees_h_mean": float(np.mean(nees[np.isfinite(nees)])),
        "nees_h_frac_gt_chi2_99": float(np.mean(nees > 9.21)),  # χ²(2) 99 % = 9.21
        "vision_accept_rate": acc / max(att, 1),
        "vision_isolated_rate": float(np.mean([r["vision_isolated"] for r in R])),
        "fuel_p1": float(np.percentile([r["fuel_pct"] for r in R], 1)),
        "touchdown_v_p99": float(np.percentile([r["v_touch"] for r in R], 99)),
    }

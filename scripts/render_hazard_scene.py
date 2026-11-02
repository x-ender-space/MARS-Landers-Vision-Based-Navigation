#!/usr/bin/env python
"""3D hazard-scene renderer — procedural rocks + cast shadows on a real DTM crop, feeding HDA.

The thing a full 3D renderer (Blender/PANGU) is usually wanted for: synthesizing descent scenes with
discrete sub-DTM-resolution boulders and physically-correct cast shadows, then checking that the hazard
detector (landing.hazard) finds them. Done here in torch+numpy on the aarch64 DGX, no Blender:

  1. take a real Jezero DTM crop, upsample to a sub-metre grid to host rocks,
  2. inject a rock size-frequency population (hemispheres) onto the heightfield,
  3. render nadir radiance with Hapke shading + sun cast-shadow ray-march,
  4. run landing.hazard on the augmented DTM and measure rock-detection recall + safe sites.

Demonstrates VER-01 (physically-faithful synthetic imagery incl. hazards) and closes the loop to LAND-01."""
import os, argparse, time, numpy as np, torch, rasterio
from rasterio.windows import from_bounds
from PIL import Image
from velarya.landing.hazard import hazard_map, safe_sites

dev = "cuda" if torch.cuda.is_available() else "cpu"
DTM = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
OUT = "/mnt/mars-trn/corpus/render_hazard_scene.txt"

ap = argparse.ArgumentParser()
ap.add_argument("--dtm", default=DTM)
ap.add_argument("--size_m", type=float, default=160.0, help="crop side length (m)")
ap.add_argument("--gsd", type=float, default=0.25, help="target scene resolution (m) for rocks")
ap.add_argument("--n_rocks", type=int, default=400)
ap.add_argument("--sun_elev_deg", type=float, default=25.0, help="low sun -> real cast shadows")
ap.add_argument("--sun_az_deg", type=float, default=135.0)
ap.add_argument("--max_slope_deg", type=float, default=15.0)
ap.add_argument("--max_roughness_m", type=float, default=0.30)
ap.add_argument("--lander_radius_m", type=float, default=3.0)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def log(m): print(m, flush=True); open(OUT, "a").write(m + "\n")


rng = np.random.default_rng(args.seed)
ds = rasterio.open(args.dtm)
# center crop of the real DTM
cx = (ds.bounds.left + ds.bounds.right) / 2; cy = (ds.bounds.top + ds.bounds.bottom) / 2
half = args.size_m / 2
win = from_bounds(cx-half, cy-half, cx+half, cy+half, ds.transform)
E = ds.read(1, window=win).astype(np.float32); nod = ds.nodata
if nod is not None: E[E == nod] = np.nan
E = np.nan_to_num(E, nan=float(np.nanmedian(E[np.isfinite(E)])))
# upsample real DTM (1 m) to the sub-metre scene grid to host rocks
N = int(args.size_m / args.gsd)
Et = torch.tensor(E, device=dev)[None, None]
base = torch.nn.functional.interpolate(Et, size=(N, N), mode="bilinear", align_corners=False)[0, 0]
base = base - base.mean()                                   # detrend to local relief
H = base.clone()

# --- inject rock size-frequency population (hemispheres) ---
# radii from a power-law-ish draw (many small, few large), 0.25..2.0 m
radii = np.clip(0.25 + rng.pareto(2.2, args.n_rocks) * 0.4, 0.25, 2.0)
cxs = rng.uniform(0, N, args.n_rocks); cys = rng.uniform(0, N, args.n_rocks)
yy, xx = torch.meshgrid(torch.arange(N, device=dev), torch.arange(N, device=dev), indexing="ij")
yy = yy.float() * args.gsd; xx = xx.float() * args.gsd
rock_mask = torch.zeros((N, N), dtype=torch.bool, device=dev)
for (rx, ry, rr) in zip(cxs * args.gsd, cys * args.gsd, radii):
    d2 = (xx - rx) ** 2 + (yy - ry) ** 2
    inside = d2 < rr ** 2
    bump = torch.sqrt(torch.clamp(rr ** 2 - d2, min=0.0))  # hemisphere height
    H = torch.maximum(H, base + bump * inside.float()) if False else torch.where(inside, torch.maximum(H, base + bump), H)
    rock_mask |= inside
H_np = H.cpu().numpy()

# --- nadir render: Hapke shading + cast shadows ---
sun_el = np.radians(args.sun_elev_deg); sun_az = np.radians(args.sun_az_deg)
S = np.array([np.cos(sun_el)*np.sin(sun_az), np.cos(sun_el)*np.cos(sun_az), np.sin(sun_el)])  # E,N,U
gy, gx = torch.gradient(H); gx = gx / args.gsd; gy = gy / args.gsd
Nx, Ny, Nz = -gx, -gy, torch.ones_like(H); Nn = torch.sqrt(Nx*Nx+Ny*Ny+Nz*Nz); Nx, Ny, Nz = Nx/Nn, Ny/Nn, Nz/Nn
Sx, Sy, Sz = [float(v) for v in S]
mu0 = torch.clamp(Nx*Sx+Ny*Sy+Nz*Sz, 0, 1)                 # cos incidence
mu = Nz                                                     # nadir view
phase = torch.arccos(torch.clamp(torch.tensor(Sz, device=dev), -1, 1))


def hapke_t(w, mu0, mu, phase, xi=-0.3, B0=1.0, h=0.06, eps=1e-3):
    cosg = torch.cos(phase); P = (1-xi**2)/(1+2*xi*cosg+xi**2)**1.5
    B = B0/(1+(1.0/h)*torch.tan(phase/2)); g0 = (1-w)**0.5
    Hmu0 = (1+2*mu0)/(1+2*mu0*g0); Hmu = (1+2*mu)/(1+2*mu*g0)
    return torch.clamp((w/(4*np.pi))*(mu0/torch.clamp(mu0+mu, eps, None))*((1+B)*P+Hmu0*Hmu-1), 0, None)


def cast_shadow_torch(zw, gsd, S_enu):
    Hh, Ww = zw.shape; horiz = float(np.hypot(S_enu[0], S_enu[1]))
    if horiz < 1e-6: return torch.zeros_like(zw, dtype=torch.bool)
    d_col = S_enu[0]/horiz; d_row = -S_enu[1]/horiz; tan_elev = S_enu[2]/horiz
    yy2, xx2 = torch.meshgrid(torch.arange(Hh, device=zw.device), torch.arange(Ww, device=zw.device), indexing="ij")
    yy2 = yy2.float(); xx2 = xx2.float(); shadow = torch.zeros_like(zw, dtype=torch.bool)
    for k in range(1, max(Hh, Ww) + 1):
        sx = xx2 + d_col*k; sy = yy2 + d_row*k
        inb = (sx >= 0) & (sx < Ww) & (sy >= 0) & (sy < Hh)
        terr = zw[sy.clamp(0, Hh-1).long(), sx.clamp(0, Ww-1).long()]
        shadow |= inb & (terr > zw + tan_elev*(k*gsd))
    return shadow


shade = hapke_t(0.55, mu0, mu, phase)
shadow = cast_shadow_torch(H, args.gsd, S)
img = torch.where(shadow, shade*0.12, shade).cpu().numpy()

# --- HDA on the augmented DTM ---
score, unsafe = hazard_map(H_np, args.gsd, max_slope_deg=args.max_slope_deg, max_roughness_m=args.max_roughness_m)
sites = safe_sites(unsafe, args.gsd, args.lander_radius_m, max_sites=10)
# rock-detection recall: fraction of injected rock-covered pixels flagged unsafe
rock_np = rock_mask.cpu().numpy()
recall = 100.0 * float((unsafe & rock_np).sum()) / max(int(rock_np.sum()), 1)
# false-positive rate off-rock
fp = 100.0 * float((unsafe & ~rock_np).sum()) / max(int((~rock_np).sum()), 1)

log(f"=== 3D HAZARD SCENE {time.strftime('%Y-%m-%d %H:%M')} | {args.size_m:.0f}m crop @ {args.gsd}m "
    f"({N}x{N}) | {args.n_rocks} rocks r=[{radii.min():.2f},{radii.max():.2f}]m | sun elev {args.sun_elev_deg:.0f} ===")
log(f"cast-shadow coverage: {100*shadow.float().mean().item():.1f}%")
log(f"HDA unsafe area: {100*unsafe.mean():.1f}%  | rock-detection recall: {recall:.1f}%  | off-rock FP: {fp:.2f}%")
log(f"safe sites (clearance >= {args.lander_radius_m}m lander radius): {len(sites)}"
    + (f"  best clearance {sites[0].clearance_m:.1f}m" if sites else " -> NONE (scene too rocky)"))
# save 3-panel: shaded render | hazard score | safe sites on render
def norm8(a): a = np.asarray(a, float); m = a[np.isfinite(a)]; lo, hi = np.percentile(m, 2), np.percentile(m, 98); return np.clip((a-lo)/(hi-lo+1e-6), 0, 1)
r8 = (norm8(img)*255).astype(np.uint8); h8 = (np.clip(score, 0, 1)*255).astype(np.uint8)
over = np.stack([r8, r8, r8], -1)
for s in sites:
    rr, cc = s.row, s.col; over[max(0, rr-2):rr+3, max(0, cc-2):cc+3] = [0, 255, 0]
sep = np.full((N, 4), 128, np.uint8)
panel = np.concatenate([r8, sep, h8], 1)
Image.fromarray(panel).save("/mnt/mars-trn/corpus/render_hazard_scene.png")
Image.fromarray(over).save("/mnt/mars-trn/corpus/render_hazard_sites.png")
log("saved render_hazard_scene.png (render|hazard) + render_hazard_sites.png (safe sites)"); log("DONE")

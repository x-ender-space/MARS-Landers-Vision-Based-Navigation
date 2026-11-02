#!/usr/bin/env python
"""v1.3: DTM relief + Hapke shading * 25cm HiRISE-ortho ALBEDO + SPICE camera/sun -> vs real LVS.

Upgrade over v1.2 (render_dtm_albedo.py): replaces the ~6m CTX albedo mosaic with the native
25cm HiRISE orthoimage (JEZ_hirise_soc_006_orthoMosaic_25cm.tif), which shares the DTM's Eqc/meter
CRS so it samples exactly onto the render grid. This is the highest-fidelity texture available from
public data and closes the render-vs-real cross-modal gap. Modular: --agl selects altitude, the
ortho path and DTM path are swappable, and the Hapke+albedo compositing is unchanged so the result
is directly comparable to v1.1 (uniform 0.738) and v1.2 (CTX)."""
import os, glob, time, argparse, numpy as np, torch, torch.nn.functional as F, timm, rasterio, spiceypy as sp
from rasterio.windows import from_bounds
from PIL import Image

dev = "cuda" if torch.cuda.is_available() else "cpu"
R_MARS = 3396190.0
SPD = "/mnt/mars-trn/spice"
DTM = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
ORTHO = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_orthoMosaic_25cm.tif"
CLAY = "/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
OUT = "/mnt/mars-trn/corpus/render_dtm_hirise_albedo.txt"
IMG = 512; FOV_DEG = 70.0; MAXV = 1800

ap = argparse.ArgumentParser()
ap.add_argument("--agl", type=float, default=2500.0)
ap.add_argument("--dtm", default=DTM); ap.add_argument("--ortho", default=ORTHO)
ap.add_argument("--shadows", type=int, default=1, help="1 = ray-march sun cast-shadows (true 3D)")
ap.add_argument("--ambient", type=float, default=0.12, help="shadowed-pixel floor (Mars dust skylight)")
args = ap.parse_args()


def log(m): print(m, flush=True); open(OUT, "a").write(m + "\n")


for k in ["naif0012.tls", "pck00010.tpc", "m2020_168_sclkscet_refit_v16.tsc", "de438s.bsp", "m2020_edl_v01.bsp"]:
    sp.furnsh(os.path.join(SPD, k))
W0 = sp.utc2et("2021-02-18T20:27:50"); W1 = sp.utc2et("2021-02-18T20:43:49")
ds = rasterio.open(args.dtm)


def geom(fn):
    b = os.path.basename(fn).split("_")
    et = sp.scs2e(-168, f"{int(b[2])}.{b[3][:3]}")
    if not (W0 <= et <= W1): return None
    pos, _ = sp.spkpos("-168031", et, "IAU_MARS", "NONE", "MARS"); r, lon, lat = sp.reclat(pos)
    lon = np.degrees(lon) % 360; lat = np.degrees(lat); radm = float(np.linalg.norm(pos)) * 1000.0
    sx = np.radians(lon) * R_MARS; sy = np.radians(lat) * R_MARS
    elev = float(list(ds.sample([(sx, sy)]))[0][0])
    sunp, _ = sp.spkpos("SUN", et, "IAU_MARS", "NONE", "MARS BARYCENTER"); sunp = np.array(sunp) / np.linalg.norm(sunp)
    return dict(et=et, lon=lon, lat=lat, radm=radm, elev=elev, sx=sx, sy=sy, sun=sunp, fn=fn)


files = sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png"))
G = [g for g in (geom(f) for f in files) if g]
R_ref = min(g["radm"] - g["elev"] for g in G) - 50.0
for g in G: g["agl"] = g["radm"] - (R_ref + g["elev"])
G.sort(key=lambda g: abs(g["agl"] - args.agl)); g = G[0]


def enu(lo_d, la_d):
    lo, la = np.radians(lo_d), np.radians(la_d)
    Up = np.array([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)])
    East = np.array([-np.sin(lo), np.cos(lo), 0.0])
    North = np.array([-np.sin(la)*np.cos(lo), -np.sin(la)*np.sin(lo), np.cos(la)])
    return East, North, Up


def hapke_t(w, mu0, mu, phase, xi=-0.3, B0=1.0, h=0.06, eps=1e-3):
    cosg = torch.cos(phase); P = (1-xi**2)/(1+2*xi*cosg+xi**2)**1.5
    B = B0/(1+(1.0/h)*torch.tan(phase/2)); g0 = (1-w)**0.5
    Hmu0 = (1+2*mu0)/(1+2*mu0*g0); Hmu = (1+2*mu)/(1+2*mu*g0)
    return torch.clamp((w/(4*np.pi))*(mu0/torch.clamp(mu0+mu, eps, None))*((1+B)*P+Hmu0*Hmu-1), 0, None)


def cast_shadow_torch(zw, gsd, S_enu, max_steps=None):
    """GPU sun cast-shadow ray-march on the heightfield (true 3D self-shadowing).

    zw: (H,W) terrain height (m) on a grid where col+=East, row+=South (north-up raster).
    S_enu: unit sun direction (East, North, Up). Returns bool (H,W), True where shadowed.
    """
    H, W = zw.shape
    horiz = float(np.hypot(S_enu[0], S_enu[1]))
    if horiz < 1e-6:
        return torch.zeros_like(zw, dtype=torch.bool)
    d_col = S_enu[0] / horiz          # East  -> +col
    d_row = -S_enu[1] / horiz         # North -> -row (raster row increases southward)
    tan_elev = S_enu[2] / horiz
    n = max_steps or max(H, W)
    yy, xx = torch.meshgrid(torch.arange(H, device=zw.device), torch.arange(W, device=zw.device), indexing="ij")
    yy = yy.float(); xx = xx.float()
    shadow = torch.zeros_like(zw, dtype=torch.bool)
    for k in range(1, n + 1):
        sx = (xx + d_col * k); sy = (yy + d_row * k)
        inb = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
        ci = sx.clamp(0, W - 1).long(); ri = sy.clamp(0, H - 1).long()
        terr = zw[ri, ci]
        los = zw + tan_elev * (k * gsd)          # line-of-sight height toward the sun
        shadow |= inb & (terr > los)
    return shadow


def hirise_albedo(Xp, Yp):
    """Sample the 25cm HiRISE ortho onto the render grid (shared Eqc CRS -> exact)."""
    o = rasterio.open(args.ortho)
    xmin, xmax, ymin, ymax = Xp.min(), Xp.max(), Yp.min(), Yp.max()
    win = from_bounds(xmin, ymin, xmax, ymax, o.transform)
    A = o.read(1, window=win).astype(np.float32); tr = o.window_transform(win)
    nod = o.nodata
    if nod is not None: A[A == nod] = np.nan
    th, tw = A.shape
    # world -> ortho window pixel index
    col = np.clip(((Xp - tr.c) / tr.a).astype(int), 0, tw - 1)
    row = np.clip(((Yp - tr.f) / tr.e).astype(int), 0, th - 1)
    alb = A[row, col]
    valid = np.isfinite(alb) & (alb > 0)
    cov = 100.0 * np.mean(valid)
    # DN -> relative albedo (robust-normalize valid pixels), fill invalid with the median
    vals = alb[valid]
    if vals.size:
        lo, hi = np.percentile(vals, 2), np.percentile(vals, 98)
        alb = np.clip((alb - lo) / (hi - lo + 1e-6), 0, 1)
        alb[~valid] = np.nanmedian(alb[valid])
    else:
        alb = np.full_like(Xp, 0.5, np.float32)
    return alb.astype(np.float32), cov


agl = float(np.clip(g["agl"], 200, 9000)); sx, sy, elev_sub = g["sx"], g["sy"], g["elev"]
half = agl * np.tan(np.radians(FOV_DEG/2)) * 1.1
win = from_bounds(sx-half, sy-half, sx+half, sy+half, ds.transform)
E = ds.read(1, window=win).astype(np.float32); nod = ds.nodata; tr = ds.window_transform(win)
if nod is not None: E[E == nod] = np.nan
E = np.nan_to_num(E, nan=float(np.nanmedian(E[np.isfinite(E)])))
sf = max(1, int(np.ceil(max(E.shape)/MAXV))); E = E[::sf, ::sf]; H, Wd = E.shape
cols, rows = np.meshgrid(np.arange(Wd), np.arange(H))
Xp = tr.c + tr.a*(cols*sf+0.5) + tr.b*(rows*sf+0.5)
Yp = tr.f + tr.d*(cols*sf+0.5) + tr.e*(rows*sf+0.5)
alb_np, alb_cov = hirise_albedo(Xp, Yp)
log(f"=== DTM+HAPKE+HiRISE-ALBEDO v1.3 {time.strftime('%Y-%m-%d %H:%M')} | frame "
    f"{os.path.basename(g['fn'])[:34]} | AGL {agl:.0f}m | 25cm albedo cover {alb_cov:.0f}% ===")
xw = torch.tensor(Xp-sx, dtype=torch.float32, device=dev)
yw = torch.tensor(Yp-sy, dtype=torch.float32, device=dev)
zw = torch.tensor(E-elev_sub, dtype=torch.float32, device=dev)
alb = torch.tensor(alb_np, dtype=torch.float32, device=dev)
gy, gx = torch.gradient(zw); gy = gy/sf; gx = gx/sf
Nx = -gx; Ny = -gy; Nz = torch.ones_like(zw); Nn = torch.sqrt(Nx*Nx+Ny*Ny+Nz*Nz); Nx, Ny, Nz = Nx/Nn, Ny/Nn, Nz/Nn
Ee, No, Up = enu(g["lon"], g["lat"]); s = g["sun"]; S = np.array([s@Ee, s@No, s@Up]); S = S/np.linalg.norm(S)
Sx, Sy, Sz = [float(v) for v in S]
cz = agl; depth = cz - zw
vx, vy, vz = -xw, -yw, (cz-zw); vn = torch.sqrt(vx*vx+vy*vy+vz*vz); vx, vy, vz = vx/vn, vy/vn, vz/vn
mu = torch.clamp(Nx*vx+Ny*vy+Nz*vz, 0, 1); mu0 = torch.clamp(Nx*Sx+Ny*Sy+Nz*Sz, 0, 1)
phase = torch.arccos(torch.clamp(Sx*vx+Sy*vy+Sz*vz, -1, 1))
shade = hapke_t(0.55, mu0, mu, phase)*(mu0 > 0)
refl = shade*(0.3+1.4*alb)
if args.shadows:                                   # true 3D sun cast-shadows on the relief
    shadow = cast_shadow_torch(zw, float(sf), S)
    refl = torch.where(shadow, refl*args.ambient, refl)
    log(f"cast-shadow coverage {100*shadow.float().mean().item():.1f}% (ambient floor {args.ambient})")
f = (IMG/2)/np.tan(np.radians(FOV_DEG/2))
u = (IMG/2)+f*(xw/torch.clamp(depth, 1e-3, None)); v = (IMG/2)-f*(yw/torch.clamp(depth, 1e-3, None))
ui = torch.round(u).long(); vi = torch.round(v).long()
valid = (depth > 0)&(ui >= 0)&(ui < IMG)&(vi >= 0)&(vi < IMG); pid = (vi*IMG+ui).clamp(0, IMG*IMG-1)
depthbuf = torch.full((IMG*IMG,), 1e12, device=dev); depthbuf.scatter_reduce_(0, pid[valid], depth[valid], reduce="amin", include_self=True)
surf = valid&(depth <= depthbuf[pid]+2.0*sf); img = torch.zeros(IMG*IMG, device=dev)
img.index_put_((pid[surf],), refl[surf], accumulate=False)
Rr = img.reshape(IMG, IMG).cpu().numpy(); m = Rr[Rr > 0]
Rn = np.clip((Rr-np.percentile(m, 2))/(np.percentile(m, 98)-np.percentile(m, 2)+1e-6), 0, 1) if len(m) else Rr
real = np.array(Image.open(g["fn"]).convert("L").resize((IMG, IMG)))/255.0
mdl = timm.create_model("vit_large_patch14_reg4_dinov2", pretrained=False, img_size=518, in_chans=3, num_classes=0, dynamic_img_size=True)
ck = torch.load(CLAY, map_location="cpu", weights_only=False)
mdl.load_state_dict({k[14:]: v for k, v in ck["state_dict"].items() if k.startswith("model.teacher.")}, strict=False)
mdl = mdl.to(dev).eval()


@torch.no_grad()
def emb(a):
    t = torch.tensor(a, dtype=torch.float32)[None, None]
    t = F.interpolate(t, 518, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
        fe = mdl.forward_features(t.to(dev))
    return F.normalize(fe[:, 0].float(), dim=-1).cpu().numpy()[0]


cos = float(emb(Rn)@emb(real)); other = np.array(Image.open(files[-1]).convert("L").resize((IMG, IMG)))/255.0
cos_rand = float(emb(real)@emb(other))
log(f"FM cosine(render,real)={cos:.3f}  (v1.1 uniform=0.738, v1.2 CTX; random baseline {cos_rand:.3f})")
sbs = np.concatenate([(Rn*255).astype(np.uint8), np.full((IMG, 4), 128, np.uint8), (real*255).astype(np.uint8)], axis=1)
Image.fromarray(sbs).save("/mnt/mars-trn/corpus/render_vs_real_hirise_albedo.png")
log("saved render_vs_real_hirise_albedo.png"); log("DONE")

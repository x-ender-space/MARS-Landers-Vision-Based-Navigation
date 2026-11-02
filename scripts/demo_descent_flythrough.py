#!/usr/bin/env python
"""Capabilities demo — descent flythrough: our render vs the REAL M2020 LVS frames, down the trajectory.

For each real Lander Vision System frame (sorted high->low altitude) we render the same geometry from the
DTM + Hapke BRDF + 25cm HiRISE-ortho albedo + SPICE sun/camera + cast shadows, and place render | real
side by side. Assembled to MP4 it shows the synthetic terrain tracking the real descent frame-by-frame —
the evidence behind the render-vs-real FM cosine (0.76-0.83). Writes descent_flythrough.mp4."""
import os, glob, numpy as np, torch, rasterio, spiceypy as sp, imageio.v2 as imageio
from rasterio.windows import from_bounds
from PIL import Image, ImageDraw

dev = "cuda" if torch.cuda.is_available() else "cpu"; R_MARS = 3396190.0
SPD = "/mnt/mars-trn/spice"
DTM = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
ORTHO = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_orthoMosaic_25cm.tif"
OUT = "/mnt/mars-trn/corpus/descent_flythrough.mp4"
IMG = 512; FOV_DEG = 70.0; MAXV = 1400
for k in ["naif0012.tls", "pck00010.tpc", "m2020_168_sclkscet_refit_v16.tsc", "de438s.bsp", "m2020_edl_v01.bsp"]:
    sp.furnsh(os.path.join(SPD, k))
W0 = sp.utc2et("2021-02-18T20:27:50"); W1 = sp.utc2et("2021-02-18T20:43:49")
ds = rasterio.open(DTM); ortho = rasterio.open(ORTHO)


def geom(fn):
    b = os.path.basename(fn).split("_"); et = sp.scs2e(-168, f"{int(b[2])}.{b[3][:3]}")
    if not (W0 <= et <= W1): return None
    pos, _ = sp.spkpos("-168031", et, "IAU_MARS", "NONE", "MARS"); r, lon, lat = sp.reclat(pos)
    lon = np.degrees(lon) % 360; lat = np.degrees(lat); radm = float(np.linalg.norm(pos))*1000.0
    sx = np.radians(lon)*R_MARS; sy = np.radians(lat)*R_MARS; elev = float(list(ds.sample([(sx, sy)]))[0][0])
    sunp, _ = sp.spkpos("SUN", et, "IAU_MARS", "NONE", "MARS BARYCENTER"); sunp = np.array(sunp)/np.linalg.norm(sunp)
    return dict(et=et, lon=lon, lat=lat, radm=radm, elev=elev, sx=sx, sy=sy, sun=sunp, fn=fn)


def enu(lo_d, la_d):
    lo, la = np.radians(lo_d), np.radians(la_d)
    Up = np.array([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)])
    East = np.array([-np.sin(lo), np.cos(lo), 0.0]); North = np.array([-np.sin(la)*np.cos(lo), -np.sin(la)*np.sin(lo), np.cos(la)])
    return East, North, Up


def hapke_t(w, mu0, mu, phase, xi=-0.3, B0=1.0, h=0.06, eps=1e-3):
    cosg = torch.cos(phase); P = (1-xi**2)/(1+2*xi*cosg+xi**2)**1.5
    B = B0/(1+(1.0/h)*torch.tan(phase/2)); g0 = (1-w)**0.5
    return torch.clamp((w/(4*np.pi))*(mu0/torch.clamp(mu0+mu, eps, None))*((1+B)*P+((1+2*mu0)/(1+2*mu0*g0))*((1+2*mu)/(1+2*mu*g0))-1), 0, None)


def albedo_of(Xp, Yp):
    win = from_bounds(Xp.min(), Yp.min(), Xp.max(), Yp.max(), ortho.transform)
    A = ortho.read(1, window=win).astype(np.float32); tr = ortho.window_transform(win); th, tw = A.shape
    col = np.clip(((Xp-tr.c)/tr.a).astype(int), 0, tw-1); row = np.clip(((Yp-tr.f)/tr.e).astype(int), 0, th-1)
    a = A[row, col]; v = a[np.isfinite(a) & (a > 0)]
    if v.size:
        lo, hi = np.percentile(v, 2), np.percentile(v, 98); a = np.clip((a-lo)/(hi-lo+1e-6), 0, 1); a[~np.isfinite(a)] = np.median(a[np.isfinite(a)])
    else: a = np.full_like(Xp, 0.5, np.float32)
    return a.astype(np.float32)


def render(g, agl):
    sx, sy, elev_sub = g["sx"], g["sy"], g["elev"]
    half = agl*np.tan(np.radians(FOV_DEG/2))*1.1
    win = from_bounds(sx-half, sy-half, sx+half, sy+half, ds.transform)
    E = ds.read(1, window=win).astype(np.float32); tr = ds.window_transform(win)
    nod = ds.nodata
    if nod is not None: E[E == nod] = np.nan
    E = np.nan_to_num(E, nan=float(np.nanmedian(E[np.isfinite(E)])))
    sf = max(1, int(np.ceil(max(E.shape)/MAXV))); E = E[::sf, ::sf]; H, Wd = E.shape
    cols, rows = np.meshgrid(np.arange(Wd), np.arange(H))
    Xp = tr.c+tr.a*(cols*sf+0.5)+tr.b*(rows*sf+0.5); Yp = tr.f+tr.d*(cols*sf+0.5)+tr.e*(rows*sf+0.5)
    alb = torch.tensor(albedo_of(Xp, Yp), device=dev)
    xw = torch.tensor(Xp-sx, dtype=torch.float32, device=dev); yw = torch.tensor(Yp-sy, dtype=torch.float32, device=dev)
    zw = torch.tensor(E-elev_sub, dtype=torch.float32, device=dev)
    gy, gx = torch.gradient(zw); gy, gx = gy/sf, gx/sf; Nx, Ny, Nz = -gx, -gy, torch.ones_like(zw)
    Nn = torch.sqrt(Nx*Nx+Ny*Ny+Nz*Nz); Nx, Ny, Nz = Nx/Nn, Ny/Nn, Nz/Nn
    Ee, No, Up = enu(g["lon"], g["lat"]); s = g["sun"]; S = np.array([s@Ee, s@No, s@Up]); S = S/np.linalg.norm(S)
    Sx, Sy, Sz = [float(v) for v in S]; cz = agl; depth = cz-zw
    vx, vy, vz = -xw, -yw, (cz-zw); vn = torch.sqrt(vx*vx+vy*vy+vz*vz); vx, vy, vz = vx/vn, vy/vn, vz/vn
    mu = torch.clamp(Nx*vx+Ny*vy+Nz*vz, 0, 1); mu0 = torch.clamp(Nx*Sx+Ny*Sy+Nz*Sz, 0, 1)
    phase = torch.arccos(torch.clamp(Sx*vx+Sy*vy+Sz*vz, -1, 1))
    refl = hapke_t(0.55, mu0, mu, phase)*(mu0 > 0)*(0.3+1.4*alb)
    f = (IMG/2)/np.tan(np.radians(FOV_DEG/2))
    u = (IMG/2)+f*(xw/torch.clamp(depth, 1e-3, None)); v = (IMG/2)-f*(yw/torch.clamp(depth, 1e-3, None))
    ui = torch.round(u).long(); vi = torch.round(v).long()
    valid = (depth > 0)&(ui >= 0)&(ui < IMG)&(vi >= 0)&(vi < IMG); pid = (vi*IMG+ui).clamp(0, IMG*IMG-1)
    db = torch.full((IMG*IMG,), 1e12, device=dev); db.scatter_reduce_(0, pid[valid], depth[valid], reduce="amin", include_self=True)
    surf = valid&(depth <= db[pid]+2.0*sf); img = torch.zeros(IMG*IMG, device=dev); img.index_put_((pid[surf],), refl[surf], accumulate=False)
    Rr = img.reshape(IMG, IMG).cpu().numpy(); m = Rr[Rr > 0]
    return np.clip((Rr-np.percentile(m, 2))/(np.percentile(m, 98)-np.percentile(m, 2)+1e-6), 0, 1) if len(m) else Rr


files = sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png"))
G = [g for g in (geom(f) for f in files) if g]
R_ref = min(g["radm"]-g["elev"] for g in G)-50.0
for g in G: g["agl"] = g["radm"]-(R_ref+g["elev"])
G = [g for g in G if g["agl"] > 150]; G.sort(key=lambda g: -g["agl"])
print(f"flythrough over {len(G)} real descent frames, AGL {G[0]['agl']:.0f} -> {G[-1]['agl']:.0f} m")
writer = imageio.get_writer(OUT, fps=6, codec="libx264", quality=8, macro_block_size=None)
for n, g in enumerate(G):
    agl = float(np.clip(g["agl"], 200, 9000)); Rn = render(g, agl)
    real = np.array(Image.open(g["fn"]).convert("L").resize((IMG, IMG)))/255.0
    panel = np.concatenate([(Rn*255).astype(np.uint8), np.full((IMG, 6), 128, np.uint8), (real*255).astype(np.uint8)], 1)
    im = Image.fromarray(panel).convert("RGB"); d = ImageDraw.Draw(im)
    d.text((8, 6), f"OUR RENDER", fill=(90, 200, 90)); d.text((IMG+14, 6), "REAL M2020 LVS", fill=(90, 160, 240))
    d.text((8, IMG-18), f"AGL {agl:5.0f} m   frame {n+1}/{len(G)}", fill=(255, 255, 0))
    writer.append_data(np.array(im))
    if n % 15 == 0: print(f"  {n+1}/{len(G)}  AGL {agl:.0f} m")
for _ in range(10): writer.append_data(np.array(im))
writer.close(); print("saved", OUT, os.path.getsize(OUT), "bytes")

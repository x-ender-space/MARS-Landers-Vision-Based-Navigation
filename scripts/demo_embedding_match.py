#!/usr/bin/env python
"""Capabilities demo — WHAT the navigation correction is based on: FM embedding matching.

Shows the mechanism behind every vision fix: the Foundation Model (ViT-L/14 DINOv2) turns the live
descent image into an embedding, we compare it (cosine) against candidate locations tiled over the
reference map (25cm HiRISE ortho), and the brightest match is the position fix fed to the filter.
Left: the (simulated) live descent frame. Right: the reference map with the FM-similarity heatmap, the
true location (green x) and the FM peak = fix (red o). Over the descent the peak sharpens onto truth —
coarse region prior high up, metric fix low down. Writes embedding_match.mp4.

The 'live' frame here is our render of the pose (labelled as such); the real-frame cross-modal case is
the harder one we quantified separately (~160 m with public data). This demo isolates the matching idea."""
import os, glob, numpy as np, torch, torch.nn.functional as F, timm, rasterio, spiceypy as sp, imageio.v2 as imageio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from PIL import Image, ImageDraw

dev = "cuda" if torch.cuda.is_available() else "cpu"; R_MARS = 3396190.0
SPD = "/mnt/mars-trn/spice"
DTM = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
ORTHO = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_orthoMosaic_25cm.tif"
CLAY = "/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
OUT = "/mnt/mars-trn/corpus/embedding_match.mp4"
FOV_DEG = 70.0; FMIMG = 224; GRID = 17; DISP = 460
for k in ["naif0012.tls", "pck00010.tpc", "m2020_168_sclkscet_refit_v16.tsc", "de438s.bsp", "m2020_edl_v01.bsp"]:
    sp.furnsh(os.path.join(SPD, k))
W0 = sp.utc2et("2021-02-18T20:27:50"); W1 = sp.utc2et("2021-02-18T20:43:49")
ds = rasterio.open(DTM); ortho = rasterio.open(ORTHO)
mdl = timm.create_model("vit_large_patch14_reg4_dinov2", pretrained=False, img_size=518, in_chans=3, num_classes=0, dynamic_img_size=True)
ck = torch.load(CLAY, map_location="cpu", weights_only=False)
mdl.load_state_dict({k[14:]: v for k, v in ck["state_dict"].items() if k.startswith("model.teacher.")}, strict=False)
mdl = mdl.to(dev).eval()


@torch.no_grad()
def emb(batch):  # (B,H,W) gray in [0,1] -> (B,D) normalized CLS
    t = torch.tensor(np.asarray(batch), dtype=torch.float32, device=dev)[:, None]
    t = F.interpolate(t, FMIMG, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
        fe = mdl.forward_features(t)
    return F.normalize(fe[:, 0].float(), dim=-1)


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
    cosg = torch.cos(phase); P = (1-xi**2)/(1+2*xi*cosg+xi**2)**1.5; B = B0/(1+(1.0/h)*torch.tan(phase/2)); g0 = (1-w)**0.5
    return torch.clamp((w/(4*np.pi))*(mu0/torch.clamp(mu0+mu, eps, None))*((1+B)*P+((1+2*mu0)/(1+2*mu0*g0))*((1+2*mu)/(1+2*mu*g0))-1), 0, None)


def ortho_crop(cx, cy, half, out=256):
    win = from_bounds(cx-half, cy-half, cx+half, cy+half, ortho.transform)
    A = ortho.read(1, window=win, out_shape=(out, out), resampling=Resampling.bilinear).astype(np.float32)
    v = A[np.isfinite(A) & (A > 0)]
    if v.size: lo, hi = np.percentile(v, 2), np.percentile(v, 98); A = np.clip((A-lo)/(hi-lo+1e-6), 0, 1)
    return np.nan_to_num(A, nan=0.5)


def render_query(g, agl, out=256):
    sx, sy = g["sx"], g["sy"]; half = agl*np.tan(np.radians(FOV_DEG/2))
    win = from_bounds(sx-half, sy-half, sx+half, sy+half, ds.transform)
    E = ds.read(1, window=win, out_shape=(out, out), resampling=Resampling.bilinear).astype(np.float32)
    E = np.nan_to_num(E, nan=float(np.nanmedian(E[np.isfinite(E)]))); gsd = 2*half/out
    alb = ortho_crop(sx, sy, half, out)
    zt = torch.tensor(E, device=dev); at = torch.tensor(alb, device=dev)
    gy, gx = torch.gradient(zt); gy, gx = gy/gsd, gx/gsd; Nx, Ny, Nz = -gx, -gy, torch.ones_like(zt)
    Nn = torch.sqrt(Nx*Nx+Ny*Ny+Nz*Nz); Nx, Ny, Nz = Nx/Nn, Ny/Nn, Nz/Nn
    Ee, No, Up = enu(g["lon"], g["lat"]); s = g["sun"]; S = np.array([s@Ee, s@No, s@Up]); S = S/np.linalg.norm(S)
    mu0 = torch.clamp(Nx*float(S[0])+Ny*float(S[1])+Nz*float(S[2]), 0, 1); mu = Nz
    phase = torch.arccos(torch.clamp(torch.tensor(float(S[2]), device=dev), -1, 1))
    refl = (hapke_t(0.55, mu0, mu, phase)*(0.3+1.4*at)).cpu().numpy()
    m = refl[refl > 0]
    return np.clip((refl-np.percentile(m, 2))/(np.percentile(m, 98)-np.percentile(m, 2)+1e-6), 0, 1)


files = sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png"))
G = [g for g in (geom(f) for f in files) if g]
R_ref = min(g["radm"]-g["elev"] for g in G)-50.0
for g in G: g["agl"] = g["radm"]-(R_ref+g["elev"])
G = [g for g in G if 400 < g["agl"] < 6000]; G.sort(key=lambda g: -g["agl"])
sel = G[::max(1, len(G)//9)][:9]
print(f"embedding-match over {len(sel)} poses, AGL {sel[0]['agl']:.0f} -> {sel[-1]['agl']:.0f} m")

writer = imageio.get_writer(OUT, fps=1.2, codec="libx264", quality=8, macro_block_size=None)
prior_off = np.array([220.0, -170.0])              # coarse prior deliberately offset from truth
for n, g in enumerate(sel):
    agl = float(np.clip(g["agl"], 400, 6000)); half = agl*np.tan(np.radians(FOV_DEG/2))
    q = render_query(g, agl); qe = emb([q])
    R = max(0.9*agl, 350.0)                          # search half-width scales with altitude
    cx0, cy0 = g["sx"]+prior_off[0], g["sy"]+prior_off[1]
    offs = np.linspace(-R, R, GRID)
    cands = [ortho_crop(cx0+dx, cy0+dy, half) for dy in offs for dx in offs]
    ce = torch.cat([emb(cands[i:i+40]) for i in range(0, len(cands), 40)], 0)
    sim = (ce @ qe[0]).cpu().numpy().reshape(GRID, GRID)
    pj, pi = np.unravel_index(np.argmax(sim), sim.shape)   # row=dy index, col=dx index
    peak = np.array([cx0+offs[pi], cy0+offs[pj]]); err = float(np.hypot(peak[0]-g["sx"], peak[1]-g["sy"]))
    # ---- compose frame: query | map+heatmap ----
    bigcrop = ortho_crop(cx0, cy0, R+half, out=DISP)
    def to_disp(wx, wy): return ((wx-(cx0-(R+half)))/(2*(R+half))*DISP, (((cy0+(R+half))-wy))/(2*(R+half))*DISP)
    lo = np.percentile(sim, 75); hs = np.clip((sim-lo)/(sim.max()-lo+1e-9), 0, 1)**1.6   # stretch top quartile
    hm = np.array(Image.fromarray((hs*255).astype(np.uint8)).resize((DISP, DISP), Image.BILINEAR))/255.0
    base = (bigcrop*255).astype(np.uint8); rgb = np.stack([base, base, base], -1).astype(np.float32)
    rgb[..., 0] = np.clip(rgb[..., 0]+hm*210, 0, 255); rgb[..., 1] = np.clip(rgb[..., 1]-hm*70, 0, 255)
    rgb[..., 2] = np.clip(rgb[..., 2]-hm*110, 0, 255)                                     # red-hot peak pops
    im = Image.fromarray(rgb.astype(np.uint8)); d = ImageDraw.Draw(im)
    tx, ty = to_disp(g["sx"], g["sy"]); px, py = to_disp(peak[0], peak[1]); prx, pry = to_disp(cx0, cy0)
    d.line([(prx, pry), (px, py)], fill=(255, 230, 0), width=2)                           # correction vector prior->fix
    d.line([(prx-7, pry), (prx+7, pry)], fill=(255, 255, 255), width=2); d.line([(prx, pry-7), (prx, pry+7)], fill=(255, 255, 255), width=2)
    d.line([(tx-9, ty-9), (tx+9, ty+9)], fill=(0, 255, 0), width=3); d.line([(tx-9, ty+9), (tx+9, ty-9)], fill=(0, 255, 0), width=3)
    d.ellipse([px-9, py-9, px+9, py+9], outline=(255, 60, 60), width=3)
    d.text((6, 6), "FM similarity heatmap (red=best match)", fill=(255, 220, 0))
    d.text((6, DISP-34), "green x = truth   red o = FM peak (fix)", fill=(0, 255, 0))
    d.text((6, DISP-18), f"white + = coarse prior   fix error {err:5.0f} m", fill=(255, 255, 255))
    ql = Image.fromarray((q*255).astype(np.uint8)).convert("RGB").resize((DISP, DISP)); dq = ImageDraw.Draw(ql)
    dq.text((6, 6), "LIVE DESCENT FRAME (render)", fill=(90, 220, 90)); dq.text((6, DISP-18), f"AGL {agl:5.0f} m", fill=(255, 255, 0))
    panel = np.concatenate([np.array(ql), np.full((DISP, 6, 3), 128, np.uint8), np.array(im)], 1)
    top = Image.new("RGB", (panel.shape[1], 26), (20, 20, 20)); dt = ImageDraw.Draw(top)
    dt.text((8, 6), f"How the fix is computed — FM embedding match   |   pose {n+1}/{len(sel)}   fix error {err:.0f} m", fill=(255, 255, 255))
    full = np.concatenate([np.array(top), panel], 0); [writer.append_data(full) for _ in range(3)]
    print(f"  {n+1}/{len(sel)}  AGL {agl:5.0f} m  peak-sim {sim.max():.3f}  fix error {err:5.0f} m")
writer.close(); print("saved", OUT, os.path.getsize(OUT), "bytes")

#!/usr/bin/env python
"""HDA on the REAL Jezero 1 m HiRISE DTM (reuses landing.hazard). Slope/roughness/hazard + safe sites
around the actual Octavia E. Butler landing site; saves a visualization."""
import numpy as np, rasterio
from rasterio.windows import from_bounds
from PIL import Image
from velarya.landing.hazard import hazard_map, slope_map, roughness_map, safe_sites, select_landing_site, clearance_map
R_MARS=3396190.0
DTM="/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
OUT="/mnt/mars-trn/corpus/hda_jezero.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
lon,lat=77.451,18.445  # landing site
sx=np.radians(lon)*R_MARS; sy=np.radians(lat)*R_MARS; HALF=1500.0  # 3km crop
with rasterio.open(DTM) as d:
    win=from_bounds(sx-HALF,sy-HALF,sx+HALF,sy+HALF,d.transform); E=d.read(1,window=win).astype(np.float32); nod=d.nodata; tr=d.window_transform(win); gsd=abs(d.transform.a)
if nod is not None: E[E==nod]=np.nan
E=np.nan_to_num(E,nan=float(np.nanmedian(E[np.isfinite(E)])))
s=slope_map(E,gsd); r=roughness_map(E,gsd); score,unsafe=hazard_map(E,gsd,max_slope_deg=15.0,max_roughness_m=0.30)
clear=clearance_map(unsafe,gsd)
# landing site cell = crop center
crc=(E.shape[0]//2, E.shape[1]//2)
site=select_landing_site(crc,unsafe,gsd,lander_radius_m=5.0)
sites=safe_sites(unsafe,gsd,lander_radius_m=5.0,target_rc=crc,max_sites=5)
log(f"=== HDA on REAL Jezero DTM | crop {E.shape} @ {gsd:.2f} m, landing site {lon}E {lat}N ===")
log(f"slope: mean {s.mean():.1f} deg, p95 {np.percentile(s,95):.1f} deg, max {s.max():.1f} deg")
log(f"roughness: mean {r.mean():.2f} m, p95 {np.percentile(r,95):.2f} m")
log(f"UNSAFE fraction (slope>15deg OR rough>0.30m): {100*unsafe.mean():.1f}%")
log(f"landing-site cell safe: {not unsafe[crc]} | clearance there {clear[crc]:.1f} m")
if site: log(f"selected safe site: {'target (safe)' if site.dist_to_target_m==0 else f'divert {site.dist_to_target_m:.0f} m'} | clearance {site.clearance_m:.1f} m")
log(f"safe sites found (>=5 m clearance): {len(safe_sites(unsafe,gsd,5.0,max_sites=999))} cells")
# visualization: DTM shaded | slope | hazard(red=unsafe)
def norm(a): m=a[np.isfinite(a)]; return np.clip((a-np.percentile(m,2))/(np.percentile(m,98)-np.percentile(m,2)+1e-6),0,1)
H,W=E.shape; sep=np.full((H,4),0.5)
dtm_v=norm(E); slope_v=np.clip(s/30.0,0,1)
haz=np.stack([np.clip(score,0,1), norm(E)*0.6, norm(E)*0.6],-1)  # red where hazardous, grey terrain
panel=np.concatenate([np.stack([dtm_v]*3,-1), np.stack([sep]*3,-1), np.stack([slope_v]*3,-1), np.stack([sep]*3,-1), haz],axis=1)
Image.fromarray((panel*255).astype(np.uint8)).save("/mnt/mars-trn/corpus/hda_jezero.png")
log("saved hda_jezero.png (DTM | slope | hazard-overlay)"); log("DONE")

#!/usr/bin/env python
"""IMPROVEMENT #2: METRIC localization error on REAL descent frames, ground-truthed by SPICE.
Per-frame sub-spacecraft lon/lat from m2020_edl_v01.bsp (descent body -168031 wrt MARS, IAU_MARS),
validated to converge on the Octavia E. Butler landing site (77.451E,18.445N). FM retrieves nearest CTX
tile; error = great-circle meters between retrieved tile center and SPICE truth. Converts the old
'81% region-level top-1' into METERS. Gallery is JSON-first: cover the track densely + far distractors."""
import glob, io, tarfile, json, os, time, numpy as np, torch, torch.nn.functional as F, timm, spiceypy as sp
from PIL import Image
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5; R_MARS=3396190.0
OUT="/mnt/mars-trn/corpus/eval_lvs_metric_spice.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
RC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"; SPD="/mnt/mars-trn/spice"
for k in ["naif0012.tls","pck00010.tpc","m2020_168_sclkscet_refit_v16.tsc","de438s.bsp","m2020_edl_v01.bsp"]:
    sp.furnsh(os.path.join(SPD,k))
W0=sp.utc2et("2021-02-18T20:27:50"); W1=sp.utc2et("2021-02-18T20:43:49")
def frame_lonlat(fn):
    b=os.path.basename(fn).split("_"); et=sp.scs2e(-168,f"{int(b[2])}.{b[3][:3]}")
    if not (W0<=et<=W1): return None
    pos,_=sp.spkpos("-168031",et,"IAU_MARS","NONE","MARS"); r,lon,lat=sp.reclat(pos)
    return np.degrees(lon)%360, np.degrees(lat)
def haversine(lon1,lat1,lon2,lat2):
    p1,p2=np.radians(lat1),np.radians(lat2); dl=np.radians(lon2-lon1); dp=p2-p1
    a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R_MARS*np.arcsin(np.sqrt(a))
def xy2lonlat(x,y): return (np.degrees(x/R_MARS))%360, np.degrees(y/R_MARS)
def t518(a):
    t=torch.from_numpy(a.astype(np.float32)); t=t/255.0 if t.max()>1.5 else t
    return F.interpolate(t[None,None],size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)[0]
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
def build_clay():
    m=vitl(); ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    m.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False); return m.to(dev).eval()
def build_rc():
    m=vitl(); ck=torch.load(RC,map_location="cpu",weights_only=False)
    m.load_state_dict({k[2:]:v for k,v in ck["model"].items() if k.startswith("t.")},strict=False); return m.to(dev).eval()
@torch.no_grad()
def embed(m,tens,BS=16):
    o=[]
    for i in range(0,len(tens),BS):
        b=torch.stack(tens[i:i+BS]).to(dev)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=m.forward_features(b)
        o.append(F.normalize(f[:,0].float(),dim=-1).cpu().numpy())
    return np.concatenate(o)
# ---- queries first (need track centroid to select gallery) ----
files=sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png")); Q=[]; qlon=[]; qlat=[]
for f in files:
    ll=frame_lonlat(f)
    if ll is None: continue
    a=np.array(Image.open(f).convert("L"))
    if a.std()>18 and 15<a.mean()<240: Q.append(t518(a)); qlon.append(ll[0]); qlat.append(ll[1])
qlon=np.array(qlon); qlat=np.array(qlat); clon,clat=float(qlon.mean()),float(qlat.mean())
# ---- gallery: JSON-first. Near-track tiles (dense) + far distractors ----
JEZ=["E076_N16","E076_N20","E080_N16"]; allsh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar"))
gal=[]; glon=[]; glat=[]; near=0
def load_np(t,base):
    a=np.load(io.BytesIO(t.extractfile(base+".npy").read()))[0]; return a
for tag in JEZ:
    ps=[s for s in allsh if tag in s]
    if not ps: continue
    t=tarfile.open(ps[0]); names=set(x.name for x in t.getmembers())
    bases=[n[:-5] for n in names if n.endswith(".json")]
    metas=[]
    for base in bases:
        try: d=json.load(t.extractfile(base+".json"))
        except Exception: continue
        lon,lat=xy2lonlat((d["minx"]+d["maxx"])/2,(d["miny"]+d["maxy"])/2)
        metas.append((base,lon,lat,haversine(clon,clat,lon,lat)))
    metas.sort(key=lambda m:m[3])
    for base,lon,lat,dd in metas:
        if dd<=20000:  # within 20 km of track -> dense coverage
            a=load_np(t,base)
            if a.std()<8: continue
            gal.append(t518(a)); glon.append(lon); glat.append(lat); near+=1
    # far distractors from same shard
    for base,lon,lat,dd in metas[::37]:
        if dd>60000:
            a=load_np(t,base)
            if a.std()<8: continue
            gal.append(t518(a)); glon.append(lon); glat.append(lat)
import random; random.seed(0); dist=[s for s in allsh if not any(t in s for t in JEZ)]; random.shuffle(dist)
for s in dist[:60]:
    t=tarfile.open(s); bs=[x.name[:-4] for x in t.getmembers() if x.name.endswith(".npy")]; random.shuffle(bs)
    for base in bs[:5]:
        try: d=json.load(t.extractfile(base+".json"))
        except Exception: continue
        a=load_np(t,base)
        if a.std()<8: continue
        lon,lat=xy2lonlat((d["minx"]+d["maxx"])/2,(d["miny"]+d["maxy"])/2)
        gal.append(t518(a)); glon.append(lon); glat.append(lat)
glon=np.array(glon); glat=np.array(glat)
dls=haversine(77.451,18.445,glon,glat)
log(f"=== LVS METRIC (SPICE GT) {time.strftime('%Y-%m-%d %H:%M')} | gallery={len(gal)} ({near} near-track) | {len(Q)} frames | track centroid {clon:.3f}E {clat:.3f}N ===")
log(f"proj sanity: nearest gallery tile to landing site = {dls.min():.0f} m (should be < ~1800 m half-tile-diag)")
log(f"{'encoder':<14}{'medErr':>9}{'p90Err':>9}{'<2.6km':>8}{'<5km':>7}{'<10km':>7}")
for name,fn in [("CLAY",build_clay),("descent-RC",build_rc)]:
    m=fn(); G=embed(m,gal); Ql=embed(m,Q); del m; torch.cuda.empty_cache()
    top=np.argmax(Ql@G.T,axis=1); err=haversine(qlon,qlat,glon[top],glat[top])
    log(f"{name:<14}{np.median(err):>8.0f}m{np.percentile(err,90):>8.0f}m{100*np.mean(err<2600):>7.0f}%{100*np.mean(err<5000):>6.0f}%{100*np.mean(err<10000):>6.0f}%")
log("(metric error in METERS on real descent frames; tile pitch ~2.56km sets the retrieval floor)")
log("DONE")

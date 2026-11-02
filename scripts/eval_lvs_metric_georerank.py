#!/usr/bin/env python
"""(2) Geo-verified re-ranker on REAL descent frames, scored in METERS against SPICE ground truth.
For each LVS frame: CLS top-K candidates from the 50km-prior local map -> geo-verify each (mutual-NN +
Lowe ratio + RANSAC affine on FM patch tokens, inlier count) -> re-rank -> top-1 -> great-circle error.
Does geometric verification reduce metric error on real data vs global-CLS? CLAY + descent-RC."""
import glob, io, tarfile, json, os, time, numpy as np, torch, torch.nn.functional as F, timm, spiceypy as sp
from PIL import Image
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5; R_MARS=3396190.0
OUT="/mnt/mars-trn/corpus/eval_lvs_metric_georerank.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
RC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"; SPD="/mnt/mars-trn/spice"
RAD=50000.0; K=int(os.environ.get("K","12"))
for k in ["naif0012.tls","pck00010.tpc","m2020_168_sclkscet_refit_v16.tsc","de438s.bsp","m2020_edl_v01.bsp"]:
    sp.furnsh(os.path.join(SPD,k))
W0=sp.utc2et("2021-02-18T20:27:50"); W1=sp.utc2et("2021-02-18T20:43:49")
def frame_lonlat(fn):
    b=os.path.basename(fn).split("_"); et=sp.scs2e(-168,f"{int(b[2])}.{b[3][:3]}")
    if not (W0<=et<=W1): return None
    pos,_=sp.spkpos("-168031",et,"IAU_MARS","NONE","MARS"); r,lon,lat=sp.reclat(pos); return np.degrees(lon)%360,np.degrees(lat)
def hav(lo1,la1,lo2,la2):
    p1,p2=np.radians(la1),np.radians(la2); dl=np.radians(lo2-lo1); dp=p2-p1
    a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2; return 2*R_MARS*np.arcsin(np.sqrt(a))
def xy2ll(x,y): return (np.degrees(x/R_MARS))%360, np.degrees(y/R_MARS)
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
def tokens(m,tens,BS=16):
    P=[];C=[]
    for i in range(0,len(tens),BS):
        b=torch.stack(tens[i:i+BS]).to(dev)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=m.forward_features(b)
        P.append(F.normalize(f[:,PRE:,:].float(),dim=-1).cpu()); C.append(F.normalize(f[:,0,:].float(),dim=-1).cpu())
    return torch.cat(P),torch.cat(C).numpy()
def grid_xy(n):
    s=int(round(n**0.5)); yy,xx=np.mgrid[0:s,0:s]; return np.stack([xx.ravel(),yy.ravel()],1).astype(np.float32)
@torch.no_grad()
def geo_inliers(qp,gp,xy,ratio=0.9,tol=2.5,iters=100,rng=None):
    S=torch.matmul(qp,gp.transpose(0,1)); v12,i12=S.topk(2,dim=1); nn_q=i12[:,0]
    ratio_q=(1-v12[:,0])/(1-v12[:,1]+1e-6); nn_g=S.argmax(dim=0)
    mutual=(nn_g[nn_q]==torch.arange(len(qp),device=qp.device)); good=mutual&(ratio_q<ratio)
    qi=torch.where(good)[0].cpu().numpy()
    if len(qi)<6: return len(qi)
    gi=nn_q[good].cpu().numpy(); src=xy[qi]; dst=xy[gi]; best=0; r=rng or np.random.default_rng(0)
    for _ in range(iters):
        idx=r.choice(len(qi),3,replace=False); A=np.hstack([src[idx],np.ones((3,1))])
        try: Mx=np.linalg.lstsq(A,dst[idx],rcond=None)[0]
        except Exception: continue
        pred=np.hstack([src,np.ones((len(src),1))])@Mx; best=max(best,int(np.sum(np.linalg.norm(pred-dst,axis=1)<tol)))
    return best
# queries
files=sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png")); Q=[]; qlon=[]; qlat=[]
for f in files:
    ll=frame_lonlat(f)
    if ll is None: continue
    a=np.array(Image.open(f).convert("L"))
    if a.std()>18 and 15<a.mean()<240: Q.append(t518(a)); qlon.append(ll[0]); qlat.append(ll[1])
qlon=np.array(qlon); qlat=np.array(qlat); clon,clat=float(qlon.mean()),float(qlat.mean())
# gallery = 50km prior local map
JEZ=["E076_N16","E076_N20","E080_N16"]; allsh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar"))
gal=[]; glon=[]; glat=[]
for tag in JEZ:
    ps=[s for s in allsh if tag in s]
    if not ps: continue
    t=tarfile.open(ps[0]); names=set(x.name for x in t.getmembers())
    for base in [n[:-5] for n in names if n.endswith(".json")]:
        try: d=json.load(t.extractfile(base+".json"))
        except Exception: continue
        lon,lat=xy2ll((d["minx"]+d["maxx"])/2,(d["miny"]+d["maxy"])/2)
        if hav(clon,clat,lon,lat)<=RAD:
            a=np.load(io.BytesIO(t.extractfile(base+".npy").read()))[0]
            if a.std()<8: continue
            gal.append(t518(a)); glon.append(lon); glat.append(lat)
glon=np.array(glon); glat=np.array(glat)
log(f"=== LVS METRIC GEO-RERANK (SPICE GT) {time.strftime('%Y-%m-%d %H:%M')} | map={len(gal)} | {len(Q)} frames | K={K} ===")
log(f"{'encoder':<14}{'method':<14}{'medErr':>9}{'p90':>9}{'<2.6km':>8}{'<10km':>7}")
for name,fn in [("CLAY",build_clay),("descent-RC",build_rc)]:
    m=fn(); Gp,Gc=tokens(m,gal); Qp,Qc=tokens(m,Q); del m; torch.cuda.empty_cache()
    xy=grid_xy(Gp.shape[1]); order=np.argsort(-(Qc@Gc.T),axis=1)
    top_cls=order[:,0]; err_cls=hav(qlon,qlat,glon[top_cls],glat[top_cls])
    log(f"{name:<14}{'global-CLS':<14}{np.median(err_cls):>8.0f}m{np.percentile(err_cls,90):>8.0f}m{100*np.mean(err_cls<2600):>7.0f}%{100*np.mean(err_cls<10000):>6.0f}%")
    Gd=Gp.to(dev); rng=np.random.default_rng(0); top_geo=np.zeros(len(Q),int)
    for qi in range(len(Q)):
        cand=order[qi,:K]; q=Qp[qi].to(dev)
        sc=np.array([geo_inliers(q,Gd[c],xy,rng=rng) for c in cand]); top_geo[qi]=cand[int(np.argmax(sc))]
    del Gd; torch.cuda.empty_cache()
    err_geo=hav(qlon,qlat,glon[top_geo],glat[top_geo])
    log(f"{name:<14}{'geo-rerank':<14}{np.median(err_geo):>8.0f}m{np.percentile(err_geo,90):>8.0f}m{100*np.mean(err_geo<2600):>7.0f}%{100*np.mean(err_geo<10000):>6.0f}%")
log("(geo-rerank medErr < global-CLS = geometric verification improves REAL metric localization in the prior)")
log("DONE")

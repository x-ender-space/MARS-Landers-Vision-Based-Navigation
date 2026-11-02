#!/usr/bin/env python
"""Real-data NEES calibration for Head A (CPU-only, robust). Pixel-ZNCC on real CTX windows with
ground truth; reports NEES of the geometry-derived covariance (2-DOF -> calibrated ~2)."""
import glob, random, tarfile, io, time, os, numpy as np, torch, torch.nn.functional as F
from velarya.head_a.render_compare import align_translation
OUT="/mnt/mars-trn/corpus/eval_head_a_nees.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
M=int(os.environ.get("M","300")); W=252; GSD=5.0; PRIOR_PX=40.0
def appear(w,g):
    h,wd=w.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,wd),indexing="ij")
    w=(w*(1+g.uniform(-0.4,0.4)*xs+g.uniform(-0.4,0.4)*ys)).clamp(0,1)
    w=w.clamp(1e-4,1)**g.uniform(0.7,1.5); w=((w-0.5)*g.uniform(0.8,1.3)+0.5).clamp(0,1)
    hz,air=g.uniform(0.1,0.4),g.uniform(0.55,0.8); w=w*(1-hz)+air*hz
    s=g.uniform(0.8,1.8); t=w[None,None]; sm=F.interpolate(t,scale_factor=1/s,mode="bilinear",align_corners=False)
    w=F.interpolate(sm,size=(h,wd),mode="bilinear",align_corners=False)[0,0]
    return (w+torch.randn_like(w)*0.03).clamp(0,1)
sh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.seed(0); random.shuffle(sh)
tiles=[]
for s in sh:
    t=tarfile.open(s); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
    for m in ns[:6]:
        a=np.load(io.BytesIO(t.extractfile(m).read()))
        if a[0].std()>12: tiles.append(a[0])
        if len(tiles)>=M: break
    if len(tiles)>=M: break
log(f"=== HEAD A NEES {time.strftime('%Y-%m-%d %H:%M')} | M={len(tiles)} W={W} GSD={GSD} ===")
g=np.random.default_rng(7); lo=W//2+4; hi=512-W//2-4; nees=[]; errs=[]
for x in tiles:
    T=torch.from_numpy(x.astype(np.float32)/255.0)
    cx=int(g.integers(lo,hi)); cy=int(g.integers(lo,hi))
    px=int(np.clip(cx+g.uniform(-PRIOR_PX,PRIOR_PX),lo,hi)); py=int(np.clip(cy+g.uniform(-PRIOR_PX,PRIOR_PX),lo,hi))
    live=appear(T[cy-W//2:cy+W//2,cx-W//2:cx+W//2].clone(),g); ref=T[py-W//2:py+W//2,px-W//2:px+W//2].clone()
    a=align_translation(live.numpy(),ref.numpy())
    e=((np.array([px,py])-a.shift_xy_px)-np.array([cx,cy]))*GSD
    cov=a.cov_px*(GSD**2)
    nees.append(float(e@np.linalg.solve(cov,e))); errs.append(float(np.linalg.norm(e)))
nees=np.array(nees); errs=np.array(errs); good=errs<50
log(f"NEES pixel-ZNCC: all med={np.median(nees):.3f} | good(<50m,{100*good.mean():.0f}%) mean={nees[good].mean():.3f} med={np.median(nees[good]):.3f}")
log(f"  -> {'CONSERVATIVE (safe, under-confident)' if nees[good].mean()<2 else 'OVERCONFIDENT (unsafe!)' if nees[good].mean()>3 else 'CALIBRATED'}; suggested EKF cov-scale k={max(nees[good].mean()/2,1e-3):.3f}")
log("DONE")

#!/usr/bin/env python
"""Gate the longer-FM-run snapshots on the REAL LVS metric: for each checkpoint, LVS descent -> Jezero
CTX top-1. Find the best; adopt only if it beats the current RC (81%). Gallery/LVS built once."""
import glob, io, tarfile, time, os, random, numpy as np, torch, torch.nn.functional as F, timm
from PIL import Image
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5
OUT="/mnt/mars-trn/corpus/gate_fm_snapshots.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
CKPTS=[("CLAY",CLAY,"clay"),("RC(1500)","/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt","t.")]
for st in [500,1000,1500,2000,2500,3000,3500,4000]:
    CKPTS.append((f"s{st}", f"/mnt/mars-trn/checkpoints/fm_clay_vitl_dinov2_descent_s{st}.pt","t."))
JEZERO=["E076_N16","E076_N20","E080_N16"]
def t518(a):
    t=torch.from_numpy(a.astype(np.float32)); t=t/255.0 if t.max()>1.5 else t
    return F.interpolate(t[None,None],size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)[0]
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
def build(path,pref):
    m=vitl(); ck=torch.load(path,map_location="cpu",weights_only=False)
    sd=ck["state_dict"] if pref=="clay" else ck["model"]
    strip=14 if pref=="clay" else 2; key="model.teacher." if pref=="clay" else "t."
    m.load_state_dict({k[strip:]:v for k,v in sd.items() if k.startswith(key)},strict=False); return m.to(dev).eval()
@torch.no_grad()
def embed(m,stack,BS=16):
    o=[]
    for i in range(0,len(stack),BS):
        b=torch.stack(stack[i:i+BS]).to(dev)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=m.forward_features(b)
        o.append(F.normalize(f[:,0].float(),dim=-1).cpu().numpy())
    return np.concatenate(o)
# gallery + LVS built ONCE
random.seed(0); allsh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); gal=[]; isj=[]
def tiles_from(p,k):
    out=[]; t=tarfile.open(p); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
    for m in ns:
        a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
        if a.std()>12: out.append(a)
        if len(out)>=k: break
    return out
for tag in JEZERO:
    p=[s for s in allsh if tag in s]
    if p:
        for a in tiles_from(p[0],15): gal.append(a); isj.append(True)
for s in [s for s in allsh if not any(t in s for t in JEZERO)][:60]:
    for a in tiles_from(s,5): gal.append(a); isj.append(False)
    if sum(not j for j in isj)>=300: break
isj=np.array(isj); chance=100*isj.mean()
lcam=sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png")); Q=[]
for p in lcam:
    a=np.array(Image.open(p).convert("L"))
    if a.std()>18 and 15<a.mean()<240: Q.append(a)
log(f"=== GATE FM SNAPSHOTS on real LVS {time.strftime('%Y-%m-%d %H:%M')} | gallery={len(gal)} ({isj.sum()} Jez) LVS={len(Q)} chance top1 {chance:.0f}% ===")
gal_t=[t518(a) for a in gal]; q_t=[t518(a) for a in Q]
log(f"{'checkpoint':<12}{'top1':>7}{'top5':>7}")
best=None
for name,path,pref in CKPTS:
    try: m=build(path,pref)
    except Exception as e: log(f"{name:<12}  load err {e}"); continue
    G=embed(m,gal_t); Ql=embed(m,q_t); del m; torch.cuda.empty_cache()
    order=np.argsort(-(Ql@G.T),axis=1); top1=np.mean([isj[o[0]] for o in order])*100; top5=np.mean([isj[o[:5]].any() for o in order])*100
    log(f"{name:<12}{top1:>6.0f}%{top5:>6.0f}%")
    if name not in ("CLAY",) and (best is None or top1>best[1]): best=(name,top1)
log(f"BEST descent ckpt: {best[0]} @ {best[1]:.0f}% top1  (RC baseline 81%)")
log("DONE")

#!/usr/bin/env python
"""Frozen-kNN retrieval eval for the DINO-adapted FM: raw vs CLAY-only vs DINO-teacher vs DINO-student.
Same seed/tiles as eval_fm_knn.py so raw(~26%) and CLAY(~99%) reproduce as fixed reference points.
Go/no-go: did DINO adaptation PRESERVE CLAY's retrieval (unlike MAE's 66%)?"""
import glob, random, tarfile, io, time, numpy as np, torch, torch.nn.functional as F, timm
from velarya.fm.eval.retrieval import recall_at_k
dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); random.seed(0)
OUT="/mnt/mars-trn/corpus/eval_results_dino.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"; FM="/mnt/mars-trn/checkpoints/fm_clay_vitl_dino.pt"; PRE=5
shards=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.shuffle(shards)
tiles=[]; N=160
for s in shards:
    t=tarfile.open(s); npys=[m for m in t.getmembers() if m.name.endswith(".npy")]
    for m in random.sample(npys, min(20,len(npys))):
        a=np.load(io.BytesIO(t.extractfile(m).read()))
        if a.std()>8: tiles.append(a[0])
        if len(tiles)>=N: break
    if len(tiles)>=N: break
log(f"=== DINO eval {time.strftime('%Y-%m-%d %H:%M')} | tiles: {len(tiles)} | ckpt: {FM} ===")
def to518(x):
    t=torch.from_numpy(x).float()[None,None]/255.0
    t=F.interpolate(t,size=518,mode="bilinear",align_corners=False)
    return t.repeat(1,3,1,1)[0]
def aug(x, g):
    y=x.astype(np.float32)
    if g.random()<0.5: y=y[:,::-1]
    if g.random()<0.5: y=y[::-1,:]
    y=np.clip(y*g.uniform(0.85,1.15)+g.normal(0,4,y.shape),0,255)
    return y.astype(np.uint8)
G=np.random.default_rng(0)
v1=torch.stack([to518(aug(x,G)) for x in tiles]); v2=torch.stack([to518(aug(x,G)) for x in tiles])
labels=np.arange(len(tiles))
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0)
def build_clay():
    m=vitl(); ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    t={k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")}
    m.load_state_dict(t,strict=False); return m.to(dev).eval()
def build_dino(which):  # which in {"t.","s."} -> teacher / student backbone
    m=vitl(); ck=torch.load(FM,map_location="cpu",weights_only=False)
    sd={k[2:]:v for k,v in ck["model"].items() if k.startswith(which)}
    miss,unexp=m.load_state_dict(sd,strict=False)
    log(f"  [{which}] loaded {len(sd)} keys, missing={len(miss)} unexpected={len(unexp)} (step={ck.get('step')})")
    return m.to(dev).eval()
@torch.no_grad()
def embed(m, imgs, BS=32):
    out=[]
    for i in range(0,len(imgs),BS):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")):
            f=m.forward_features(imgs[i:i+BS].to(dev))
        out.append(F.normalize(f[:,PRE:,:].float().mean(1),dim=-1).cpu())
    return torch.cat(out).numpy()
def raw(imgs):
    x=F.interpolate(imgs[:,:1],size=16).reshape(len(imgs),-1).numpy()
    return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-9)
log(f"{'encoder':<24}{'R@1':>8}{'R@5':>8}")
runs=[("raw pixels", None),("CLAY-only (Earth)", lambda: build_clay()),
      ("DINO-teacher (Mars)", lambda: build_dino("t.")),("DINO-student (Mars)", lambda: build_dino("s."))]
for name,fn in runs:
    t0=time.time()
    if fn is None: g,q=raw(v1),raw(v2)
    else: m=fn(); g,q=embed(m,v1),embed(m,v2); del m; torch.cuda.empty_cache()
    r1=recall_at_k(q,labels,g,labels,k=1); r5=recall_at_k(q,labels,g,labels,k=5)
    log(f"{name:<24}{r1*100:>7.1f}%{r5*100:>7.1f}%   ({time.time()-t0:.0f}s)")
log("DONE")

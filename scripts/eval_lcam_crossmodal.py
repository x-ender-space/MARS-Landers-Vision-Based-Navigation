#!/usr/bin/env python
"""REAL cross-modal test: Mars 2020 LVS (LCAM) descent frames -> retrieve Jezero CTX orbital tiles.
Gallery = Jezero-region CTX tiles (ground-truth positives) + distractor CTX tiles from elsewhere.
Query = real Perseverance LVS descent PNGs. Measures whether the FM embeds real descent-camera terrain
closer to the correct orbital region than to random Mars terrain. Compares descent-FM vs CLAY."""
import glob, io, tarfile, time, os, numpy as np, torch, torch.nn.functional as F, timm
from PIL import Image
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5
OUT="/mnt/mars-trn/corpus/eval_lcam_results.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
DESC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
JEZERO_SHARDS=["E076_N16","E076_N20","E080_N16"]   # Jezero ~77.4E,18.4N
def t518(a):  # (H,W) uint8/float -> (3,518,518)
    t=torch.from_numpy(a.astype(np.float32)); t=t/255.0 if t.max()>1.5 else t
    t=F.interpolate(t[None,None],size=518,mode="bilinear",align_corners=False)
    return t.repeat(1,3,1,1)[0]
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
def build_clay():
    m=vitl(); ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    m.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False); return m.to(dev).eval()
def build_desc():
    m=vitl(); ck=torch.load(DESC,map_location="cpu")
    m.load_state_dict({k[2:]:v for k,v in ck["model"].items() if k.startswith("t.")},strict=False); return m.to(dev).eval()
@torch.no_grad()
def embed(m, tensors, BS=16):
    out=[]
    for i in range(0,len(tensors),BS):
        b=torch.stack(tensors[i:i+BS]).to(dev)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=m.forward_features(b)
        out.append(F.normalize(f[:,0].float(),dim=-1).cpu().numpy())
    return np.concatenate(out)
# --- gallery: Jezero CTX (positives) + distractors ---
import random; random.seed(0)
gal=[]; is_jez=[]
allsh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar"))
def tiles_from(shard_path, k):
    out=[]; t=tarfile.open(shard_path); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
    for m in ns:
        a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
        if a.std()>12: out.append(a)
        if len(out)>=k: break
    return out
for tag in JEZERO_SHARDS:
    p=[s for s in allsh if tag in s]
    if p:
        for a in tiles_from(p[0], 15): gal.append(a); is_jez.append(True)
dist_sh=[s for s in allsh if not any(t in s for t in JEZERO_SHARDS)]; random.shuffle(dist_sh)
for s in dist_sh[:60]:
    for a in tiles_from(s, 5): gal.append(a); is_jez.append(False)
    if sum(not j for j in is_jez)>=300: break
is_jez=np.array(is_jez); log(f"=== LCAM CROSS-MODAL {time.strftime('%Y-%m-%d %H:%M')} | gallery={len(gal)} ({is_jez.sum()} Jezero + {(~is_jez).sum()} distractors) ===")
# --- queries: real LVS descent PNGs (filter degenerate near-black/saturated) ---
lcam=sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png")); Q=[]
for p in lcam:
    a=np.array(Image.open(p).convert("L"))
    if a.std()>18 and a.mean()>15 and a.mean()<240: Q.append(a)
log(f"LVS frames: {len(lcam)} total, {len(Q)} usable (non-degenerate)")
gal_t=[t518(a) for a in gal]; q_t=[t518(a) for a in Q]
chance=100.0*is_jez.mean()
log(f"{'encoder':<14}{'top1=Jez':>10}{'top5':>8}{'top10':>8}{'medRank':>9}   (gallery {len(gal)}, chance top1 {chance:.0f}%)")
for name,fn in [("CLAY",build_clay),("descent-FM",build_desc)]:
    m=fn(); G=embed(m,gal_t); Ql=embed(m,q_t); del m; torch.cuda.empty_cache()
    sim=Ql@G.T  # (nq, ng)
    order=np.argsort(-sim,axis=1)
    top1=np.mean([is_jez[o[0]] for o in order])*100
    top5=np.mean([is_jez[o[:5]].any() for o in order])*100
    top10=np.mean([is_jez[o[:10]].any() for o in order])*100
    # median rank of the best-matching Jezero tile (1 = perfect)
    medrank=np.median([1+int(np.where(is_jez[o])[0][0]) for o in order])
    log(f"{name:<14}{top1:>9.0f}%{top5:>7.0f}%{top10:>7.0f}%{medrank:>9.0f}")
log("DONE")

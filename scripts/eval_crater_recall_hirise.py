#!/usr/bin/env python
"""#1 goal eval: crater-head recall on HiRISE tiles, HiRISE-tier FM vs CTX descent-FM.
Both frozen; train a small CraterHead (distill LoG) on each FM's dense features over HiRISE tiles;
report held-out recall/precision vs LoG. Higher recall for the tier = fine-scale pretraining helps."""
import glob, io, tarfile, time, os, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from velarya.head_b.crater_detect import detect_craters
from velarya.head_b.crater_head import CraterHead, heatmap_target, detect_from_heatmap
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5; GRID=37; INPUT=518
OUT="/mnt/mars-trn/corpus/eval_crater_recall_hirise.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
FMS=[("HiRISE-tier","/mnt/mars-trn/checkpoints/fm_mars_hirise_tier.pt"),
     ("CTX-descent-FM","/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt")]
N=int(os.environ.get("N","240"))
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=INPUT,in_chans=3,num_classes=0,dynamic_img_size=True)
def build(p):
    m=vitl(); ck=torch.load(p,map_location="cpu"); m.load_state_dict({k[2:]:v for k,v in ck["model"].items() if k.startswith("t.")},strict=False); return m.to(dev).eval()
@torch.no_grad()
def feats(m,tile):
    x=torch.from_numpy(tile.astype(np.float32)/255.0)[None,None]; x=F.interpolate(x,size=INPUT,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=m.forward_features(x.to(dev))
    p=f[0,PRE:,:].float().cpu().numpy(); n=int(round(p.shape[0]**0.5)); return p.reshape(n,n,-1)
# collect HiRISE tiles + LoG crater targets ONCE (tile pixel size ~ tile GSD; STRIDE = tilepx/GRID)
random.seed(0); sh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/hirise/*.tar")); random.shuffle(sh)
tiles=[]; craters=[]
for s in sh:
    t=tarfile.open(s); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
    for m in ns[:6]:
        a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
        if a.std()<12: continue
        cr=detect_craters(a, threshold=0.03, max_craters=120)
        if len(cr)<3: continue
        tiles.append(a); craters.append(np.array([c.uv for c in cr]))
        if len(tiles)>=N: break
    if len(tiles)>=N: break
STRIDE=512/GRID  # HiRISE tiles are 512 px
Y=np.stack([heatmap_target(uv,GRID,STRIDE,sigma=1.0) for uv in craters]); n=len(tiles); ntr=int(n*0.8)
log(f"=== CRATER RECALL on HiRISE {time.strftime('%Y-%m-%d %H:%M')} | tiles={n} train={ntr} (avg {np.mean([len(c) for c in craters]):.0f} craters/tile) ===")
log(f"{'FM':<16}{'recall':>8}{'prec':>7}")
for name,path in FMS:
    m=build(path)
    X=np.stack([feats(m,a) for a in tiles]); del m; torch.cuda.empty_cache()
    Xtr=torch.tensor(X[:ntr]).to(dev); Ytr=torch.tensor(Y[:ntr]).to(dev)
    head=CraterHead(in_dim=1024,hidden=256).to(dev); opt=torch.optim.Adam(head.parameters(),lr=1e-3); lf=nn.BCEWithLogitsLoss()
    for it in range(400):
        idx=torch.randperm(ntr)[:16]; opt.zero_grad(); loss=lf(head(Xtr[idx]),Ytr[idx]); loss.backward(); opt.step()
    head.eval(); tol=1.5*STRIDE; TP=FP=FN=0
    with torch.no_grad():
        for i in range(ntr,n):
            pr=torch.sigmoid(head(torch.tensor(X[i][None]).to(dev)))[0].cpu().numpy()
            uv_p,_=detect_from_heatmap(pr,STRIDE,threshold=0.4,max_craters=120); uv_t=craters[i]; matched=set()
            for p in uv_p:
                d=np.linalg.norm(uv_t-p,axis=1) if len(uv_t) else np.array([1e9]); j=int(np.argmin(d))
                if d[j]<tol and j not in matched: TP+=1; matched.add(j)
                else: FP+=1
            FN+=len(uv_t)-len(matched)
    log(f"{name:<16}{100*TP/max(TP+FN,1):>7.0f}%{100*TP/max(TP+FP,1):>6.0f}%")
log("(CTX descent-FM recall on CTX was 36% at grid-52; this is on HiRISE fine-scale tiles)")
log("DONE")

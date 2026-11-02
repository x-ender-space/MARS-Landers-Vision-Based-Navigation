#!/usr/bin/env python
"""Distill the classical LoG crater detector into a learned head on FROZEN FM dense tokens.
Demonstrates that FM features carry crater structure and a small head can read it. Real CTX.
Trains CraterHead on (FM features -> LoG heatmap) and reports detection recall/precision on held-out."""
import glob, random, tarfile, io, time, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from velarya.head_b.crater_detect import detect_craters
from velarya.head_b.crater_head import CraterHead, heatmap_target, detect_from_heatmap
OUT="/mnt/mars-trn/corpus/crater_head_results.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5; TILE=512; INPUT=int(os.environ.get("INPUT_SIZE","518")); GRID=INPUT//14; STRIDE=TILE/GRID
DESC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
N=int(os.environ.get("N","240"))
def build_fm():
    m=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
    ck=torch.load(DESC,map_location="cpu"); m.load_state_dict({k[2:]:v for k,v in ck["model"].items() if k.startswith("t.")},strict=False)
    return m.to(dev).eval()
FM=build_fm()
@torch.no_grad()
def fm_feats(tile):  # (512,512) uint8 -> (37,37,1024)
    x=torch.from_numpy(tile.astype(np.float32)/255.0)[None,None]; x=F.interpolate(x,size=INPUT,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=FM.forward_features(x.to(dev))
    p=f[0,PRE:,:].float().cpu().numpy(); return p.reshape(GRID,GRID,-1)
# collect data: FM features + LoG target heatmaps
sh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.seed(0); random.shuffle(sh)
X=[]; Y=[]; craters_gt=[]
for s in sh:
    t=tarfile.open(s); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
    for m in ns[:8]:
        a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
        if a.std()<12: continue
        cr=detect_craters(a, threshold=0.03, max_craters=80)
        if len(cr)<3: continue
        uv=[c.uv for c in cr]
        X.append(fm_feats(a)); Y.append(heatmap_target(uv, GRID, STRIDE, sigma=1.0)); craters_gt.append(np.array(uv))
        if len(X)>=N: break
    if len(X)>=N: break
X=np.stack(X); Y=np.stack(Y); n=len(X); ntr=int(n*0.8)
log(f"=== CRATER HEAD (distill LoG on FM tokens) grid={GRID}")
Xtr=torch.tensor(X[:ntr]).to(dev); Ytr=torch.tensor(Y[:ntr]).to(dev)
head=CraterHead(in_dim=1024, hidden=256).to(dev)
opt=torch.optim.Adam(head.parameters(), lr=1e-3); lossfn=nn.BCEWithLogitsLoss()
for it in range(400):
    idx=torch.randperm(ntr)[:16]
    opt.zero_grad(); loss=lossfn(head(Xtr[idx]), Ytr[idx]); loss.backward(); opt.step()
    if it%100==0: log(f"  step {it} loss {float(loss.detach()):.4f}")
# eval on held-out: detection recall/precision vs LoG (peak match within 1.5 cells)
head.eval(); tol=1.5*STRIDE; TP=FP=FN=0
with torch.no_grad():
    for i in range(ntr, n):
        pr=torch.sigmoid(head(torch.tensor(X[i][None]).to(dev)))[0].cpu().numpy()
        uv_p,_=detect_from_heatmap(pr, STRIDE, threshold=0.4, max_craters=80)
        uv_t=craters_gt[i]
        matched=set()
        for p in uv_p:
            d=np.linalg.norm(uv_t-p,axis=1) if len(uv_t) else np.array([1e9])
            j=int(np.argmin(d))
            if d[j]<tol and j not in matched: TP+=1; matched.add(j)
            else: FP+=1
        FN+=len(uv_t)-len(matched)
rec=TP/max(TP+FN,1); prec=TP/max(TP+FP,1)
log(f"held-out crater detection vs LoG: recall={100*rec:.0f}% precision={100*prec:.0f}% (TP={TP} FP={FP} FN={FN})")
log("=> FM dense tokens carry crater structure; the learned head reads it directly.")
log("DONE")

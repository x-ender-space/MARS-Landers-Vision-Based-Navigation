#!/usr/bin/env python
"""IMPROVEMENT #1: does a FINER localization grid lift crater recall past the token-grid cap?
Frozen RC FM. Three heads, SAME HiRISE tiles + LoG targets, judged at FIXED PIXEL tolerance,
compared FAIRLY via a detection-threshold sweep -> best-F1 + recall@matched-precision (a single
arbitrary threshold penalizes the fine grid). Fine winning at matched precision = architectural fix."""
import glob, io, tarfile, time, os, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from velarya.head_b.crater_detect import detect_craters
from velarya.head_b.crater_head import heatmap_target, detect_from_heatmap
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5; INPUT=518; TILEPX=512
RC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
OUT="/mnt/mars-trn/corpus/eval_crater_fine_vs_coarse.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
N=int(os.environ.get("N","320")); TOL_PX=float(os.environ.get("TOL_PX","6")); ITERS=int(os.environ.get("ITERS","1400"))
GC=37; GF=148; SC=TILEPX/GC; SF=TILEPX/GF
THR=[0.12,0.16,0.2,0.25,0.3,0.35,0.4,0.5,0.6]
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=INPUT,in_chans=3,num_classes=0,dynamic_img_size=True)
def build(p):
    m=vitl(); ck=torch.load(p,map_location="cpu"); m.load_state_dict({k[2:]:v for k,v in ck["model"].items() if k.startswith("t.")},strict=False); return m.to(dev).eval()
@torch.no_grad()
def feats(m,tile):
    x=torch.from_numpy(tile.astype(np.float32)/255.0)[None,None]; x=F.interpolate(x,size=INPUT,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=m.forward_features(x.to(dev))
    p=f[0,PRE:,:].float().cpu().numpy(); n=int(round(p.shape[0]**0.5)); return p.reshape(n,n,-1)
class Coarse(nn.Module):
    def __init__(s,d=1024,h=256): super().__init__(); s.n=nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,1))
    def forward(s,f,img=None): return s.n(f)[...,0]
class FineFeat(nn.Module):
    def __init__(s,d=1024,g=GF):
        super().__init__(); s.g=g; s.proj=nn.Conv2d(d,256,1)
        s.up=nn.Sequential(nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),nn.Conv2d(256,128,3,padding=1),nn.GELU(),
                           nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),nn.Conv2d(128,64,3,padding=1),nn.GELU(),nn.Conv2d(64,1,1))
    def forward(s,f,img=None):
        return F.interpolate(s.up(s.proj(f.permute(0,3,1,2))),size=s.g,mode="bilinear",align_corners=False)[:,0]
class FineFuse(nn.Module):
    def __init__(s,d=1024,g=GF):
        super().__init__(); s.g=g; s.proj=nn.Conv2d(d,256,1)
        s.up=nn.Sequential(nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),nn.Conv2d(256,128,3,padding=1),nn.GELU(),
                           nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),nn.Conv2d(128,64,3,padding=1),nn.GELU())
        s.stem=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.GELU(),nn.Conv2d(16,32,3,2,1),nn.GELU(),nn.Conv2d(32,32,3,1,1),nn.GELU())
        s.headc=nn.Sequential(nn.Conv2d(64+32,64,3,padding=1),nn.GELU(),nn.Conv2d(64,1,1))
    def forward(s,f,img):
        x=F.interpolate(s.up(s.proj(f.permute(0,3,1,2))),size=s.g,mode="bilinear",align_corners=False)
        si=F.interpolate(s.stem(img),size=s.g,mode="bilinear",align_corners=False)
        return s.headc(torch.cat([x,si],1))[:,0]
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
n=len(tiles); ntr=int(n*0.8)
Yc=np.stack([heatmap_target(uv,GC,SC,sigma=1.0) for uv in craters])
Yf=np.stack([heatmap_target(uv,GF,SF,sigma=1.5) for uv in craters])
log(f"=== CRATER FINE vs COARSE (PR-sweep) {time.strftime('%Y-%m-%d %H:%M')} | tiles={n} train={ntr} avg {np.mean([len(c) for c in craters]):.0f}/tile | TOL={TOL_PX}px iters={ITERS} ===")
m=build(RC); X=np.stack([feats(m,a) for a in tiles]); del m; torch.cuda.empty_cache()
Xt=torch.tensor(X).to(dev); IMG=torch.tensor(np.stack(tiles)).float().div(255.0)[:,None].to(dev)
def pr_at(head,is_fine,use_img,thr):
    S=SF if is_fine else SC; TP=FP=FN=0
    with torch.no_grad():
        for i in range(ntr,n):
            pr=torch.sigmoid(head(Xt[i:i+1],IMG[i:i+1]) if use_img else head(Xt[i:i+1]))[0].cpu().numpy()
            uv_p,_=detect_from_heatmap(pr,S,threshold=thr,max_craters=150); uv_t=craters[i]; matched=set()
            for p in uv_p:
                d=np.linalg.norm(uv_t-p,axis=1) if len(uv_t) else np.array([1e9]); j=int(np.argmin(d))
                if d[j]<TOL_PX and j not in matched: TP+=1; matched.add(j)
                else: FP+=1
            FN+=len(uv_t)-len(matched)
    return 100*TP/max(TP+FN,1), 100*TP/max(TP+FP,1)
def train(head,Y,use_img):
    Yt=torch.tensor(Y).to(dev); opt=torch.optim.Adam(head.parameters(),lr=1e-3); lf=nn.BCEWithLogitsLoss()
    head.train()
    for it in range(ITERS):
        idx=torch.randperm(ntr)[:12]; opt.zero_grad()
        out=head(Xt[idx],IMG[idx]) if use_img else head(Xt[idx])
        lf(out,Yt[idx]).backward(); opt.step()
    head.eval(); return head
log(f"{'head':<11}{'grid':>7}{'bestF1_R':>10}{'bestF1_P':>10}{'F1':>6}{'R@P>=35':>9}")
for name,mk,Y,is_fine,use_img in [("coarse",Coarse,Yc,False,False),("fine-feat",FineFeat,Yf,True,False),("fine-fuse",FineFuse,Yf,True,True)]:
    h=mk().to(dev); train(h,Y,use_img)
    pts=[(pr_at(h,is_fine,use_img,t)) for t in THR]
    f1s=[(2*r*p/max(r+p,1e-9),r,p) for r,p in pts]; bf1,br,bp=max(f1s)
    rp=[r for r,p in pts if p>=35]; ratp=max(rp) if rp else 0.0
    g=GF if is_fine else GC
    log(f"{name:<11}{g:>4}x{g:<2}{br:>9.0f}%{bp:>9.0f}%{bf1:>6.0f}{ratp:>8.0f}%")
log("(fine bestF1-recall and R@P>=35 exceeding coarse = finer grid lifts crater localization)")
log("DONE")

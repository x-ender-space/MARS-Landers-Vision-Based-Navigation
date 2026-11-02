#!/usr/bin/env python
"""#5: multi-site generalization. Same-modal instance retrieval (hard-augmented query -> clean gallery)
broken down by GEOGRAPHICALLY DIVERSE regions (equator->pole, spread lon, incl. Jezero). Uniform R@1
across regions = the FM generalizes; a Jezero outlier = terrain-specific. CLAY vs descent-RC.
(Real cross-modal descent multi-site is data-blocked: only Jezero has real LVS frames.)"""
import glob, io, tarfile, os, time, math, random, numpy as np, torch, torch.nn.functional as F, timm
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5; random.seed(0); torch.manual_seed(0)
OUT="/mnt/mars-trn/corpus/eval_multisite.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
RC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
REGIONS=["E000_N00","E024_N44","E048_N72","E076_N16","E120_N08","E180_N32","E240_N60","E300_N20"]
NPER=int(os.environ.get("NPER","60"))
def t518(a):
    t=torch.from_numpy(a.astype(np.float32)); t=t/255.0 if t.max()>1.5 else t
    return F.interpolate(t[None,None],size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)[0]
def gblur(t,s):
    k=max(3,int(2*round(2*s)+1)); x=torch.arange(k)-k//2; g=torch.exp(-(x.float()**2)/(2*s*s)); g/=g.sum()
    ker=(g[:,None]*g[None,:])[None,None]; return F.conv2d(t,ker,padding=k//2)
def hard_aug(a,g):  # hard same-modal query: RRC + rot + photometric + blur + noise + coarse-GSD
    y=torch.from_numpy(a.astype(np.float32)/255.0)[None,None]; H=512
    s=g.uniform(0.5,0.85); ch=int(H*s); i=int(g.integers(0,H-ch+1)); j=int(g.integers(0,H-ch+1)); y=y[:,:,i:i+ch,j:j+ch]
    kk=int(g.integers(0,4)); y=torch.rot90(y,kk,dims=(2,3))
    y=y.clamp(1e-4,1)**g.uniform(0.6,1.6); y=((y-0.5)*g.uniform(0.7,1.3)+0.5).clamp(0,1)
    if g.random()<0.7: y=gblur(y,g.uniform(0.6,1.8))
    sc=g.uniform(0.4,1.0); ds=max(32,int(y.shape[-1]*sc)); y=F.interpolate(y,size=ds,mode="bilinear",align_corners=False)
    y=(y+torch.randn_like(y)*g.uniform(0.01,0.05)).clamp(0,1)
    return t518(y[0,0].numpy())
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
allsh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar"))
clean=[]; reg=[]; gd=np.random.default_rng(0)
used=[]
for tag in REGIONS:
    ps=[s for s in allsh if tag in s]
    if not ps: continue
    t=tarfile.open(ps[0]); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns); c=0
    for m in ns:
        a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
        if a.std()<10: continue
        clean.append(a); reg.append(tag); c+=1
        if c>=NPER: break
    used.append((tag,c))
reg=np.array(reg); clean_t=[t518(a) for a in clean]; query_t=[hard_aug(a,gd) for a in clean]
log(f"=== MULTI-SITE GENERALIZATION {time.strftime('%Y-%m-%d %H:%M')} | {len(clean)} tiles across {len(used)} regions ({NPER}/region) ===")
log("regions: "+", ".join(f"{t}:{c}" for t,c in used))
hdr=f"{'encoder':<12}" + "".join(f"{t[:8]:>9}" for t,_ in used) + f"{'MEAN':>7}{'MIN':>6}{'STD':>6}"
log(hdr)
for name,fn in [("CLAY",build_clay),("descent-RC",build_rc)]:
    m=fn(); G=embed(m,clean_t); Qy=embed(m,query_t); del m; torch.cuda.empty_cache()
    order=np.argsort(-(Qy@G.T),axis=1)
    hit=np.array([order[i,0]==i for i in range(len(clean))])  # exclude self? query i's positive is clean i
    per=[]
    for t,_ in used:
        mask=reg==t; per.append(100*hit[mask].mean())
    row=f"{name:<12}"+"".join(f"{p:>8.0f}%" for p in per)+f"{np.mean(per):>6.0f}%{np.min(per):>5.0f}%{np.std(per):>5.0f}"
    log(row)
log("(uniform R@1 across regions + low STD = generalizes; Jezero E076_N16 not an outlier = not terrain-specific)")
log("DONE")

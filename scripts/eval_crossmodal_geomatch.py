#!/usr/bin/env python
"""(b) Geometry-verified dense matcher (the production form of #3). Upgrades naive chamfer to:
  mutual-NN patch correspondences + Lowe ratio test + RANSAC affine consistency -> inlier count as score.
Low-texture background patches match everything (chamfer's failure); geometric consistency rejects them.
Blind descent->orbital + re-rank over global-CLS shortlist. Compares: global-CLS, dense-chamfer(#3),
geo-verified. Synthetic descent, exact-tile GT. CLAY + RC."""
import glob, random, tarfile, io, time, math, os, numpy as np, torch, torch.nn.functional as F, timm
dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); random.seed(0); PRE=5
OUT="/mnt/mars-trn/corpus/eval_crossmodal_geomatch.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
RC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
NG=int(os.environ.get("NG","400")); NQ=int(os.environ.get("NQ","80")); K=int(os.environ.get("K","20"))
def t518(y):
    t=torch.from_numpy(np.ascontiguousarray(y,dtype=np.float32))[None,None] if isinstance(y,np.ndarray) else y
    return F.interpolate(t,size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)[0]
def gblur(t,s):
    k=max(3,int(2*round(2*s)+1)); x=torch.arange(k)-k//2; g=torch.exp(-(x.float()**2)/(2*s*s)); g/=g.sum()
    ker=(g[:,None]*g[None,:])[None,None]; return F.conv2d(t,ker,padding=k//2)
def warp(t,g):
    _,_,h,w=t.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing="ij")
    px,py=g.uniform(-0.30,0.30),g.uniform(-0.30,0.30); den=(1+px*xs+py*ys).clamp(min=0.35); xs,ys=xs/den,ys/den
    a=g.uniform(-0.4,0.4); ca,sa=math.cos(a),math.sin(a); sh=g.uniform(-0.2,0.2); scx,scy=g.uniform(0.9,1.25),g.uniform(0.9,1.25)
    grid=torch.stack([scx*(ca*xs-sa*ys)+sh*ys, scy*(sa*xs+ca*ys)],-1).unsqueeze(0)
    return F.grid_sample(t,grid,mode="bilinear",padding_mode="reflection",align_corners=False)
def clean(x): return t518(x.astype(np.float32)/255.0)
def descent(x,g):
    y=torch.from_numpy(x.astype(np.float32)/255.0)[None,None]; H=512; s=g.uniform(0.30,0.70); ch=int(H*s)
    i=int(g.integers(0,H-ch+1)); j=int(g.integers(0,H-ch+1)); y=warp(y[:,:,i:i+ch,j:j+ch],g)
    _,_,h,w=y.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing="ij")
    y=(y*(1+g.uniform(-0.5,0.5)*xs+g.uniform(-0.5,0.5)*ys)).clamp(0,1); y=y.clamp(1e-4,1)**g.uniform(0.6,1.6)
    y=((y-0.5)*g.uniform(0.7,1.3)+0.5).clamp(0,1); hz,air=g.uniform(0.10,0.45),g.uniform(0.55,0.80); y=y*(1-hz)+air*hz
    y=gblur(y,g.uniform(0.8,2.2)); y=(y+torch.randn_like(y)*g.uniform(0.01,0.05)).clamp(0,1)
    q=int(g.integers(6,16)); y=(y*q).round()/q; return t518(y)
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
def build_clay():
    m=vitl(); ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    m.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False); return m.to(dev).eval()
def build_rc():
    m=vitl(); ck=torch.load(RC,map_location="cpu",weights_only=False)
    m.load_state_dict({k[2:]:v for k,v in ck["model"].items() if k.startswith("t.")},strict=False); return m.to(dev).eval()
@torch.no_grad()
def tokens(model,stack,BS=16):
    P=[];C=[]
    for k in range(0,stack.shape[0],BS):
        b=stack[k:k+BS]
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=model.forward_features(b.to(dev))
        P.append(F.normalize(f[:,PRE:,:].float(),dim=-1).cpu()); C.append(F.normalize(f[:,0,:].float(),dim=-1).cpu())
    return torch.cat(P),torch.cat(C).numpy()
def grid_xy(n):
    s=int(round(n**0.5)); yy,xx=np.mgrid[0:s,0:s]; return np.stack([xx.ravel(),yy.ravel()],1).astype(np.float32), s
@torch.no_grad()
def cham(qp,gp): return float(torch.matmul(qp,gp.transpose(0,1)).max(dim=1).values.mean())
@torch.no_grad()
def geo_inliers(qp,gp,xy,ratio=0.9,tol=2.5,iters=120,rng=None):
    # mutual-NN + Lowe ratio -> putative correspondences, then RANSAC affine -> inlier count
    S=torch.matmul(qp,gp.transpose(0,1))  # (P,P) sims
    v12,i12=S.topk(2,dim=1); nn_q=i12[:,0]; ratio_q=(1-v12[:,0])/(1-v12[:,1]+1e-6)  # smaller = more distinctive
    nn_g=S.argmax(dim=0)  # gallery->query best
    mutual=(nn_g[nn_q]==torch.arange(len(qp),device=qp.device))
    good=mutual & (ratio_q<ratio)
    qi=torch.where(good)[0].cpu().numpy()
    if len(qi)<6: return len(qi)
    gi=nn_q[good].cpu().numpy(); src=xy[qi]; dst=xy[gi]
    best=0; r=rng or np.random.default_rng(0)
    for _ in range(iters):
        idx=r.choice(len(qi),3,replace=False)
        A=np.hstack([src[idx],np.ones((3,1))])
        try: Mx=np.linalg.lstsq(A,dst[idx],rcond=None)[0]
        except Exception: continue
        pred=np.hstack([src,np.ones((len(src),1))])@Mx
        inl=int(np.sum(np.linalg.norm(pred-dst,axis=1)<tol))
        if inl>best: best=inl
    return best
def retr(sim,gt):
    order=np.argsort(-sim,axis=1); r1=np.mean([order[i,0]==gt[i] for i in range(len(gt))])*100
    r5=np.mean([gt[i] in order[i,:5] for i in range(len(gt))])*100
    ranks=[int(np.where(order[i]==gt[i])[0][0])+1 for i in range(len(gt))]; return r1,r5,float(np.median(ranks))
def main():
    shards=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.shuffle(shards); tiles=[]
    for s in shards:
        t=tarfile.open(s); npys=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(npys)
        for m in npys[:8]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))
            if a[0].std()>8: tiles.append(a[0])
            if len(tiles)>=NG: break
        if len(tiles)>=NG: break
    tiles=tiles[:NG]; gt=np.arange(NQ)
    log(f"=== CROSS-MODAL GEO-MATCH {time.strftime('%Y-%m-%d %H:%M')} | gallery={len(tiles)} queries={NQ} rerankK={K} ===")
    clean_stack=torch.stack([clean(x) for x in tiles]); gd=np.random.default_rng(1)
    desc_stack=torch.stack([descent(tiles[k],gd) for k in range(NQ)])
    log(f"{'encoder':<12}{'method':<20}{'R@1':>7}{'R@5':>7}{'medRk':>7}")
    for name,fn in [("CLAY",build_clay),("descent-RC",build_rc)]:
        m=fn(); Gp,Gc=tokens(m,clean_stack); Qp,Qc=tokens(m,desc_stack); del m; torch.cuda.empty_cache()
        xy,_=grid_xy(Gp.shape[1]); order=np.argsort(-(Qc@Gc.T),axis=1)
        r=retr(Qc@Gc.T,gt); log(f"{name:<12}{'global-CLS':<20}{r[0]:>7.1f}{r[1]:>7.1f}{r[2]:>7.0f}")
        Gd=Gp.to(dev)
        # blind chamfer + blind geo (full gallery)
        simc=np.zeros((NQ,len(tiles)),np.float32); simg=np.zeros((NQ,len(tiles)),np.float32); rng=np.random.default_rng(0)
        for qi in range(NQ):
            q=Qp[qi].to(dev)
            for b in range(len(tiles)):
                simc[qi,b]=cham(q,Gd[b])
            # geo only over CLS top-K (blind-geo over full gallery is too slow); score shortlist
            for b in order[qi,:K]:
                simg[qi,b]=geo_inliers(q,Gd[b],xy,rng=rng)
        rc=retr(simc,gt); log(f"{name:<12}{'dense-chamfer(#3)':<20}{rc[0]:>7.1f}{rc[1]:>7.1f}{rc[2]:>7.0f}")
        # rerank global-CLS top-K by geo inliers
        rr1=rr5=0; rks=[]
        for qi in range(NQ):
            cand=order[qi,:K]; sc=simg[qi,cand]; ro=cand[np.argsort(-sc)]
            rr1+= ro[0]==gt[qi]; rr5+= gt[qi] in ro[:5]
            rks.append((int(np.where(ro==gt[qi])[0][0])+1) if gt[qi] in ro else K+1)
        log(f"{name:<12}{'geo-rerank(K)':<20}{100*rr1/NQ:>7.1f}{100*rr5/NQ:>7.1f}{np.median(rks):>7.0f}")
        del Gd; torch.cuda.empty_cache()
    log("(geo-rerank R@1 > chamfer/global = geometric consistency fixes #3's top-1 weakness)")
    log("DONE")
main()

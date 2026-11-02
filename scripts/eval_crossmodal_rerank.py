#!/usr/bin/env python
"""IMPROVEMENT #3 (deployable form): dense chamfer as a RE-RANKER over the global prior's shortlist.
This is how TRN actually works (coarse prior -> small candidate set -> precise match). Global-CLS picks
top-K candidates; dense chamfer re-ranks them. Report R@1/R@5 global vs after-rerank, per encoder + K."""
import glob, random, tarfile, io, time, math, os, numpy as np, torch, torch.nn.functional as F, timm
dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); random.seed(0)
OUT="/mnt/mars-trn/corpus/eval_crossmodal_rerank.txt"; PRE=5
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
RC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
NG=int(os.environ.get("NG","400")); NQ=int(os.environ.get("NQ","80")); KS=[10,20]
def t518(y):
    t=torch.from_numpy(np.ascontiguousarray(y,dtype=np.float32))[None,None] if isinstance(y,np.ndarray) else y
    return F.interpolate(t,size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)[0]
def gblur(t,sigma):
    k=max(3,int(2*round(2*sigma)+1)); x=torch.arange(k)-k//2
    g1=torch.exp(-(x.float()**2)/(2*sigma*sigma)); g1/=g1.sum(); ker=(g1[:,None]*g1[None,:])[None,None]
    return F.conv2d(t,ker,padding=k//2)
def warp(t,g):
    _,_,h,w=t.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing="ij")
    px,py=g.uniform(-0.30,0.30),g.uniform(-0.30,0.30); den=(1+px*xs+py*ys).clamp(min=0.35); xs,ys=xs/den,ys/den
    a=g.uniform(-0.4,0.4); ca,sa=math.cos(a),math.sin(a); sh=g.uniform(-0.2,0.2)
    scx,scy=g.uniform(0.9,1.25),g.uniform(0.9,1.25)
    grid=torch.stack([scx*(ca*xs-sa*ys)+sh*ys, scy*(sa*xs+ca*ys)],-1).unsqueeze(0)
    return F.grid_sample(t,grid,mode="bilinear",padding_mode="reflection",align_corners=False)
def clean(x): return t518(x.astype(np.float32)/255.0)
def descent(x,g):
    y=torch.from_numpy(x.astype(np.float32)/255.0)[None,None]
    H=512; s=g.uniform(0.30,0.70); ch=int(H*s); i=int(g.integers(0,H-ch+1)); j=int(g.integers(0,H-ch+1))
    y=warp(y[:,:,i:i+ch,j:j+ch],g)
    _,_,h,w=y.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing="ij")
    y=(y*(1+g.uniform(-0.5,0.5)*xs+g.uniform(-0.5,0.5)*ys)).clamp(0,1)
    y=y.clamp(1e-4,1)**g.uniform(0.6,1.6); y=((y-0.5)*g.uniform(0.7,1.3)+0.5).clamp(0,1)
    hz,air=g.uniform(0.10,0.45),g.uniform(0.55,0.80); y=y*(1-hz)+air*hz
    y=gblur(y,g.uniform(0.8,2.2)); y=(y+torch.randn_like(y)*g.uniform(0.01,0.05)).clamp(0,1)
    q=int(g.integers(6,16)); y=(y*q).round()/q
    return t518(y)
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
@torch.no_grad()
def cham(qp,gp):  # qp (p,d) gp (p,d) -> scalar chamfer
    s=torch.matmul(qp,gp.transpose(0,1)); return float(s.max(dim=1).values.mean())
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
    log(f"=== CROSS-MODAL RE-RANK {time.strftime('%Y-%m-%d %H:%M')} | gallery={len(tiles)} queries={NQ} ===")
    clean_stack=torch.stack([clean(x) for x in tiles]); gd=np.random.default_rng(1)
    desc_stack=torch.stack([descent(tiles[k],gd) for k in range(NQ)])
    log(f"{'encoder':<12}{'method':<18}{'R@1':>7}{'R@5':>7}")
    for name,fn in [("CLAY",build_clay),("descent-RC",build_rc)]:
        m=fn(); Gp,Gc=tokens(m,clean_stack); Qp,Qc=tokens(m,desc_stack); del m; torch.cuda.empty_cache()
        sim=Qc@Gc.T; order=np.argsort(-sim,axis=1)
        r1=np.mean([order[i,0]==gt[i] for i in range(NQ)])*100
        r5=np.mean([gt[i] in order[i,:5] for i in range(NQ)])*100
        log(f"{name:<12}{'global-CLS':<18}{r1:>7.1f}{r5:>7.1f}")
        Gpd=Gp.to(dev)
        for K in KS:
            rr1=rr5=0
            for i in range(NQ):
                cand=order[i,:K]; qp=Qp[i].to(dev)
                cs=np.array([cham(qp,Gpd[c]) for c in cand]); ro=cand[np.argsort(-cs)]
                rr1+= ro[0]==gt[i]; rr5+= gt[i] in ro[:5]
            log(f"{name:<12}{('rerank-dense K='+str(K)):<18}{100*rr1/NQ:>7.1f}{100*rr5/NQ:>7.1f}")
        del Gpd; torch.cuda.empty_cache()
    log("(rerank R@1 > global-CLS R@1 = dense re-ranking of the prior shortlist is the deployable win)")
    log("DONE")
main()

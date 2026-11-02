#!/usr/bin/env python
"""IMPROVEMENT #3: does DENSE local-feature matching beat GLOBAL pooling for blind descent->orbital?
A descent frame is a warped SUB-CROP of a tile; global embeddings wash that out (~1-2% blind R@1).
Dense chamfer over FM patch tokens should recover local correspondences. Exact-tile GT (descent k <- tile k).
Compares, per encoder (CLAY, RC descent-FM): global-mean, global-CLS, dense-chamfer."""
import glob, random, tarfile, io, time, math, os, numpy as np, torch, torch.nn.functional as F, timm
dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); random.seed(0)
OUT="/mnt/mars-trn/corpus/eval_crossmodal_dense.txt"; PRE=5
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
RC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
NG=int(os.environ.get("NG","400")); NQ=int(os.environ.get("NQ","40"))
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
    P=[];M=[];C=[]
    for k in range(0,stack.shape[0],BS):
        b=stack[k:k+BS]
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=model.forward_features(b.to(dev))
        pt=f[:,PRE:,:].float()                        # (B,1369,d)
        P.append(F.normalize(pt,dim=-1).cpu())        # per-patch normalized (for dense)
        M.append(F.normalize(pt.mean(1),dim=-1).cpu())# global mean
        C.append(F.normalize(f[:,0,:].float(),dim=-1).cpu())
    return torch.cat(P),torch.cat(M).numpy(),torch.cat(C).numpy()
def retr(sim,gt):
    order=np.argsort(-sim,axis=1); r1=r5=0; ranks=[]
    for i in range(len(gt)):
        r=int(np.where(order[i]==gt[i])[0][0]); ranks.append(r+1)
        r1+=r<1; r5+=r<5
    return 100*r1/len(gt),100*r5/len(gt),float(np.median(ranks))
@torch.no_grad()
def dense_sim(Qp,Gp):   # Qp (nq,p,d) Gp (ng,p,d) -> chamfer score (nq,ng)
    Gd=Gp.to(dev)       # (ng,p,d)
    out=np.zeros((Qp.shape[0],Gp.shape[0]),dtype=np.float32)
    for qi in range(Qp.shape[0]):
        q=Qp[qi].to(dev)            # (p,d)
        for b in range(0,Gd.shape[0],40):
            gb=Gd[b:b+40]           # (nb,p,d)
            s=torch.einsum("pd,ngd->npg",q,gb)   # (nb? -> ) careful dims
        # recompute properly below
        break
    return out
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
    log(f"=== CROSS-MODAL DENSE {time.strftime('%Y-%m-%d %H:%M')} | gallery={len(tiles)} queries={NQ} (exact-tile GT) ===")
    clean_stack=torch.stack([clean(x) for x in tiles])
    gd=np.random.default_rng(1); desc_stack=torch.stack([descent(tiles[k],gd) for k in range(NQ)])
    log(f"{'encoder/method':<22}{'R@1':>7}{'R@5':>7}{'medRk':>7}")
    for name,fn in [("CLAY",build_clay),("descent-RC",build_rc)]:
        m=fn()
        Gp,Gm,Gc=tokens(m,clean_stack); Qp,Qm,Qc=tokens(m,desc_stack); del m; torch.cuda.empty_cache()
        r=retr(Qm@Gm.T,gt); log(f"{name+'/global-mean':<22}{r[0]:>7.1f}{r[1]:>7.1f}{r[2]:>7.0f}")
        r=retr(Qc@Gc.T,gt); log(f"{name+'/global-CLS':<22}{r[0]:>7.1f}{r[1]:>7.1f}{r[2]:>7.0f}")
        # dense chamfer: for each query, mean over its patches of max sim to any gallery patch (per gallery tile)
        Gdev=Gp.to(dev)  # (ng,p,d)
        sim=np.zeros((NQ,len(tiles)),dtype=np.float32)
        for qi in range(NQ):
            q=Qp[qi].to(dev)  # (p,d)
            for b in range(0,Gdev.shape[0],40):
                gb=Gdev[b:b+40]                       # (nb,p,d)
                s=torch.einsum("pd,ngd-> npg".replace(" ",""),q,gb)  # (nb,p_g?) -> need (nb,pq,pg)
                s=torch.matmul(q.unsqueeze(0),gb.transpose(1,2))      # (nb,pq,pg)
                cham=s.max(dim=2).values.mean(dim=1)                  # (nb,)
                sim[qi,b:b+gb.shape[0]]=cham.float().cpu().numpy()
        del Gdev; torch.cuda.empty_cache()
        r=retr(sim,gt); log(f"{name+'/dense-chamfer':<22}{r[0]:>7.1f}{r[1]:>7.1f}{r[2]:>7.0f}")
    log("(dense-chamfer R@1 >> global = local matching recovers blind cross-modal retrieval)")
    log("DONE")
main()

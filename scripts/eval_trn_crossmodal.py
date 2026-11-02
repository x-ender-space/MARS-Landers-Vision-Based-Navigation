#!/usr/bin/env python
"""Cross-modal TRN retrieval: synthetic DESCENT frame (query) -> ORBITAL tile (gallery).
Descent-domain sim (oblique perspective + illumination gradient/gamma + haze + sensor blur/noise/JPEG +
cross-GSD zoom). Views PRECOMPUTED ONCE (reused across encoders). Ranks raw/CLAY/instance-FM/geo-boost."""
import glob, random, tarfile, io, time, math, os, traceback, numpy as np, torch, torch.nn.functional as F, timm
dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); random.seed(0)
OUT="/mnt/mars-trn/corpus/eval_trn_results.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"; PRE=5
CORE="/mnt/mars-trn/checkpoints/fm_mars_dinov2core_step1500_beatsCLAY.pt"
GEOB="/mnt/mars-trn/checkpoints/fm_mars_dinov2_ibot_step1500_geoboost.pt"
N=int(os.environ.get("N","1000"))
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
def build_pref(p,pref="t."):
    m=vitl(); ck=torch.load(p,map_location="cpu",weights_only=False)
    m.load_state_dict({k[len(pref):]:v for k,v in ck["model"].items() if k.startswith(pref)},strict=False); return m.to(dev).eval()
@torch.no_grad()
def embed(model,stack,BS=24):
    mo=[];co=[]
    for k in range(0,stack.shape[0],BS):
        b=stack[k:k+BS]
        if model is None:
            x=F.interpolate(b[:,:1],16).reshape(len(b),-1).numpy(); x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-9); mo.append(x); co.append(x); continue
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=model.forward_features(b.to(dev))
        mo.append(F.normalize(f[:,PRE:,:].float().mean(1),dim=-1).cpu().numpy()); co.append(F.normalize(f[:,0,:].float(),dim=-1).cpu().numpy())
    return np.concatenate(mo),np.concatenate(co)
def retr(Q,G,ks=(1,5)):
    sim=Q@G.T; order=np.argsort(-sim,axis=1); pos=np.arange(len(Q)); hit={k:0 for k in ks}; ap=0.0
    for i in range(len(Q)):
        r=np.where(order[i]==pos[i])[0]
        if len(r)==0: continue
        rk=int(r[0]); ap+=1.0/(rk+1)
        for k in ks:
            if rk<k: hit[k]+=1
    return {k:100.0*hit[k]/len(Q) for k in ks}, 100.0*ap/len(Q)
def main():
    shards=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.shuffle(shards); tiles=[]
    for s in shards:
        t=tarfile.open(s); npys=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(npys)
        for m in npys[:8]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))
            if a[0].std()>8: tiles.append(a[0])
            if len(tiles)>=N: break
        if len(tiles)>=N: break
    M=len(tiles); log(f"=== CROSS-MODAL TRN {time.strftime('%Y-%m-%d %H:%M')} | gallery={M} tiles ===")
    log("  precomputing views (once)...")
    clean_stack=torch.stack([clean(x) for x in tiles])
    gd=np.random.default_rng(1); desc=[]
    for k,x in enumerate(tiles):
        desc.append(descent(x,gd))
        if k and k%200==0: log(f"  descent sim {k}/{M}")
    desc_stack=torch.stack(desc); log("  views ready; embedding encoders...")
    log(f"{'encoder/pool':<22}{'R@1':>7}{'R@5':>7}{'mAP':>7}   (descent->orbital)")
    for name,fn in [("raw",lambda:None),("CLAY",build_clay),("instance-FM(core)",lambda:build_pref(CORE)),("geo-boost-FM",lambda:build_pref(GEOB))]:
        m=fn(); Gm,Gc=embed(m,clean_stack); Qm,Qc=embed(m,desc_stack)
        if m is not None: del m; torch.cuda.empty_cache()
        if name=="raw":
            r,ap=retr(Qm,Gm); log(f"{'raw':<22}{r[1]:>7.1f}{r[5]:>7.1f}{ap:>7.1f}")
        else:
            rm,am=retr(Qm,Gm); rc,ac=retr(Qc,Gc)
            log(f"{name+'/mean':<22}{rm[1]:>7.1f}{rm[5]:>7.1f}{am:>7.1f}")
            log(f"{name+'/cls':<22}{rc[1]:>7.1f}{rc[5]:>7.1f}{ac:>7.1f}")
    log("DONE")
if __name__=="__main__":
    try: main()
    except Exception: log("ERROR:\n"+traceback.format_exc())

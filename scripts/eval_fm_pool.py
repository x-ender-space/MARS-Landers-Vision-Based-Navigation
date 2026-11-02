#!/usr/bin/env python
"""Pooling confound check: mean-patch vs CLS-token, for CLAY / MAE / DINO on the discriminating tasks.
Both poolings come free from ONE forward pass. Answers: does DINO's retrieval live in the CLS token?"""
import glob, random, tarfile, io, json, time, numpy as np, torch, torch.nn.functional as F, timm
dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); random.seed(0)
OUT="/mnt/mars-trn/corpus/eval_pool_results.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
DINO=__import__("os").environ.get("DINO_CKPT","/mnt/mars-trn/checkpoints/fm_mars_dino_vitl_step8k_r100.pt")
MAE="/mnt/mars-trn/checkpoints/fm_clay_vitl_mae.pt"; PRE=5
N=2000; PERSRC=10
shards=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.shuffle(shards)
tiles=[]; cx=[]; cy=[]
for s in shards:
    t=tarfile.open(s); npys=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(npys); got=0
    for m in npys:
        if got>=PERSRC: break
        a=np.load(io.BytesIO(t.extractfile(m).read()))
        if a[0].std()<=8: continue
        try: d=json.loads(t.extractfile(m.name[:-4]+".json").read())
        except Exception: continue
        tiles.append(a[0]); cx.append((d["minx"]+d["maxx"])/2); cy.append((d["miny"]+d["maxy"])/2); got+=1
    if len(tiles)>=N: break
tiles=tiles[:N]; cx=np.array(cx[:N]); cy=np.array(cy[:N]); M=len(tiles)
D=np.sqrt((cx[:,None]-cx[None,:])**2+(cy[:,None]-cy[None,:])**2); np.fill_diagonal(D,1e18)
nn=D.argmin(1); nnd=D[np.arange(M),nn]; geo_q=np.where(nnd<15000.0)[0]; geo_pos=nn[geo_q]
log(f"=== POOL check {time.strftime('%Y-%m-%d %H:%M')} | tiles={M} geo={len(geo_q)} ===")
def t518(y):
    t=torch.from_numpy(np.ascontiguousarray(y,dtype=np.float32))[None,None]
    t=F.interpolate(t,size=518,mode="bilinear",align_corners=False); return t.repeat(1,3,1,1)[0]
def clean(x,g): return t518(x.astype(np.float32)/255.0)
def mild(x,g):
    y=x.astype(np.float32)/255.0
    if g.random()<0.5: y=y[:,::-1]
    if g.random()<0.5: y=y[::-1,:]
    return t518(np.clip(y*g.uniform(0.85,1.15)+g.normal(0,0.02,y.shape),0,1))
def hard(x,g):
    y=x.astype(np.float32)/255.0; H,W=y.shape; s=g.uniform(0.5,1.0); ch=int(H*s); cw=int(W*s)
    i=g.integers(0,H-ch+1); j=g.integers(0,W-cw+1); y=np.rot90(y[i:i+ch,j:j+cw],int(g.integers(0,4)))
    if g.random()<0.5: y=y[:,::-1]
    y=np.clip(y,1e-4,1.0)**g.uniform(0.6,1.6); y=(y-0.5)*g.uniform(0.7,1.4)+0.5; y=y*g.uniform(0.7,1.3)
    return t518(np.clip(y+g.normal(0,0.04,y.shape),0,1))
def coarse(x,g):
    y=x.astype(np.float32)/255.0; f=g.uniform(2.0,3.5); tt=torch.from_numpy(y)[None,None]
    sm=F.interpolate(tt,scale_factor=1.0/f,mode="bilinear",align_corners=False)
    bk=F.interpolate(sm,size=y.shape,mode="bilinear",align_corners=False)[0,0].numpy()
    return t518(np.clip(bk*g.uniform(0.85,1.15)+g.normal(0,0.02,bk.shape),0,1))
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0)
def build_clay():
    m=vitl(); ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    m.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False); return m.to(dev).eval()
def build_pref(path,pref):
    m=vitl(); ck=torch.load(path,map_location="cpu",weights_only=False)
    m.load_state_dict({k[len(pref):]:v for k,v in ck["model"].items() if k.startswith(pref)},strict=False); return m.to(dev).eval()
@torch.no_grad()
def embed(model, aug_fn, seed, BS=24):  # returns (mean_pool, cls_pool)
    g=np.random.default_rng(seed); mo=[]; co=[]
    for i in range(0,M,BS):
        b=torch.stack([aug_fn(tiles[k],g) for k in range(i,min(i+BS,M))])
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=model.forward_features(b.to(dev))
        mo.append(F.normalize(f[:,PRE:,:].float().mean(1),dim=-1).cpu().numpy())
        co.append(F.normalize(f[:,0,:].float(),dim=-1).cpu().numpy())
    return np.concatenate(mo), np.concatenate(co)
def retr(Q,G,pos,exclude=None,ks=(1,)):
    sim=Q@G.T; order=np.argsort(-sim,axis=1); hit=0; cnt=0
    for i in range(len(Q)):
        row=order[i]
        if exclude is not None: row=row[row!=exclude[i]]
        w=np.where(row==pos[i])[0]
        if len(w)==0: continue
        cnt+=1
        if int(w[0])<ks[0]: hit+=1
    return 100.0*hit/max(cnt,1)
ar=np.arange(M)
log(f"{'encoder/pool':<18}{'mild@1':>8}{'hard@1':>9}{'coarse@1':>9}{'geo@1':>7}")
for name,fn in [("CLAY",build_clay),("MAE",lambda:build_pref(MAE,"enc.")),("DINO",lambda:build_pref(DINO,"t."))]:
    m=fn()
    Gm,Gc=embed(m,clean,0); Mm,Mc=embed(m,mild,1); Hm,Hc=embed(m,hard,2); Cm,Cc=embed(m,coarse,3)
    del m; torch.cuda.empty_cache()
    for tag,G,Q1,Q2,Q3 in [("mean",Gm,Mm,Hm,Cm),("cls",Gc,Mc,Hc,Cc)]:
        log(f"{name+'/'+tag:<18}{retr(Q1,G,ar):>8.1f}{retr(Q2,G,ar):>9.1f}{retr(Q3,G,ar):>9.1f}{retr(G[geo_q],G,geo_pos,exclude=geo_q):>7.1f}")
log("DONE")

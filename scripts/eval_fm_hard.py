#!/usr/bin/env python
"""Discriminating FM eval (non-saturated ruler) — ranks raw / CLAY / MAE-FM / DINO-FM.
Same 2000-tile gallery; four query conditions with headroom:
  mild   : light aug (easy anchor)
  hard   : random-resized-crop + rot90 + strong gamma/contrast/brightness + noise (descent degradation)
  coarse : downsample->upsample to emulate a coarser GSD (altitude/scale gap)
  geo    : query=clean tile, positive=geographically-nearest OTHER tile (self-excluded) -> terrain structure
Augs are seeded per condition so every encoder sees identical images (fair comparison)."""
import glob, random, tarfile, io, json, time, numpy as np, torch, torch.nn.functional as F, timm
dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); random.seed(0)
OUT="/mnt/mars-trn/corpus/eval_hard_results.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
DINO=__import__("os").environ.get("DINO_CKPT","/mnt/mars-trn/checkpoints/fm_mars_dino_vitl_step8k_r100.pt")
MAE="/mnt/mars-trn/checkpoints/fm_clay_vitl_mae.pt"; PRE=5
N=int(__import__("os").environ.get("N","2000")); PERSRC=10
# ---- sample ~N tiles, clustered PERSRC per source so geo-neighbors co-occur ----
shards=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.shuffle(shards)
tiles=[]; cx=[]; cy=[]
for s in shards:
    t=tarfile.open(s); npys=[m for m in t.getmembers() if m.name.endswith(".npy")]
    random.shuffle(npys); got=0
    for m in npys:
        if got>=PERSRC: break
        a=np.load(io.BytesIO(t.extractfile(m).read()))
        if a[0].std()<=8: continue
        j=m.name[:-4]+".json"
        try: d=json.loads(t.extractfile(j).read())
        except Exception: continue
        tiles.append(a[0]); cx.append((d["minx"]+d["maxx"])/2); cy.append((d["miny"]+d["maxy"])/2); got+=1
    if len(tiles)>=N: break
tiles=tiles[:N]; cx=np.array(cx[:N]); cy=np.array(cy[:N]); M=len(tiles)
log(f"=== HARD eval {time.strftime('%Y-%m-%d %H:%M')} | tiles={M} (persrc {PERSRC}) ===")
# ---- geo neighbor: nearest OTHER tile by center, valid if < 15 km ----
D=np.sqrt((cx[:,None]-cx[None,:])**2+(cy[:,None]-cy[None,:])**2); np.fill_diagonal(D,1e18)
nn=D.argmin(1); nnd=D[np.arange(M),nn]
geo_q=np.where(nnd<15000.0)[0]; geo_pos=nn[geo_q]
log(f"geo pairs: {len(geo_q)} tiles have a <15km neighbor (chance R@1 ~ {100.0/M:.2f}%)")
# ---- augmentations (numpy float [0,1] -> (3,518,518) tensor) ----
def t518(y):
    t=torch.from_numpy(np.ascontiguousarray(y,dtype=np.float32))[None,None]
    t=F.interpolate(t,size=518,mode="bilinear",align_corners=False)
    return t.repeat(1,3,1,1)[0]
def clean(x,g): return t518(x.astype(np.float32)/255.0)
def mild(x,g):
    y=x.astype(np.float32)/255.0
    if g.random()<0.5: y=y[:,::-1]
    if g.random()<0.5: y=y[::-1,:]
    y=np.clip(y*g.uniform(0.85,1.15)+g.normal(0,0.02,y.shape),0,1); return t518(y)
def hard(x,g):
    y=x.astype(np.float32)/255.0; H,W=y.shape
    s=g.uniform(0.5,1.0); ch=int(H*s); cw=int(W*s)
    i=g.integers(0,H-ch+1); j=g.integers(0,W-cw+1); y=y[i:i+ch,j:j+cw]
    y=np.rot90(y,int(g.integers(0,4)))
    if g.random()<0.5: y=y[:,::-1]
    y=np.clip(y,1e-4,1.0)**g.uniform(0.6,1.6)
    y=(y-0.5)*g.uniform(0.7,1.4)+0.5
    y=y*g.uniform(0.7,1.3)
    y=np.clip(y+g.normal(0,0.04,y.shape),0,1); return t518(y)
def coarse(x,g):
    y=x.astype(np.float32)/255.0; f=g.uniform(2.0,3.5)
    tt=torch.from_numpy(y)[None,None]
    sm=F.interpolate(tt,scale_factor=1.0/f,mode="bilinear",align_corners=False)
    bk=F.interpolate(sm,size=y.shape,mode="bilinear",align_corners=False)[0,0].numpy()
    bk=np.clip(bk*g.uniform(0.85,1.15)+g.normal(0,0.02,bk.shape),0,1); return t518(bk)
# ---- encoders ----
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0)
def build_clay():
    m=vitl(); ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    sd={k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")}
    m.load_state_dict(sd,strict=False); return m.to(dev).eval()
def build_pref(path,pref):
    m=vitl(); ck=torch.load(path,map_location="cpu",weights_only=False)
    sd={k[len(pref):]:v for k,v in ck["model"].items() if k.startswith(pref)}
    miss,unexp=m.load_state_dict(sd,strict=False)
    log(f"  [{path.split('/')[-1]}:{pref}] {len(sd)} keys, miss={len(miss)} unexp={len(unexp)} step={ck.get('step')}")
    return m.to(dev).eval()
@torch.no_grad()
def embed(model, aug_fn, seed, BS=24):
    g=np.random.default_rng(seed); out=[]
    for i in range(0,M,BS):
        b=torch.stack([aug_fn(tiles[k],g) for k in range(i,min(i+BS,M))])
        if model is None:
            x=F.interpolate(b[:,:1],size=16).reshape(len(b),-1).numpy()
            out.append((x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-9)).astype(np.float32)); continue
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")):
            f=model.forward_features(b.to(dev))
        out.append(F.normalize(f[:,PRE:,:].float().mean(1),dim=-1).cpu().numpy())
    return np.concatenate(out)
def retr(Q,G,pos,exclude=None,ks=(1,5)):
    sim=Q@G.T; order=np.argsort(-sim,axis=1); n=len(Q); hit={k:0 for k in ks}; ap=0.0; cnt=0
    for i in range(n):
        row=order[i]
        if exclude is not None: row=row[row!=exclude[i]]
        w=np.where(row==pos[i])[0]
        if len(w)==0: continue
        rk=int(w[0]); cnt+=1
        for k in ks:
            if rk<k: hit[k]+=1
        ap+=1.0/(rk+1)
    return {k:100.0*hit[k]/max(cnt,1) for k in ks}, 100.0*ap/max(cnt,1)
# ---- run ----
arange=np.arange(M)
log(f"{'encoder':<20}{'mild@1':>8}{'hard@1':>8}{'coarse@1':>9}{'geo@1':>7}{'geo@5':>7}{'geoMAP':>8}")
encs=[("raw", lambda:None),("CLAY-only", build_clay),
      ("MAE-FM(old)", lambda: build_pref(MAE,"enc.")),("DINO-FM", lambda: build_pref(DINO,"t."))]
for name,fn in encs:
    t0=time.time(); m=fn()
    G=embed(m,clean,0)
    qm=embed(m,mild,1);  r_m,_=retr(qm,G,arange)
    qh=embed(m,hard,2);  r_h,_=retr(qh,G,arange)
    qc=embed(m,coarse,3);r_c,_=retr(qc,G,arange)
    r_g,gmap=retr(G[geo_q],G,geo_pos,exclude=geo_q)
    if m is not None: del m; torch.cuda.empty_cache()
    log(f"{name:<20}{r_m[1]:>7.1f}{r_h[1]:>8.1f}{r_c[1]:>9.1f}{r_g[1]:>7.1f}{r_g[5]:>7.1f}{gmap:>8.1f}   ({time.time()-t0:.0f}s)")
log("DONE")

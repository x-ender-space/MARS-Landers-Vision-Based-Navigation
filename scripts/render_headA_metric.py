#!/usr/bin/env python
"""ACCURACY: does render-and-compare against the physically-based DTM reference give METRIC nav accuracy?
The gap #2 exposed: global appearance matching = ~40 km. Here Head A aligns a descent view (rendered from
the real Jezero HiRISE DTM at true pose, with appearance perturbation = 'live') to a reference rendered at
the EKF-prior pose (true + offset). Recovered shift -> corrected position -> error vs truth, at descent
scale (~2.5 km AGL, GSD ~7 m/px). Reports median/p95 metric error + within-budget over many trials."""
import os, glob, time, numpy as np, torch, torch.nn.functional as F, timm, rasterio, spiceypy as sp
from rasterio.windows import from_bounds
from velarya.head_a.render_compare import align_coarse_to_fine
dev="cuda" if torch.cuda.is_available() else "cpu"; R_MARS=3396190.0; PRE=5
OUT="/mnt/mars-trn/corpus/render_headA_metric.txt"; SPD="/mnt/mars-trn/spice"
DTM="/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
IMG=512; FOV=70.0; AGL=2500.0; MAXV=900; N=int(os.environ.get("N","100")); BUD=30.0
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
for k in ["naif0012.tls","pck00010.tpc","m2020_168_sclkscet_refit_v16.tsc","de438s.bsp","m2020_edl_v01.bsp"]:
    sp.furnsh(os.path.join(SPD,k))
ds=rasterio.open(DTM)
# sun (local ENU) at a representative descent frame
et=sp.utc2et("2021-02-18T20:42:00")
sunp,_=sp.spkpos("SUN",et,"IAU_MARS","NONE","MARS BARYCENTER"); sunp=np.array(sunp)/np.linalg.norm(sunp)
lon0,lat0=77.43,18.45; lo,la=np.radians(lon0),np.radians(lat0)
Up=np.array([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)]); East=np.array([-np.sin(lo),np.cos(lo),0.0]); North=np.array([-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)])
S=np.array([sunp@East,sunp@North,sunp@Up]); S=S/np.linalg.norm(S); Sx,Sy,Sz=[float(v) for v in S]
def hapke_t(w,mu0,mu,phase,xi=-0.3,B0=1.0,h=0.06,eps=1e-3):
    cosg=torch.cos(phase); P=(1-xi**2)/(1+2*xi*cosg+xi**2)**1.5; B=B0/(1+(1.0/h)*torch.tan(phase/2)); g0=(1-w)**0.5
    Hmu0=(1+2*mu0)/(1+2*mu0*g0); Hmu=(1+2*mu)/(1+2*mu*g0)
    return torch.clamp((w/(4*np.pi))*(mu0/torch.clamp(mu0+mu,eps,None))*((1+B)*P+Hmu0*Hmu-1),0,None)
half=AGL*np.tan(np.radians(FOV/2))*1.1; GSD=2*half/IMG
def render_at(cx,cy,aug=None):
    win=from_bounds(cx-half,cy-half,cx+half,cy+half,ds.transform)
    E=ds.read(1,window=win).astype(np.float32); nod=ds.nodata; tr=ds.window_transform(win)
    if nod is not None: E[E==nod]=np.nan
    E=np.nan_to_num(E,nan=float(np.nanmedian(E[np.isfinite(E)])))
    sf=max(1,int(np.ceil(max(E.shape)/MAXV))); E=E[::sf,::sf]; H,Wd=E.shape
    cols,rows=np.meshgrid(np.arange(Wd),np.arange(H))
    Xp=tr.c+tr.a*(cols*sf+0.5)+tr.b*(rows*sf+0.5); Yp=tr.f+tr.d*(cols*sf+0.5)+tr.e*(rows*sf+0.5)
    xw=torch.tensor(Xp-cx,dtype=torch.float32,device=dev); yw=torch.tensor(Yp-cy,dtype=torch.float32,device=dev)
    zw=torch.tensor(E-np.median(E),dtype=torch.float32,device=dev)
    gy,gx=torch.gradient(zw); gy=gy/sf; gx=gx/sf; Nx=-gx; Ny=-gy; Nz=torch.ones_like(zw); Nn=torch.sqrt(Nx*Nx+Ny*Ny+Nz*Nz); Nx,Ny,Nz=Nx/Nn,Ny/Nn,Nz/Nn
    cz=AGL; depth=cz-zw; vx,vy,vz=-xw,-yw,(cz-zw); vn=torch.sqrt(vx*vx+vy*vy+vz*vz); vx,vy,vz=vx/vn,vy/vn,vz/vn
    mu=torch.clamp(Nx*vx+Ny*vy+Nz*vz,0,1); mu0=torch.clamp(Nx*Sx+Ny*Sy+Nz*Sz,0,1); phase=torch.arccos(torch.clamp(Sx*vx+Sy*vy+Sz*vz,-1,1))
    refl=hapke_t(0.55,mu0,mu,phase)*(mu0>0)
    f=(IMG/2)/np.tan(np.radians(FOV/2)); u=(IMG/2)+f*(xw/torch.clamp(depth,1e-3,None)); v=(IMG/2)-f*(yw/torch.clamp(depth,1e-3,None))
    ui=torch.round(u).long(); vi=torch.round(v).long(); valid=(depth>0)&(ui>=0)&(ui<IMG)&(vi>=0)&(vi<IMG); pid=(vi*IMG+ui).clamp(0,IMG*IMG-1)
    db=torch.full((IMG*IMG,),1e12,device=dev); db.scatter_reduce_(0,pid[valid],depth[valid],reduce="amin",include_self=True)
    surf=valid&(depth<=db[pid]+2.0*sf); img=torch.zeros(IMG*IMG,device=dev); img.index_put_((pid[surf],),refl[surf],accumulate=False)
    R=img.reshape(IMG,IMG); m=R[R>0]
    if len(m)==0: return None
    R=torch.clamp((R-torch.quantile(m,0.02))/(torch.quantile(m,0.98)-torch.quantile(m,0.02)+1e-6),0,1)
    if aug is not None:
        g=aug; ys,xs=torch.meshgrid(torch.linspace(-1,1,IMG),torch.linspace(-1,1,IMG),indexing="ij"); ys,xs=ys.to(dev),xs.to(dev)
        R=(R*(1+g.uniform(-0.3,0.3)*xs+g.uniform(-0.3,0.3)*ys)).clamp(0,1); R=R.clamp(1e-4,1)**g.uniform(0.8,1.3)
        R=(R+torch.randn_like(R)*0.03).clamp(0,1)
    return R.cpu().numpy()
mdl=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
ck=torch.load(CLAY,map_location="cpu",weights_only=False); mdl.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False); mdl=mdl.to(dev).eval()
@torch.no_grad()
def feats(a):
    t=torch.tensor(a,dtype=torch.float32)[None,None]; t=F.interpolate(t,518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=mdl.forward_features(t.to(dev))
    p=f[0,PRE:,:].float().cpu().numpy(); n=int(round(p.shape[0]**0.5)); return p.reshape(n,n,-1)
# DTM crater-rich region bounds (avoid edges)
b=ds.bounds; x0,x1=b.left+4000,b.right-4000; y0,y1=b.bottom+4000,b.top-4000
rng=np.random.default_rng(0); errs=[]; ok=0
log(f"=== RENDER-AND-COMPARE METRIC (DTM refs, SPICE sun) {time.strftime('%Y-%m-%d %H:%M')} | AGL {AGL:.0f}m GSD {GSD:.1f}m/px | N={N} prior +-200m ===")
for i in range(N):
    tx=rng.uniform(x0,x1); ty=rng.uniform(y0,y1)
    live=render_at(tx,ty,aug=rng)                      # true pose, perturbed appearance
    off=rng.uniform(-200,200,2)                          # EKF prior offset (m)
    ref=render_at(tx+off[0],ty+off[1])                  # reference at prior pose
    if live is None or ref is None: continue
    a=align_coarse_to_fine(live,ref,live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=IMG/37.0,gate_px=30.0)
    # recovered live-vs-ref shift (px) -> metric; corrected = prior - recovered_offset; error vs truth
    est_off_m=a.shift_xy_px*GSD                          # ref->live shift in m (ref is at prior)
    corrected=np.array([tx+off[0],ty+off[1]])-est_off_m
    err=np.linalg.norm(corrected-np.array([tx,ty])); errs.append(err); ok+=1
errs=np.array(errs)
log(f"trials {ok}/{N} | median {np.median(errs):.1f} m | mean {errs.mean():.1f} m | p95 {np.percentile(errs,95):.1f} m | within {BUD}m {100*np.mean(errs<BUD):.0f}%")
log(f"(vs global appearance matching #2 = ~40 km; render-and-compare on real DTM relief -> metric fix)")
log("DONE")

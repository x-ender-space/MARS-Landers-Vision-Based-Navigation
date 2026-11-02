#!/usr/bin/env python
"""DESCENT LOCALIZATION ACCURACY via physically-based render-and-compare, scored in metres.
Fixes vs the first harness: (1) Y-sign (render flips image y -> negate y shift), (2) HIGH-PASS the render
before pixel-ZNCC so the Hapke illumination hotspot doesn't pin the correlation. For each altitude on a
descent profile: render a live view (DTM+Hapke+SPICE sun, appearance-perturbed) at the true pose and a
reference at the EKF-prior pose; Head A aligns -> corrected position -> error vs truth. Answers: how
accurately can we localise during descent (and how it improves as GSD sharpens on approach)."""
import os, glob, time, numpy as np, torch, torch.nn.functional as F, timm, rasterio, spiceypy as sp
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter
from velarya.head_a.render_compare import align_coarse_to_fine
dev="cuda" if torch.cuda.is_available() else "cpu"; R_MARS=3396190.0; PRE=5
OUT="/mnt/mars-trn/corpus/render_descent_accuracy.txt"; SPD="/mnt/mars-trn/spice"
DTM="/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
IMG=512; FOV=70.0; MAXV=900; N=int(os.environ.get("N","40")); PRIOR=float(os.environ.get("PRIOR","100"))
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
for k in ["naif0012.tls","pck00010.tpc","m2020_168_sclkscet_refit_v16.tsc","de438s.bsp","m2020_edl_v01.bsp"]: sp.furnsh(os.path.join(SPD,k))
et=sp.utc2et("2021-02-18T20:42:00"); sunp,_=sp.spkpos("SUN",et,"IAU_MARS","NONE","MARS BARYCENTER"); sunp=np.array(sunp)/np.linalg.norm(sunp)
lo,la=np.radians(77.43),np.radians(18.45)
Up=np.array([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)]);East=np.array([-np.sin(lo),np.cos(lo),0.0]);North=np.array([-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)])
S=np.array([sunp@East,sunp@North,sunp@Up]);S=S/np.linalg.norm(S);Sx,Sy,Sz=[float(v) for v in S]
ds=rasterio.open(DTM)
def hap(w,mu0,mu,ph):
    cg=torch.cos(ph);P=(1-0.09)/(1-0.6*cg+0.09)**1.5;B=1.0/(1+(1/0.06)*torch.tan(ph/2));g0=(1-w)**0.5
    return torch.clamp((w/(4*np.pi))*(mu0/torch.clamp(mu0+mu,1e-3,None))*((1+B)*P+((1+2*mu0)/(1+2*mu0*g0))*((1+2*mu)/(1+2*mu*g0))-1),0,None)
def render_at(cx,cy,agl,aug=None):
    half=agl*np.tan(np.radians(FOV/2))*1.1; gsd=2*agl*np.tan(np.radians(FOV/2))/IMG  # true projected GSD (no crop-margin 1.1)
    win=from_bounds(cx-half,cy-half,cx+half,cy+half,ds.transform);E=ds.read(1,window=win).astype(np.float32);nod=ds.nodata;tr=ds.window_transform(win)
    if nod is not None:E[E==nod]=np.nan
    E=np.nan_to_num(E,nan=float(np.nanmedian(E[np.isfinite(E)])));sf=max(1,int(np.ceil(max(E.shape)/MAXV)));E=E[::sf,::sf];H,Wd=E.shape
    cols,rows=np.meshgrid(np.arange(Wd),np.arange(H));Xp=tr.c+tr.a*(cols*sf+0.5)+tr.b*(rows*sf+0.5);Yp=tr.f+tr.d*(cols*sf+0.5)+tr.e*(rows*sf+0.5)
    xw=torch.tensor(Xp-cx,dtype=torch.float32,device=dev);yw=torch.tensor(Yp-cy,dtype=torch.float32,device=dev);zw=torch.tensor(E-np.median(E),dtype=torch.float32,device=dev)
    gy,gx=torch.gradient(zw);gy=gy/sf;gx=gx/sf;Nx=-gx;Ny=-gy;Nz=torch.ones_like(zw);Nn=torch.sqrt(Nx*Nx+Ny*Ny+Nz*Nz);Nx,Ny,Nz=Nx/Nn,Ny/Nn,Nz/Nn
    cz=agl;depth=cz-zw;vx,vy,vz=-xw,-yw,(cz-zw);vn=torch.sqrt(vx*vx+vy*vy+vz*vz);vx,vy,vz=vx/vn,vy/vn,vz/vn
    mu=torch.clamp(Nx*vx+Ny*vy+Nz*vz,0,1);mu0=torch.clamp(Nx*Sx+Ny*Sy+Nz*Sz,0,1);ph=torch.arccos(torch.clamp(Sx*vx+Sy*vy+Sz*vz,-1,1))
    refl=hap(0.55,mu0,mu,ph)*(mu0>0);f=(IMG/2)/np.tan(np.radians(FOV/2))
    u=(IMG/2)+f*(xw/torch.clamp(depth,1e-3,None));v=(IMG/2)-f*(yw/torch.clamp(depth,1e-3,None));ui=torch.round(u).long();vi=torch.round(v).long()
    valid=(depth>0)&(ui>=0)&(ui<IMG)&(vi>=0)&(vi<IMG);pid=(vi*IMG+ui).clamp(0,IMG*IMG-1)
    db=torch.full((IMG*IMG,),1e12,device=dev);db.scatter_reduce_(0,pid[valid],depth[valid],reduce="amin",include_self=True)
    surf=valid&(depth<=db[pid]+2.0*sf);img=torch.zeros(IMG*IMG,device=dev);img.index_put_((pid[surf],),refl[surf],accumulate=False)
    Rr=img.reshape(IMG,IMG);m=Rr[Rr>0]
    if len(m)==0: return None,gsd
    Rr=torch.clamp((Rr-torch.quantile(m,0.02))/(torch.quantile(m,0.98)-torch.quantile(m,0.02)+1e-6),0,1)
    if aug is not None:
        g=aug;ys,xs=torch.meshgrid(torch.linspace(-1,1,IMG),torch.linspace(-1,1,IMG),indexing="ij");ys,xs=ys.to(dev),xs.to(dev)
        Rr=(Rr*(1+g.uniform(-0.3,0.3)*xs+g.uniform(-0.3,0.3)*ys)).clamp(0,1);Rr=Rr.clamp(1e-4,1)**g.uniform(0.8,1.3);Rr=(Rr+torch.randn_like(Rr)*0.03).clamp(0,1)
    return Rr.cpu().numpy(),gsd
def hp(a): return a-gaussian_filter(a,sigma=12)   # remove smooth illumination hotspot, keep terrain
mdl=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
ck=torch.load(CLAY,map_location="cpu",weights_only=False);mdl.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False);mdl=mdl.to(dev).eval()
@torch.no_grad()
def feats(a):
    t=torch.tensor(a,dtype=torch.float32)[None,None];t=F.interpolate(t,518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")):f=mdl.forward_features(t.to(dev))
    p=f[0,PRE:,:].float().cpu().numpy();n=int(round(p.shape[0]**0.5));return p.reshape(n,n,-1)
b=ds.bounds;x0,x1=b.left+5000,b.right-5000;y0,y1=b.bottom+5000,b.top-5000
def trial(agl,rng,off_m):
    tx=rng.uniform(x0,x1);ty=rng.uniform(y0,y1)
    live,gsd=render_at(tx,ty,agl,aug=rng); ref,_=render_at(tx+off_m[0],ty+off_m[1],agl)
    if live is None or ref is None: return None
    a=align_coarse_to_fine(hp(live),hp(ref),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=IMG/37.0,gate_px=40.0)
    est=np.array([a.shift_xy_px[0], -a.shift_xy_px[1]])*gsd     # y negated for image v-flip
    corrected=np.array([tx+off_m[0],ty+off_m[1]])-est
    return float(np.linalg.norm(corrected-np.array([tx,ty]))),gsd
log(f"=== DESCENT LOCALIZATION ACCURACY (DTM render-and-compare) {time.strftime('%Y-%m-%d %H:%M')} | prior +-{PRIOR}m, N={N}/alt ===")
# quick convention sanity at one altitude
rng=np.random.default_rng(1); tx=(x0+x1)/2; ty=(y0+y1)/2
for nm,ox,oy in [("+x100",100,0),("+y100",0,100)]:
    live,gsd=render_at(tx,ty,2000); ref,_=render_at(tx+ox,ty+oy,2000)
    a=align_coarse_to_fine(hp(live),hp(ref),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=IMG/37.0,gate_px=40.0)
    est=np.array([a.shift_xy_px[0],-a.shift_xy_px[1]])*gsd
    log(f"  sanity {nm}: true_off=({ox},{oy})m est_off=({est[0]:.0f},{est[1]:.0f})m")
log(f"{'AGL(m)':>7}{'GSD(m/px)':>11}{'medErr':>9}{'p90Err':>9}{'p95Err':>9}{'<10m':>7}{'<3m':>7}")
for agl in [3000,2000,1200,600,300,150]:
    rng=np.random.default_rng(int(agl)); errs=[]
    for i in range(N):
        fp=2*agl*np.tan(np.radians(FOV/2)); ang=rng.uniform(0,2*np.pi); mag=rng.uniform(0.3,1.0)*min(PRIOR,0.12*fp); off=np.array([mag*np.cos(ang),mag*np.sin(ang)])
        r=trial(agl,rng,off)
        if r: errs.append(r[0]); gsd=r[1]
    errs=np.array(errs)
    log(f"{agl:>7}{gsd:>11.2f}{np.median(errs):>8.1f}m{np.percentile(errs,90):>8.1f}m{np.percentile(errs,95):>8.1f}m{100*np.mean(errs<10):>6.0f}%{100*np.mean(errs<3):>6.0f}%")
log("DONE")

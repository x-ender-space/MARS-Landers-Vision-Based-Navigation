#!/usr/bin/env python
"""TIER-3 VALIDATION: replay the REAL Mars 2020 descent and score our nav chain against SPICE truth.

Truth = the actual Perseverance descent-stage trajectory (SPICE -168031, pos+vel). The IMU is DERIVED
from that truth (differenced velocity -> specific force) + realistic IMU errors. Vision uses the REAL LVS
descent frames via render-and-compare against the Jezero HiRISE DTM. TDS-radar velocity + altimeter are
modeled from truth (the sensors M2020 actually had; NOT MARCONI/RDA which are future/ExoMars). Reports the
nav-solution error vs SPICE ground truth through the terminal descent -> the most real validation we can do
without flight hardware."""
import os, glob, time, numpy as np, torch, torch.nn.functional as F, timm, rasterio, spiceypy as sp
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from PIL import Image
from velarya.head_a.render_compare import align_coarse_to_fine
from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise
from velarya.landing.fdir import nis_gate
dev="cuda" if torch.cuda.is_available() else "cpu"; R_MARS=3396190.0; PRE=5; IMG=512; FOV=90.0; MAXV=600
OUT="/mnt/mars-trn/corpus/validate_m2020_edl.txt"; SPD="/mnt/mars-trn/spice"
DTM="/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
for k in ["naif0012.tls","pck00010.tpc","m2020_168_sclkscet_refit_v16.tsc","de438s.bsp","m2020_edl_v01.bsp","m2020_v04.tf","m2020_struct_v00.ti","m2020_struct_v01.bsp","m2020_edl_v01.bc"]: sp.furnsh(os.path.join(SPD,k))
W0=sp.utc2et("2021-02-18T20:40:30"); W1=sp.utc2et("2021-02-18T20:43:45"); DT=0.1
ets=np.arange(W0,W1,DT)
# ---- ENU-at-landing-site truth from SPICE ----
pos_td,_=sp.spkezr("-168031",W1,"IAU_MARS","NONE","MARS"); P0=np.array(pos_td[:3])*1000
r0,lon0,lat0=sp.reclat(P0); lon0d,lat0d=np.degrees(lon0),np.degrees(lat0)
East=np.array([-np.sin(lon0),np.cos(lon0),0.]); North=np.array([-np.sin(lat0)*np.cos(lon0),-np.sin(lat0)*np.sin(lon0),np.cos(lat0)]); Up=np.array([np.cos(lat0)*np.cos(lon0),np.cos(lat0)*np.sin(lon0),np.sin(lat0)])
B=np.array([East,North,Up])
P=[]; V=[]
for et in ets:
    st,_=sp.spkezr("-168031",et,"IAU_MARS","NONE","MARS")
    P.append(B@(np.array(st[:3])*1000-P0)); V.append(B@(np.array(st[3:])*1000))
P=np.array(P); V=np.array(V)
# derive specific force = d(v)/dt + g (nav ENU; g points -Up)
A=np.gradient(V,DT,axis=0); A=gaussian_filter1d(A,2,axis=0)
Fsp=A+np.array([0,0,MARS_G])
log(f"=== TIER-3 REAL M2020 EDL VALIDATION {time.strftime('%Y-%m-%d %H:%M')} | {len(ets)} samples {ets[-1]-ets[0]:.0f}s ===")
log(f"truth: alt {P[0,2]:.0f}m->{P[-1,2]:.0f}m | speed {np.linalg.norm(V[0]):.0f}->{np.linalg.norm(V[-1]):.0f} m/s | landing {lon0d:.4f}E {lat0d:.4f}N")
# ---- real LVS frames + ETs ----
files=sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png")); lvs=[]
for f in files:
    b=os.path.basename(f).split("_"); et=sp.scs2e(-168,f"{int(b[2])}.{b[3][:3]}")
    if W0<=et<=W1:
        a=np.array(Image.open(f).convert("L"))
        if a.std()>18 and 15<a.mean()<240: lvs.append((et,f))
log(f"real LVS frames in window: {len(lvs)}")
# ---- renderer + FM ----
ds=rasterio.open(DTM); et_sun=sp.utc2et("2021-02-18T20:42:00"); sp2,_=sp.spkpos("SUN",et_sun,"IAU_MARS","NONE","MARS BARYCENTER"); sp2=np.array(sp2)/np.linalg.norm(sp2)
S=np.array([sp2@East,sp2@North,sp2@Up]); S/=np.linalg.norm(S); Sx,Sy,Sz=[float(x) for x in S]
TSX=np.radians(lon0d)*R_MARS; TSY=np.radians(lat0d)*R_MARS
def hap(w,mu0,mu,ph):
    cg=torch.cos(ph);Pp=(1-0.09)/(1-0.6*cg+0.09)**1.5;Bb=1.0/(1+(1/0.06)*torch.tan(ph/2));g0=(1-w)**0.5
    return torch.clamp((w/(4*np.pi))*(mu0/torch.clamp(mu0+mu,1e-3,None))*((1+Bb)*Pp+((1+2*mu0)/(1+2*mu0*g0))*((1+2*mu)/(1+2*mu*g0))-1),0,None)
def render_at(cx,cy,agl):
    half=agl*np.tan(np.radians(FOV/2))*1.1; gsd=2*agl*np.tan(np.radians(FOV/2))/IMG
    try: win=from_bounds(cx-half,cy-half,cx+half,cy+half,ds.transform); E=ds.read(1,window=win).astype(np.float32); tr=ds.window_transform(win)
    except Exception: return None,gsd
    if E.size==0: return None,gsd
    E=np.nan_to_num(E,nan=float(np.nanmedian(E[np.isfinite(E)]) if np.isfinite(E).any() else 0));sf=max(1,int(np.ceil(max(E.shape)/MAXV)));E=E[::sf,::sf];H,Wd=E.shape
    cols,rows=np.meshgrid(np.arange(Wd),np.arange(H));Xp=tr.c+tr.a*(cols*sf+.5)+tr.b*(rows*sf+.5);Yp=tr.f+tr.d*(cols*sf+.5)+tr.e*(rows*sf+.5)
    xw=torch.tensor(Xp-cx,dtype=torch.float32,device=dev);yw=torch.tensor(Yp-cy,dtype=torch.float32,device=dev);zw=torch.tensor(E-np.median(E),dtype=torch.float32,device=dev)
    gy,gx=torch.gradient(zw);gy=gy/sf;gx=gx/sf;Nx=-gx;Ny=-gy;Nz=torch.ones_like(zw);Nn=torch.sqrt(Nx*Nx+Ny*Ny+Nz*Nz);Nx,Ny,Nz=Nx/Nn,Ny/Nn,Nz/Nn
    cz=agl;depth=cz-zw;vx,vy,vz=-xw,-yw,(cz-zw);vn=torch.sqrt(vx*vx+vy*vy+vz*vz);vx,vy,vz=vx/vn,vy/vn,vz/vn
    mu=torch.clamp(Nx*vx+Ny*vy+Nz*vz,0,1);mu0=torch.clamp(Nx*Sx+Ny*Sy+Nz*Sz,0,1);ph=torch.arccos(torch.clamp(Sx*vx+Sy*vy+Sz*vz,-1,1))
    refl=hap(0.55,mu0,mu,ph)*(mu0>0);f=(IMG/2)/np.tan(np.radians(FOV/2))
    u=(IMG/2)+f*(xw/torch.clamp(depth,1e-3,None));v=(IMG/2)-f*(yw/torch.clamp(depth,1e-3,None));ui=torch.round(u).long();vi=torch.round(v).long()
    valid=(depth>0)&(ui>=0)&(ui<IMG)&(vi>=0)&(vi<IMG);pid=(vi*IMG+ui).clamp(0,IMG*IMG-1)
    db=torch.full((IMG*IMG,),1e12,device=dev);db.scatter_reduce_(0,pid[valid],depth[valid],reduce="amin",include_self=True)
    surf=valid&(depth<=db[pid]+2.*sf);img=torch.zeros(IMG*IMG,device=dev);img.index_put_((pid[surf],),refl[surf],accumulate=False)
    Rr=img.reshape(IMG,IMG);m=Rr[Rr>0]
    if len(m)==0:return None,gsd
    return torch.clamp((Rr-torch.quantile(m,.02))/(torch.quantile(m,.98)-torch.quantile(m,.02)+1e-6),0,1).cpu().numpy(),gsd
def hp(a): return a-gaussian_filter(a,sigma=12)
mdl=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
ck=torch.load(CLAY,map_location="cpu",weights_only=False);mdl.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False);mdl=mdl.to(dev).eval()
@torch.no_grad()
def feats(a):
    t=torch.tensor(a,dtype=torch.float32)[None,None];t=F.interpolate(t,518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")):fe=mdl.forward_features(t.to(dev))
    p=fe[0,PRE:,:].float().cpu().numpy();n=int(round(p.shape[0]**0.5));return p.reshape(n,n,-1)
# ---- replay INS over real descent ----
rng=np.random.default_rng(0); ba,bg=np.array([.03,-.02,.04]),np.array([1e-3,-8e-4,1.2e-3])
ins=ErrorStateINS(p=P[0]+rng.normal(0,300,3),v=V[0]+rng.normal(0,5,3),q=np.array([1.,0,0,0]),
    P=np.diag([300.**2]*3+[5.**2]*3+[.1**2]*3+[.05**2]*3+[1e-3**2]*3),noise=IMUNoise())
lvs_i=0; errs=[]; vis_used=0; vis_resid=[]
log(f"{'t(s)':>6}{'alt':>8}{'herr':>9}{'3Derr':>9}{'sensors':>20}")
for k in range(1,len(ets)):
    ins.predict(Fsp[k]+ba+rng.normal(0,.05,3), bg+rng.normal(0,.0015,3), DT)
    alt=P[k,2]; used=[]
    if alt<4000 and k%8==0: ins.update_velocity(V[k]+rng.normal(0,.1,3),np.eye(3)*.1**2); used.append("TDS")   # Doppler radar velocity
    if alt<7000 and k%10==0: ins.update_altimeter(P[k,2]+rng.normal(0,1.),1.0); used.append("alt")
    # REAL LVS vision: render DTM ref at nav estimate, align the real frame
    while lvs_i<len(lvs) and lvs[lvs_i][0] <= ets[k]:
        et_f,fn=lvs[lvs_i]; lvs_i+=1
        if alt<50: continue
        try:
            Rck=sp.pxform("IAU_MARS","M2020_ROVER",et_f); look=Rck.T@np.array([0,0,1.0]); offn=np.degrees(np.arccos(np.clip(-(look@Up),-1,1)))
        except Exception: offn=0.0
        if offn>12.0: continue   # CK off-nadir: nadir render only valid for near-nadir frames
        ref,gsd=render_at(TSX+ins.position[0],TSY+ins.position[1],max(ins.position[2],150))
        if ref is None: continue
        live=np.array(Image.open(fn).convert("L").resize((IMG,IMG)))/255.0
        a=align_coarse_to_fine(hp(live),hp(ref),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=IMG/37.0,gate_px=50.0)
        est=np.array([a.shift_xy_px[0],-a.shift_xy_px[1]])*gsd
        if np.linalg.norm(est)>0.5*gsd*IMG: continue
        fix=ins.position[:2]-est; cov=np.diag([max(a.cov_px[0,0]*gsd*gsd,25.),max(a.cov_px[1,1]*gsd*gsd,25.),1e6])
        ok,_=nis_gate((np.array([fix[0],fix[1],ins.position[2]])-ins.position), ins.P[:3,:3]+cov)
        if ok: ins.update_position(np.array([fix[0],fix[1],ins.position[2]]),cov); vis_used+=1; used.append("LVS"); vis_resid.append(float(np.linalg.norm(ins.position[:2]-P[k,:2])))
    herr=float(np.linalg.norm(ins.position[:2]-P[k,:2])); e3=float(np.linalg.norm(ins.position-P[k]))
    errs.append((ets[k]-W0,alt,herr,e3))
    if k%300==0 or k==len(ets)-1: log(f"{ets[k]-W0:6.0f}{alt:7.0f}m{herr:8.1f}m{e3:8.1f}m{'+'.join(used):>20}")
errs=np.array(errs); term=errs[errs[:,1]<2000]
log(f"--- RESULT vs SPICE truth ---")
log(f"real LVS vision fixes accepted: {vis_used}/{len(lvs)}")
log(f"terminal (<2km) horizontal nav error: median {np.median(term[:,2]):.1f}m  p90 {np.percentile(term[:,2],90):.1f}m")
log(f"touchdown horizontal nav error: {errs[-1,2]:.1f}m (3D {errs[-1,3]:.1f}m) at alt {errs[-1,1]:.0f}m")
log("DONE")

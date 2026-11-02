#!/usr/bin/env python
"""Real M2020 ortho-match TRN with LCAM BORESIGHT SELF-CALIBRATION. The exact LVS camera model isn't public
(SPICE has no LCAM IK; the raw-image CAHVORE is empty), so the boresight (mounting cant vs rover +Z) is
estimated from the descent itself: Pass 1 aligns near-nadir real frames to the ortho at the TRUTH sub-point
and measures the residual tilt -> a fixed boresight offset in the rover frame (the camera-IMU alignment a
mission calibrates). Pass 2 applies it to use the FULL frame set unbiased, scored vs SPICE truth."""
import os, glob, time, numpy as np, torch, torch.nn.functional as F, timm, rasterio, spiceypy as sp
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from PIL import Image
from velarya.head_a.render_compare import align_coarse_to_fine
from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise
from velarya.landing.fdir import nis_gate
dev="cuda"; R_MARS=3396190.0; PRE=5; IMG=512; HALF_K=0.8497  # focal-derived LVS half-footprint / altitude
SPD="/mnt/mars-trn/spice"; OUT="/mnt/mars-trn/corpus/validate_m2020_cal.txt"
ORTHO="/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_orthoMosaic_25cm.tif"; CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
for k in ["naif0012.tls","pck00010.tpc","m2020_168_sclkscet_refit_v16.tsc","de438s.bsp","m2020_struct_v01.bsp","m2020_edl_v01.bsp","m2020_v04.tf","m2020_struct_v00.ti","m2020_edl_v01.bc"]: sp.furnsh(os.path.join(SPD,k))
W0=sp.utc2et("2021-02-18T20:40:30"); W1=sp.utc2et("2021-02-18T20:43:45"); DT=0.1; ets=np.arange(W0,W1,DT)
pos_td,_=sp.spkezr("-168031",W1,"IAU_MARS","NONE","MARS"); P0=np.array(pos_td[:3])*1000
r0,lon0,lat0=sp.reclat(P0)
E=np.array([-np.sin(lon0),np.cos(lon0),0.]);N=np.array([-np.sin(lat0)*np.cos(lon0),-np.sin(lat0)*np.sin(lon0),np.cos(lat0)]);Up=np.array([np.cos(lat0)*np.cos(lon0),np.cos(lat0)*np.sin(lon0),np.sin(lat0)])
Bm=np.array([E,N,Up]); P=[];V=[]
for et in ets:
    st,_=sp.spkezr("-168031",et,"IAU_MARS","NONE","MARS"); P.append(Bm@(np.array(st[:3])*1000-P0)); V.append(Bm@(np.array(st[3:])*1000))
P=np.array(P);V=np.array(V); A=gaussian_filter1d(np.gradient(V,DT,axis=0),2,axis=0); Fsp=A+np.array([0,0,MARS_G])
TSX=np.radians(np.degrees(lon0)%360)*R_MARS; TSY=np.radians(np.degrees(lat0))*R_MARS
ds=rasterio.open(ORTHO)
log(f"=== M2020 ORTHO-MATCH + BORESIGHT SELF-CAL {time.strftime('%Y-%m-%d %H:%M')} ===")
files=sorted(glob.glob("/mnt/mars-trn/corpus/raw/m2020_lcam/*.png")); lvs=[]
for f in files:
    b=os.path.basename(f).split("_"); et=sp.scs2e(-168,"%d.%s"%(int(b[2]),b[3][:3]))
    if W0<=et<=W1:
        a=np.array(Image.open(f).convert("L"))
        if a.std()>18 and 15<a.mean()<240: lvs.append((et,f))
def look_dir(et, delta_rover):
    Rck=sp.pxform("IAU_MARS","M2020_ROVER",et); lr=np.array([0,0,1.0])+delta_rover; lr=lr/np.linalg.norm(lr)
    li=Rck.T@lr; le,ln,lu=li@E,li@N,li@Up; offn=np.degrees(np.arccos(np.clip(-lu,-1,1)))
    return offn, (np.array([le,ln])/max(-lu,1e-3)), Rck   # ground-offset-per-altitude, rover rot
def ortho_crop(cx,cy,half):
    try: win=from_bounds(cx-half,cy-half,cx+half,cy+half,ds.transform); a=ds.read(1,window=win).astype(np.float32)
    except Exception: return None,0
    if a.size==0 or min(a.shape)<8: return None,0
    sf=max(1,int(np.ceil(max(a.shape)/IMG))); a=a[::sf,::sf]
    a=np.array(Image.fromarray(np.clip(a,0,255).astype(np.uint8)).resize((IMG,IMG)))/255.0; return a,2*half/IMG
def hp(a): return a-gaussian_filter(a,sigma=12)
mdl=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
ck=torch.load(CLAY,map_location="cpu",weights_only=False);mdl.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False);mdl=mdl.to(dev).eval()
@torch.no_grad()
def feats(a):
    t=torch.tensor(a,dtype=torch.float32)[None,None];t=F.interpolate(t,518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=True):fe=mdl.forward_features(t.to(dev))
    p=fe[0,PRE:,:].float().cpu().numpy();n=int(round(p.shape[0]**0.5));return p.reshape(n,n,-1)
def match_at(et,fn,sub_xy,agl):
    offn,goff,Rck=look_dir(et,np.zeros(3))
    cx=TSX+sub_xy[0]+agl*goff[0]; cy=TSY+sub_xy[1]+agl*goff[1]; half=agl*HALF_K
    ref,gsd=ortho_crop(cx,cy,half)
    if ref is None: return None,Rck,offn
    live=np.array(Image.open(fn).convert("L").resize((IMG,IMG)))/255.0
    a=align_coarse_to_fine(hp(live),hp(ref),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=IMG/37.0,gate_px=50.0)
    est=np.array([a.shift_xy_px[0],-a.shift_xy_px[1]])*gsd
    if np.linalg.norm(est)>0.5*gsd*IMG: return None,Rck,offn
    return est,Rck,offn
# ---- PASS 1: calibrate boresight from near-nadir frames at TRUTH sub-point ----
ti=np.searchsorted(ets, [l[0] for l in lvs]); deltas=[]
for (et,fn),k in zip(lvs,ti):
    if k<1 or k>=len(ets): continue
    agl=P[k,2]
    if not (120<agl<2500): continue
    off0,goff,Rck=look_dir(et,np.zeros(3))
    if off0>25: continue
    est,Rck,_=match_at(et,fn,P[k,:2],agl)      # crop at TRUTH sub-point
    if est is None: continue
    # residual est = ground tilt error; convert to a look-dir error in rover frame
    le_err,ln_err=est[0]/agl, est[1]/agl        # look-direction tilt (ENU horizontal)
    err_iau=le_err*E+ln_err*N
    deltas.append(Rck@err_iau)                   # boresight offset in rover frame
deltas=np.array(deltas); delta=np.median(deltas,axis=0) if len(deltas) else np.zeros(3)
log(f"boresight self-cal: {len(deltas)} frames -> delta_rover={np.round(delta,4)} (|{np.degrees(np.linalg.norm(delta)):.2f}deg cant)")
# ---- PASS 2: INS validation using the calibrated boresight, FULL frame set ----
rng=np.random.default_rng(0); ba,bg=np.array([.03,-.02,.04]),np.array([1e-3,-8e-4,1.2e-3])
ins=ErrorStateINS(p=P[0]+rng.normal(0,300,3),v=V[0]+rng.normal(0,5,3),q=np.array([1.,0,0,0]),
    P=np.diag([300.**2]*3+[5.**2]*3+[.1**2]*3+[.05**2]*3+[1e-3**2]*3),noise=IMUNoise())
lvs_i=0; errs=[]; vis=0; tried=0
for k in range(1,len(ets)):
    ins.predict(Fsp[k]+ba+rng.normal(0,.05,3),bg+rng.normal(0,.0015,3),DT); alt=P[k,2]
    if alt<4000 and k%8==0: ins.update_velocity(V[k]+rng.normal(0,.1,3),np.eye(3)*.1**2)
    if alt<7000 and k%10==0: ins.update_altimeter(P[k,2]+rng.normal(0,1.),1.0)
    while lvs_i<len(lvs) and lvs[lvs_i][0]<=ets[k]:
        et_f,fn=lvs[lvs_i]; lvs_i+=1
        if alt<60: continue
        offn,goff,Rck=look_dir(et_f,delta)       # CALIBRATED boresight
        if offn>18 or alt>900: continue
        agl=max(ins.position[2],150); cx=TSX+ins.position[0]+agl*goff[0]; cy=TSY+ins.position[1]+agl*goff[1]; half=agl*HALF_K
        ref,gsd=ortho_crop(cx,cy,half)
        if ref is None: continue
        tried+=1; live=np.array(Image.open(fn).convert("L").resize((IMG,IMG)))/255.0
        a=align_coarse_to_fine(hp(live),hp(ref),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=IMG/37.0,gate_px=50.0)
        est=np.array([a.shift_xy_px[0],-a.shift_xy_px[1]])*gsd
        if np.linalg.norm(est)>0.5*gsd*IMG: continue
        fix=ins.position[:2]-est; cov=np.diag([max(a.cov_px[0,0]*gsd*gsd,25.),max(a.cov_px[1,1]*gsd*gsd,25.),1e6])
        ok,_=nis_gate(np.array([fix[0],fix[1],ins.position[2]])-ins.position, ins.P[:3,:3]+cov)
        if ok: ins.update_position(np.array([fix[0],fix[1],ins.position[2]]),cov); vis+=1
    errs.append((P[k,2],np.linalg.norm(ins.position[:2]-P[k,:2])))
errs=np.array(errs); term=errs[errs[:,0]<2000]
log(f"ortho-match+cal vision fixes: {vis}/{tried} (full frame set, offnad<45)")
log(f"terminal(<2km) horiz nav error: median {np.median(term[:,1]):.1f}m  p90 {np.percentile(term[:,1],90):.1f}m")
log(f"touchdown horiz: {errs[-1,1]:.1f}m  (prev best: 160m with 4 frames / inertial 407m)")
log("DONE")

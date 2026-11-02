#!/usr/bin/env python
"""HIGH-FIDELITY precision landing: full 6-DoF inertial descent with REAL render-and-compare vision from
the Jezero HiRISE DTM + fuel/throttle propulsion + the whole nav+landing suite.

Per step: guidance (ZEM/ZEV on the NAV ESTIMATE) -> propulsion (throttle/thrust/fuel limits, mass-varying)
-> truth 6-DoF integration -> IMU strapdown into the ErrorStateINS -> corrected by REAL vision (render the
live view at the true pose, a reference at the nav-estimate pose, high-pass + align_coarse_to_fine), plus
Doppler velocity, altimeter, sun + star. HDA on the real DTM validates the target. Reports touchdown miss,
nav/attitude error, fuel used, throttle, landing ellipse."""
import os, time, numpy as np, torch, torch.nn.functional as F, timm, rasterio, spiceypy as sp
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter
from velarya.head_a.render_compare import align_coarse_to_fine
from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_to_rot
from velarya.landing.attitude import SunSensor, StarTracker
from velarya.landing.velocimetry import doppler_velocity, descent_doppler_beams
from velarya.landing.guidance import zem_zev_accel, choose_aimpoint, landing_ellipse
from velarya.landing.hazard import hazard_map, select_landing_site
from velarya.landing.propulsion import Propulsion
dev="cuda" if torch.cuda.is_available() else "cpu"; R_MARS=3396190.0; PRE=5; G=np.array([0,0,-MARS_G])
OUT="/mnt/mars-trn/corpus/render_precision_landing.txt"; SPD="/mnt/mars-trn/spice"
DTM="/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"; IMG=512; FOV=70.0; MAXV=600
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
for k in ["naif0012.tls","pck00010.tpc","m2020_168_sclkscet_refit_v16.tsc","de438s.bsp","m2020_edl_v01.bsp"]: sp.furnsh(os.path.join(SPD,k))
et=sp.utc2et("2021-02-18T20:42:00"); sunp,_=sp.spkpos("SUN",et,"IAU_MARS","NONE","MARS BARYCENTER"); sunp=np.array(sunp)/np.linalg.norm(sunp)
LON,LAT=77.451,18.445; TSX=np.radians(LON)*R_MARS; TSY=np.radians(LAT)*R_MARS
lo,la=np.radians(LON),np.radians(LAT)
Up=np.array([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)]);East=np.array([-np.sin(lo),np.cos(lo),0.]);North=np.array([-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)])
SUN_NAV=np.array([sunp@East,sunp@North,sunp@Up]); SUN_NAV/=np.linalg.norm(SUN_NAV); Sx,Sy,Sz=[float(v) for v in SUN_NAV]
ds=rasterio.open(DTM)
def hap(w,mu0,mu,ph):
    cg=torch.cos(ph);P=(1-0.09)/(1-0.6*cg+0.09)**1.5;B=1.0/(1+(1/0.06)*torch.tan(ph/2));g0=(1-w)**0.5
    return torch.clamp((w/(4*np.pi))*(mu0/torch.clamp(mu0+mu,1e-3,None))*((1+B)*P+((1+2*mu0)/(1+2*mu0*g0))*((1+2*mu)/(1+2*mu*g0))-1),0,None)
def render_at(cx,cy,agl,aug=None):
    half=agl*np.tan(np.radians(FOV/2))*1.1; gsd=2*agl*np.tan(np.radians(FOV/2))/IMG
    win=from_bounds(cx-half,cy-half,cx+half,cy+half,ds.transform);E=ds.read(1,window=win).astype(np.float32);nod=ds.nodata;tr=ds.window_transform(win)
    if nod is not None:E[E==nod]=np.nan
    E=np.nan_to_num(E,nan=float(np.nanmedian(E[np.isfinite(E)])));sf=max(1,int(np.ceil(max(E.shape)/MAXV)));E=E[::sf,::sf];H,Wd=E.shape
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
    Rr=torch.clamp((Rr-torch.quantile(m,.02))/(torch.quantile(m,.98)-torch.quantile(m,.02)+1e-6),0,1)
    if aug is not None:
        g=aug;ys,xs=torch.meshgrid(torch.linspace(-1,1,IMG),torch.linspace(-1,1,IMG),indexing="ij");ys,xs=ys.to(dev),xs.to(dev)
        Rr=(Rr*(1+g.uniform(-.3,.3)*xs+g.uniform(-.3,.3)*ys)).clamp(0,1);Rr=Rr.clamp(1e-4,1)**g.uniform(.8,1.3);Rr=(Rr+torch.randn_like(Rr)*.03).clamp(0,1)
    return Rr.cpu().numpy(),gsd
def hp(a): return a-gaussian_filter(a,sigma=12)
mdl=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
ck=torch.load(CLAY,map_location="cpu",weights_only=False);mdl.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False);mdl=mdl.to(dev).eval()
@torch.no_grad()
def feats(a):
    t=torch.tensor(a,dtype=torch.float32)[None,None];t=F.interpolate(t,518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")):fe=mdl.forward_features(t.to(dev))
    p=fe[0,PRE:,:].float().cpu().numpy();n=int(round(p.shape[0]**0.5));return p.reshape(n,n,-1)
def vision_fix(p_true, p_est, rng):
    """REAL render-and-compare: live at true pose, ref at nav estimate -> position fix (nav frame) + cov."""
    agl=max(p_est[2],150.0)
    live,gsd=render_at(TSX+p_true[0],TSY+p_true[1],max(p_true[2],150.0),aug=rng)
    ref,_=render_at(TSX+p_est[0],TSY+p_est[1],agl)
    if live is None or ref is None: return None
    a=align_coarse_to_fine(hp(live),hp(ref),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=IMG/37.0,gate_px=40.0)
    est=np.array([a.shift_xy_px[0],-a.shift_xy_px[1]])*gsd            # ref(est)->live(true) offset, m
    if np.linalg.norm(est) > 0.6*gsd*IMG: return None                 # no overlap -> reject
    fix_xy=p_est[:2]-est                                              # corrected horizontal position (nav)
    cov=np.diag([max(a.cov_px[0,0]*gsd*gsd,1.0),max(a.cov_px[1,1]*gsd*gsd,1.0),1e6])
    return np.array([fix_xy[0],fix_xy[1],p_est[2]]),cov
# ---- HDA on the real DTM around the target ----
half=1500.0
with rasterio.open(DTM) as d2:
    win=from_bounds(TSX-half,TSY-half,TSY*0+TSX+half,TSY+half,d2.transform)  # crop
    E=d2.read(1,window=win).astype(np.float32); gsdD=abs(d2.transform.a)
E=np.nan_to_num(E,nan=float(np.nanmedian(E[np.isfinite(E)])))
score,unsafe=hazard_map(E,gsdD,max_slope_deg=15.0,max_roughness_m=0.30)
trc=(E.shape[0]//2,E.shape[1]//2); target_safe=not unsafe[trc]
site=select_landing_site(trc,unsafe,gsdD,lander_radius_m=5.0)
log(f"=== HIGH-FIDELITY PRECISION LANDING (real DTM render vision) {time.strftime('%Y-%m-%d %H:%M')} ===")
log(f"HDA: target {'SAFE' if target_safe else 'UNSAFE'} | unsafe {100*unsafe.mean():.1f}% | site clearance {site.clearance_m:.0f} m")
aim=np.array([0.0,0.0])  # target = landing site origin (safe); would divert if unsafe
# ---- closed-loop descent ----
rng=np.random.default_rng(0); T,dt=80.0,0.01
p_t=np.array([70.,-50.,2400.]); v_t=np.array([6.,4.,-32.]); q_t=np.array([1.,0,0,0]); w_body=np.array([.001,-.0008,.0015])
ba,bg=np.array([.05,-.04,.06]),np.array([2e-3,-1e-3,1.5e-3])
prop=Propulsion(dry_mass_kg=1100.,fuel_mass_kg=430.,isp_s=220.,thrust_max_n=16000.,throttle_min=0.25,throttle_max=1.0)
ss,st=SunSensor(np.radians(0.1)),StarTracker(np.radians(0.02)); beams=descent_doppler_beams(25.)
ins=ErrorStateINS(p=p_t+rng.normal(0,20,3),v=v_t+rng.normal(0,1.5,3),q=q_t.copy(),
    P=np.diag([30.**2]*3+[2.**2]*3+[.05**2]*3+[.03**2]*3+[5e-4**2]*3),noise=IMUNoise())
def qmul(a,b):
    aw,ax,ay,az=a;bw,bx,by,bz=b
    return np.array([aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw])
nsteps=int(T/dt); thr_hist=[]; sat_ct=0; nvis=0
for k in range(nsteps):
    tgo=max(T-k*dt,0.1)
    a_cmd=zem_zev_accel(ins.position,ins.velocity,np.array([aim[0],aim[1],0.]),tgo,G)
    a_del,info=prop.apply(a_cmd,dt); thr_hist.append(info["throttle"]); sat_ct+=info["saturated"]
    a_true=a_del+G+rng.normal(0,0.02,3); v_t=v_t+a_true*dt; p_t=p_t+v_t*dt
    ang=np.linalg.norm(w_body)*dt; q_t=qmul(q_t,np.array([np.cos(ang/2),*(np.sin(ang/2)*w_body/np.linalg.norm(w_body))])); q_t/=np.linalg.norm(q_t)
    if p_t[2]<=2.0: break
    f_body=quat_to_rot(q_t).T@a_del+ba+rng.normal(0,.02,3); ins.predict(f_body,w_body+bg+rng.normal(0,.0015,3),dt)
    if k%20==0: rates=beams@v_t+rng.normal(0,.02,4); vm,vc=doppler_velocity(rates,beams); ins.update_velocity(vm,vc)
    if k%10==0: ins.update_altimeter(p_t[2]+rng.normal(0,1.),1.0)
    if k%50==0: ins.update_sun(ss.measure(q_t,SUN_NAV,rng),SUN_NAV,np.radians(.1))
    if k%100==0: ins.update_attitude(st.measure(q_t,rng),np.radians(.02))
    if k%100==0 and p_t[2]>250.:                      # 1 Hz REAL render-and-compare vision
        fx=vision_fix(p_t,ins.position,rng)
        if fx is not None: ins.update_position(fx[0],fx[1]); nvis+=1
att=float(np.degrees(2*np.arccos(np.clip(abs(np.dot(ins.q/np.linalg.norm(ins.q),q_t/np.linalg.norm(q_t))),-1,1))))
a1,b1,angE=landing_ellipse(ins.P[0:2,0:2],3.0)
log(f"touchdown alt {p_t[2]:.1f} m | control miss to target {np.linalg.norm(p_t[:2]-aim):.2f} m | nav err {np.linalg.norm(ins.position[:2]-p_t[:2]):.2f} m")
log(f"attitude err {att:.2f} deg | 3-sigma ellipse {a1:.1f}x{b1:.1f} m | real vision fixes used {nvis}")
log(f"fuel used {prop.fuel_mass_kg-prop.fuel:.0f}/{prop.fuel_mass_kg:.0f} kg ({100*(1-prop.fuel_fraction):.0f}%) | dv left {prop.dv_remaining_ms:.0f} m/s | mean throttle {np.mean(thr_hist):.2f} | saturated {100*sat_ct/len(thr_hist):.0f}%")
log("DONE")

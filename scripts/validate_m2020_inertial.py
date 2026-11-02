#!/usr/bin/env python
"""TIER-3 (partial): replay the REAL M2020 descent trajectory and score the INERTIAL + velocity/altitude
fusion against SPICE truth. No renderer/vision (the Jezero DTM + LVS frames were removed from the OWC by a
co-tenant cleanup); this validates that the nav fusion reconstructs the ACTUAL Perseverance descent from a
realistic IMU (derived from the real trajectory) + a TDS Doppler-radar velocity + altimeter."""
import os, time, numpy as np, spiceypy as sp
from scipy.ndimage import gaussian_filter1d
from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise
OUT="/mnt/mars-trn/corpus/validate_m2020_inertial.txt"; SPD="/mnt/mars-trn/spice"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
for k in ["naif0012.tls","pck00010.tpc","m2020_168_sclkscet_refit_v16.tsc","de438s.bsp","m2020_edl_v01.bsp"]: sp.furnsh(os.path.join(SPD,k))
W0=sp.utc2et("2021-02-18T20:40:30"); W1=sp.utc2et("2021-02-18T20:43:45"); DT=0.1
ets=np.arange(W0,W1,DT)
pos_td,_=sp.spkezr("-168031",W1,"IAU_MARS","NONE","MARS"); P0=np.array(pos_td[:3])*1000
r0,lon0,lat0=sp.reclat(P0)
East=np.array([-np.sin(lon0),np.cos(lon0),0.]);North=np.array([-np.sin(lat0)*np.cos(lon0),-np.sin(lat0)*np.sin(lon0),np.cos(lat0)]);Up=np.array([np.cos(lat0)*np.cos(lon0),np.cos(lat0)*np.sin(lon0),np.sin(lat0)])
B=np.array([East,North,Up]); P=[];V=[]
for et in ets:
    st,_=sp.spkezr("-168031",et,"IAU_MARS","NONE","MARS"); P.append(B@(np.array(st[:3])*1000-P0)); V.append(B@(np.array(st[3:])*1000))
P=np.array(P);V=np.array(V); A=gaussian_filter1d(np.gradient(V,DT,axis=0),2,axis=0); Fsp=A+np.array([0,0,MARS_G])
log(f"=== TIER-3 REAL M2020 INERTIAL VALIDATION {time.strftime('%Y-%m-%d %H:%M')} | {len(ets)} samples {ets[-1]-ets[0]:.0f}s ===")
log(f"truth descent: alt {P[0,2]:.0f}m->{P[-1,2]:.0f}m | speed {np.linalg.norm(V[0]):.0f}->{np.linalg.norm(V[-1]):.0f} m/s | real landing {np.degrees(lon0)%360:.4f}E {np.degrees(lat0):.4f}N")
log("sensors: IMU (derived from SPICE truth) + TDS Doppler velocity + altimeter (modeled from truth). No vision (DTM/LVS removed from OWC).")
def trial(seed, aided):
    rng=np.random.default_rng(seed); ba,bg=np.array([.03,-.02,.04]),np.array([1e-3,-8e-4,1.2e-3])
    ins=ErrorStateINS(p=P[0]+rng.normal(0,300,3),v=V[0]+rng.normal(0,5,3),q=np.array([1.,0,0,0]),
        P=np.diag([300.**2]*3+[5.**2]*3+[.1**2]*3+[.05**2]*3+[1e-3**2]*3),noise=IMUNoise())
    err=[]
    for k in range(1,len(ets)):
        ins.predict(Fsp[k]+ba+rng.normal(0,.05,3),bg+rng.normal(0,.0015,3),DT)
        if aided:
            alt=P[k,2]
            if alt<4000 and k%8==0: ins.update_velocity(V[k]+rng.normal(0,.1,3),np.eye(3)*.1**2)
            if alt<7000 and k%10==0: ins.update_altimeter(P[k,2]+rng.normal(0,1.),1.0)
        err.append((P[k,2],np.linalg.norm(ins.position[:2]-P[k,:2]),np.linalg.norm(ins.position-P[k])))
    return np.array(err)
for aided,label in [(False,"IMU-only (dead reckon)"),(True,"IMU + TDS velocity + altimeter")]:
    E=[trial(s,aided) for s in range(8)]; Em=np.mean(E,axis=0)
    term=Em[Em[:,0]<2000]
    log(f"[{label:<32}] terminal(<2km) horiz {np.median(term[:,1]):6.1f}m | touchdown horiz {Em[-1,1]:6.1f}m (3D {Em[-1,2]:.1f}m) @ alt {Em[-1,0]:.0f}m")
log("(validates the inertial + velocity/altitude fusion against the REAL Perseverance descent trajectory.)")
log("DONE")

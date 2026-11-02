#!/usr/bin/env python
"""CAPSTONE: one continuous descent, powered/CTX (5 m/px) -> terminal/HiRISE (0.25 m/px), with the
accumulated position error CARRIED across the phase handover (a bad coarse phase hurts terminal).
Compares 3 Head-B detector policies on identical seeds/maps:
  LoG-only     : LoG both phases          (terminal tail is bad)
  fine-only    : CTX-fine + HiRISE-fine   (coarse phase starves PnP)
  phase-aware  : LoG powered + HiRISE-fine terminal  (best of both -> should win)
Reports per-phase Head-B fire %, and terminal median/p95 error + within-budget. Phase-aware winning on
terminal accuracy = the altitude switch improves end-to-end accuracy."""
import glob, random, tarfile, io, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from velarya.head_a.render_compare import align_coarse_to_fine
from velarya.head_a.pose_cov import px_to_metric_cov, assemble_pose_cov
from velarya.head_b.crater_detect import detect_craters
from velarya.head_b.crater_head import FineFuseCraterHead, detect_from_heatmap
from velarya.head_b.pnp import solve_pnp_nadir
from velarya.head_b.catalog import Correspondence
from velarya.estimator.state import NavState, Phase
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.gate import GrossErrorGate, ConfidenceLevel
from velarya.common.types import PoseFix
dev="cuda" if torch.cuda.is_available() else "cpu"
OUT="/mnt/mars-trn/corpus/rehearse_full_descent.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
PRE=5; CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"; W=256; GF=128
N1=18; N2=18; DT=1.0; PP=(W/2.0,W/2.0)
GSD_C=5.0; GSD_T=0.25; ALT_C0=2000.0; ALT_T0=350.0; SWITCH_ALT=400.0
BUD_C=30.0; BUD_T=5.0
def _feat():
    m=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
    ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    m.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False); return m.to(dev).eval()
FEAT=_feat()
@torch.no_grad()
def feats_t(w):
    x=F.interpolate(w[None,None],size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=FEAT.forward_features(x.to(dev))
    p=f[0,PRE:,:].float(); n=int(round(p.shape[0]**0.5)); return p.reshape(1,n,n,-1)
def feats(w): return feats_t(w)[0].cpu().numpy()
FINE_C=FineFuseCraterHead(1024,GF).to(dev); FINE_C.load_state_dict(torch.load("/mnt/mars-trn/checkpoints/fine_crater_head_ctx.pt",map_location=dev)); FINE_C.eval()
FINE_T=FineFuseCraterHead(1024,GF).to(dev); FINE_T.load_state_dict(torch.load("/mnt/mars-trn/checkpoints/fine_crater_head_hirise.pt",map_location=dev)); FINE_T.eval()
@torch.no_grad()
def fine_detect(win_np,head,thr=0.35,maxc=100):
    wt=torch.from_numpy(win_np.astype(np.float32)); wt=wt/255.0 if wt.max()>1.5 else wt
    pr=torch.sigmoid(head(feats_t(wt),wt[None,None].to(dev)))[0].cpu().numpy()
    return detect_from_heatmap(pr,W/GF,threshold=thr,max_craters=maxc)
def log_detect(win_np,maxc=60):
    return [(c.uv,c.score) for c in detect_craters(win_np,threshold=0.04,max_craters=maxc)]
def appear(w,g):
    h,wd=w.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,wd),indexing="ij")
    w=(w*(1+g.uniform(-0.3,0.3)*xs+g.uniform(-0.3,0.3)*ys)).clamp(0,1)
    w=w.clamp(1e-4,1)**g.uniform(0.8,1.3); w=((w-0.5)*g.uniform(0.9,1.15)+0.5).clamp(0,1)
    return (w+torch.randn_like(w)*0.025).clamp(0,1)
def win(M,cx,cy): return M[cy-W//2:cy+W//2, cx-W//2:cx+W//2]
def pick_map(shardglob,seed,minstd,fine_cat_head,gsd,thr_cat):
    sh=sorted(glob.glob(shardglob)); random.seed(seed); random.shuffle(sh)
    for s in sh:
        try: t=tarfile.open(s)
        except Exception: continue
        ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
        for m in ns[:12]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
            if a.shape[0]<512 or a.std()<minstd: continue
            cr=detect_craters(a, threshold=0.03, max_craters=80)
            if len(cr)<15: continue
            M=torch.from_numpy(a.astype(np.float32)/255.0)
            if fine_cat_head is not None:
                uv,sc=fine_detect(a,fine_cat_head,thr=thr_cat,maxc=160)
                if len(uv)<12: continue
                cat=uv*gsd
            else:
                cat=np.array([c.uv for c in cr],float)*gsd
            return M,cat
    return None,None
def head_b(win_np,alt,cat,pred,gsd,policy):
    # choose detector by policy + altitude
    if policy=="log": det=log_detect(win_np)
    elif policy=="fine": det=[(uv,s) for uv,s in zip(*fine_detect(win_np, FINE_C if gsd>1 else FINE_T))]
    else:  # phase-aware
        if alt>=SWITCH_ALT: det=log_detect(win_np)
        else: det=[(uv,s) for uv,s in zip(*fine_detect(win_np, FINE_T))]
    match=8.0 if gsd<1 else 22.0; itol=2.0 if gsd<1 else 5.0; rms=6.0 if gsd<1 else 18.0
    corrs=[]
    for uv,score in det:
        u,v=uv; ew=pred.position[:2]+(np.array([u,v])-np.array(PP))*gsd
        d=np.linalg.norm(cat-ew,axis=1); j=int(np.argmin(d))
        if d[j]<match: corrs.append(Correspondence(image_uv=np.array([u,v],float),world_xy=cat[j],score=float(score)))
    r=solve_pnp_nadir(corrs,focal_px=alt/gsd,principal_pt=PP,altitude_m=alt,inlier_tol_m=itol) if len(corrs)>=4 else None
    if r is not None and r.n_inliers>=4 and r.reproj_rms_m<rms:
        return r
    return None
def run(seed,policy):
    g=np.random.default_rng(seed)
    fc_c=FINE_C if policy=="fine" else None
    Mc,catc=pick_map("/mnt/mars-trn/corpus/shards/ctx/*.tar",seed,14,fc_c,GSD_C,0.30)
    fc_t=FINE_T if policy in ("fine","phase") else None
    Mt,catt=pick_map("/mnt/mars-trn/corpus/shards/hirise/*.tar",seed*7+3,16,fc_t,GSD_T,0.30)
    if Mc is None or Mt is None: return None
    # powered trajectory (CTX px)
    x0,y0=150.,150.; vx,vy=2.5,1.5; truth_c=[(x0+vx*k,y0+vy*k) for k in range(N1)]
    off=np.array([g.uniform(-25,25),g.uniform(-25,25)])
    mean=np.array([(x0+off[0])*GSD_C,(y0+off[1])*GSD_C,ALT_C0,0,0,-20.]); cov=np.diag([(35*GSD_C)**2]*2+[25.]+[100,100,25.])
    ekf=PhaseAwareEKF(NavState(mean=mean,cov=cov,phase=Phase.POWERED)); gate=GrossErrorGate()
    errs_c=[]; errs_t=[]; fireC=fireT=0; alt=ALT_C0
    gross_c=set(range(4,N1,7)); gross_t=set(range(3,N2,6)); gcaught=0; gtot=0
    for k in range(N1):
        alt=ALT_C0-(ALT_C0-ALT_T0)*k/N1; ekf.predict(DT); pred=ekf.state; cx,cy=truth_c[k]
        live=appear(win(Mc,int(round(cx)),int(round(cy))).clone(),g)
        px=int(np.clip(round(pred.position[0]/GSD_C),W//2+1,Mc.shape[1]-W//2-1)); py=int(np.clip(round(pred.position[1]/GSD_C),W//2+1,Mc.shape[0]-W//2-1))
        ref=win(Mc,px,py); a=align_coarse_to_fine(live.numpy(),ref.numpy(),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=W/37.0,gate_px=30.0)
        fa=np.array([px,py])*GSD_C - a.shift_xy_px*GSD_C; covA=assemble_pose_cov(px_to_metric_cov(a.cov_px,GSD_C))
        if k in gross_c: fa=fa+np.array([160.,-120.]); covA=assemble_pose_cov(np.eye(2)*20.0); gtot+=1
        fixes=[PoseFix(position_m=np.array([fa[0],fa[1],pred.position[2]]),covariance=covA,frame="f",confidence=0.8,source="A")]
        r=head_b(live.numpy(),alt,catc,pred,GSD_C,policy)
        if r is not None: fixes.append(PoseFix(position_m=np.array([r.position_xy_m[0],r.position_xy_m[1],pred.position[2]]),covariance=assemble_pose_cov(r.cov_xy_m,reg_cov_m2=0.0),frame="f",confidence=float(np.clip(r.n_inliers/10,0,1)),source="B")); fireC+=1
        dec=gate.evaluate(fixes,pred)
        if k in gross_c and not any(f.source=='A' for f in dec.accepted): gcaught+=1
        for f in dec.accepted: ekf.update(f)
        ekf.update_altimeter(alt,2.0); errs_c.append(np.linalg.norm(ekf.state.position[:2]-np.array([cx*GSD_C,cy*GSD_C])))
    # ---- handover: carry position ERROR into terminal (HiRISE) frame ----
    err_vec=ekf.state.position[:2]-np.array([truth_c[-1][0]*GSD_C,truth_c[-1][1]*GSD_C])
    tx0,ty0=150.,150.; tvx,tvy=1.5,1.0; truth_t=[(tx0+tvx*k,ty0+tvy*k) for k in range(N2)]
    new_mean=ekf.state.mean.copy(); new_mean[0]=truth_t[0][0]*GSD_T+err_vec[0]; new_mean[1]=truth_t[0][1]*GSD_T+err_vec[1]; new_mean[2]=ALT_T0
    new_mean[3]=tvx*GSD_T; new_mean[4]=tvy*GSD_T; new_mean[5]=-(ALT_T0-50.)/N2  # terminal-regime velocity (IMU-tracked)
    ekf.state.mean=new_mean
    _C=ekf.state.cov.copy(); _C[3,3]=_C[4,4]=_C[5,5]=0.25; ekf.state.cov=_C  # reset velocity uncertainty at handover; carry position cov
    try: ekf.state.phase=Phase.TERMINAL
    except Exception: pass
    for k in range(N2):
        alt=ALT_T0-(ALT_T0-50.)*k/N2; ekf.predict(DT); pred=ekf.state; cx,cy=truth_t[k]
        live=appear(win(Mt,int(round(cx)),int(round(cy))).clone(),g)
        px=int(np.clip(round(pred.position[0]/GSD_T),W//2+1,Mt.shape[1]-W//2-1)); py=int(np.clip(round(pred.position[1]/GSD_T),W//2+1,Mt.shape[0]-W//2-1))
        ref=win(Mt,px,py); a=align_coarse_to_fine(live.numpy(),ref.numpy(),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=W/37.0,gate_px=30.0)
        fa=np.array([px,py])*GSD_T - a.shift_xy_px*GSD_T; covA=assemble_pose_cov(px_to_metric_cov(a.cov_px,GSD_T))
        if k in gross_t: fa=fa+np.array([40.,-30.]); covA=assemble_pose_cov(np.eye(2)*5.0); gtot+=1
        fixes=[PoseFix(position_m=np.array([fa[0],fa[1],pred.position[2]]),covariance=covA,frame="f",confidence=0.8,source="A")]
        r=head_b(live.numpy(),alt,catt,pred,GSD_T,policy)
        if r is not None: fixes.append(PoseFix(position_m=np.array([r.position_xy_m[0],r.position_xy_m[1],pred.position[2]]),covariance=assemble_pose_cov(r.cov_xy_m,reg_cov_m2=0.0),frame="f",confidence=float(np.clip(r.n_inliers/10,0,1)),source="B")); fireT+=1
        dec=gate.evaluate(fixes,pred)
        if k in gross_t and not any(f.source=='A' for f in dec.accepted): gcaught+=1
        for f in dec.accepted: ekf.update(f)
        ekf.update_altimeter(alt,1.0); errs_t.append(np.linalg.norm(ekf.state.position[:2]-np.array([cx*GSD_T,cy*GSD_T])))
    return dict(ec=np.array(errs_c),et=np.array(errs_t),fireC=fireC,fireT=fireT,gcaught=gcaught,gtot=gtot,n1=N1,n2=N2)
log(f"=== FULL DESCENT (CTX->HiRISE, error carried, +gross stress) {time.strftime('%Y-%m-%d %H:%M')} | powered {N1}@GSD{GSD_C} -> terminal {N2}@GSD{GSD_T}, switch@{SWITCH_ALT}m ===")
for policy,label in [("log","LoG-only"),("fine","fine-only"),("phase","phase-aware")]:
    EC=[]; ET=[]; FC=FT=NT=0; GC=GT=0
    for seed in range(12):
        r=run(seed,policy)
        if r is None: continue
        EC.append(r["ec"]); ET.append(r["et"]); FC+=r["fireC"]; FT+=r["fireT"]; GC+=r["gcaught"]; GT+=r["gtot"]; NT+=1
    if not ET: log(f"[{label}] no maps"); continue
    EC=np.array(EC); ET=np.array(ET); term=ET[:,4:]  # terminal converged tail
    log(f"[{label:<12}] terminal med {np.median(term):.2f}m p95 {np.percentile(term,95):.2f}m within{BUD_T}m {100*np.mean(term<BUD_T):.0f}% | powered fire {100*FC/max(NT*N1,1):.0f}% terminal fire {100*FT/max(NT*N2,1):.0f}% | gross rej {GC}/{GT} | powered-end med {np.median(EC[:,-1]):.1f}m")
log("(phase-aware terminal p95/within-budget >= both baselines = the altitude switch improves end-to-end accuracy)")
log("DONE")

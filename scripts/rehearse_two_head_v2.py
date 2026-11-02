#!/usr/bin/env python
"""Two-head (A+B) fusion descent rehearsal on real crater-rich CTX (CPU).
Per frame: Head A (render-and-compare) AND Head B (crater detect + nadir PnP) both produce a PoseFix;
the gross-error gate fuses them (HIGH when they corroborate; prior breaks ties when they disagree);
the EKF integrates. We inject a gross error into Head A on some frames and show the SECOND head +
prior reject it -> two independent heads catch what one cannot. Ground truth known -> report error."""
import glob, random, tarfile, io, time, os, numpy as np, torch, torch.nn.functional as F
from velarya.head_a.render_compare import align_translation, align_coarse_to_fine
import timm
from velarya.head_a.pose_cov import px_to_metric_cov, assemble_pose_cov
from velarya.head_b.crater_detect import detect_craters
from velarya.head_b.pnp import solve_pnp_nadir
from velarya.head_b.catalog import Correspondence
from velarya.estimator.state import NavState, Phase
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.gate import GrossErrorGate, ConfidenceLevel
from velarya.common.types import PoseFix, GateFlag
OUT="/mnt/mars-trn/corpus/rehearse_two_head_v2.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
GSD=5.0; W=256; STEPS=36; DT=1.0; ALT=2000.0; FOCAL=ALT/GSD; PP=(W/2.0,W/2.0); BUDGET=30.0
PRE=5; CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
def _build_feat():
    m=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
    ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    m.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False)
    return m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
FEAT=_build_feat()
@torch.no_grad()
def feats(w):
    dv="cuda" if torch.cuda.is_available() else "cpu"
    x=F.interpolate(w[None,None],size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dv=="cuda")): f=FEAT.forward_features(x.to(dv))
    p=f[0,PRE:,:].float().cpu().numpy(); n=int(round(p.shape[0]**0.5)); return p.reshape(n,n,-1)
def appear(w,g):
    h,wd=w.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,wd),indexing="ij")
    w=(w*(1+g.uniform(-0.3,0.3)*xs+g.uniform(-0.3,0.3)*ys)).clamp(0,1)
    w=w.clamp(1e-4,1)**g.uniform(0.8,1.3); w=((w-0.5)*g.uniform(0.9,1.15)+0.5).clamp(0,1)
    return (w+torch.randn_like(w)*0.025).clamp(0,1)
def win(M,cx,cy): return M[cy-W//2:cy+W//2, cx-W//2:cx+W//2]
def run(seed):
    g=np.random.default_rng(seed); sh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.seed(seed); random.shuffle(sh)
    M=None; cat=None
    for s in sh:
        t=tarfile.open(s); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
        for m in ns[:12]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
            if a.std()<14: continue
            cr=detect_craters(a, threshold=0.03, max_craters=60)
            if len(cr)>=12:  # need a crater-rich map for Head B
                M=torch.from_numpy(a.astype(np.float32)/255.0)
                cat=np.array([c.uv for c in cr],float)*GSD  # catalog world_xy (meters) = tile px * GSD
                break
        if M is not None: break
    if M is None: return None
    x0,y0=140.0,140.0; vx,vy=2.5,1.5; truth=[(x0+vx*k,y0+vy*k) for k in range(STEPS)]
    off=np.array([g.uniform(-25,25),g.uniform(-25,25)])
    mean=np.array([(x0+off[0])*GSD,(y0+off[1])*GSD,ALT,0,0,-20.0]); cov=np.diag([(35*GSD)**2]*2+[25.]+[100,100,25.])
    ekf=PhaseAwareEKF(NavState(mean=mean,cov=cov,phase=Phase.POWERED)); gate=GrossErrorGate()
    errs=[]; nA=nB=nboth=nhigh=0; gross=set(range(4,STEPS,7)); gcaught=0
    for k in range(STEPS):
        ekf.predict(DT); pred=ekf.state; cx,cy=truth[k]
        live=appear(win(M,int(round(cx)),int(round(cy))).clone(),g)
        px=int(np.clip(round(pred.position[0]/GSD),W//2+1,M.shape[1]-W//2-1)); py=int(np.clip(round(pred.position[1]/GSD),W//2+1,M.shape[0]-W//2-1))
        fixes=[]
        # --- Head A: render-and-compare ---
        ref=win(M,px,py); a=align_coarse_to_fine(live.numpy(),ref.numpy(),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=W/37.0,gate_px=30.0)
        fa_xy=np.array([px,py])*GSD - a.shift_xy_px*GSD; covA=assemble_pose_cov(px_to_metric_cov(a.cov_px,GSD))
        if k in gross:  # inject an overconfident wrong Head-A fix
            fa_xy=fa_xy+np.array([160.,-120.]); covA=assemble_pose_cov(np.eye(2)*20.0)
        fixes.append(PoseFix(position_m=np.array([fa_xy[0],fa_xy[1],pred.position[2]]),covariance=covA,frame="f",confidence=0.8,source="A")); nA+=1
        # --- Head B: crater detect + PnP ---
        det=detect_craters(live.numpy(), threshold=0.04, max_craters=40)
        corrs=[]
        for c in det:
            u,v=c.uv; est_world=pred.position[:2]+ (np.array([u,v])-np.array(PP))*GSD
            d=np.linalg.norm(cat-est_world,axis=1); j=int(np.argmin(d))
            if d[j]<22.0: corrs.append(Correspondence(image_uv=np.array([u,v],float),world_xy=cat[j],score=float(c.score)))
        r=solve_pnp_nadir(corrs,focal_px=FOCAL,principal_pt=PP,altitude_m=ALT,inlier_tol_m=5.0) if len(corrs)>=4 else None
        if r is not None and r.n_inliers>=4 and r.reproj_rms_m<18.0:
            covB=assemble_pose_cov(r.cov_xy_m, reg_cov_m2=0.0)
            fixes.append(PoseFix(position_m=np.array([r.position_xy_m[0],r.position_xy_m[1],pred.position[2]]),covariance=covB,frame="f",confidence=float(np.clip(r.n_inliers/10,0,1)),source="B")); nB+=1
        # --- gate fuses ---
        dec=gate.evaluate(fixes,pred)
        srcs={f.source for f in dec.accepted}
        if "A" in srcs and "B" in srcs: nboth+=1
        if dec.confidence==ConfidenceLevel.HIGH: nhigh+=1
        if k in gross and not any(f.source=="A" for f in dec.accepted): gcaught+=1  # bad Head A rejected
        for f in dec.accepted: ekf.update(f)
        ekf.update_altimeter(ALT,2.0)
        errs.append(np.linalg.norm(ekf.state.position[:2]-np.array([cx*GSD,cy*GSD])))
    return dict(errs=np.array(errs),nA=nA,nB=nB,nboth=nboth,nhigh=nhigh,gross=len(gross),gcaught=gcaught,steps=STEPS)
log(f"=== TWO-HEAD v2 (coarse->fine A + B) REHEARSAL {time.strftime('%Y-%m-%d %H:%M')} | {STEPS} steps, budget {BUDGET}m ===")
E=[]; NB=Nboth=Nhigh=Gt=Gc=Ntot=0
for seed in range(12):
    r=run(seed)
    if r is None: continue
    E.append(r["errs"]); NB+=r["nB"]; Nboth+=r["nboth"]; Nhigh+=r["nhigh"]; Gt+=r["gross"]; Gc+=r["gcaught"]; Ntot+=r["steps"]
E=np.array(E); conv=E[:,8:]
log(f"runs={len(E)}  frames={Ntot}")
log(f"horizontal error (m): median {np.median(conv):.1f} | mean {conv.mean():.1f} | p95 {np.percentile(conv,95):.1f}")
log(f"within {BUDGET}m budget (converged): {100*np.mean(conv<BUDGET):.0f}%")
log(f"Head B fired: {100*NB/max(Ntot,1):.0f}% of frames | both heads accepted: {100*Nboth/max(Ntot,1):.0f}% | HIGH confidence: {100*Nhigh/max(Ntot,1):.0f}%")
log(f"injected gross Head-A errors rejected via 2nd head + prior: {Gc}/{Gt} ({100*Gc/max(Gt,1):.0f}%)")
log("DONE")

#!/usr/bin/env python
"""End-to-end TRN descent rehearsal — Head A v2 (coarse->fine: FM-feature lock gates pixel refine).
Same loop as rehearse_trn.py but the render-and-compare uses align_coarse_to_fine with CLAY dense
features for the robust lock, so the wrong-peak tail is rejected. Reports closed-loop error + gate."""
import glob, random, tarfile, io, time, os, numpy as np, torch, torch.nn.functional as F, timm
from velarya.head_a.render_compare import align_coarse_to_fine
from velarya.head_a.pose_cov import px_to_metric_cov, assemble_pose_cov
from velarya.estimator.state import NavState, Phase
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.gate import GrossErrorGate
from velarya.common.types import PoseFix
OUT="/mnt/mars-trn/corpus/rehearse_trn_v2.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
GSD=5.0; W=200; STEPS=40; DT=1.0; BUDGET_M=30.0; PRE=5
dev="cuda" if torch.cuda.is_available() else "cpu"
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
def build_clay():
    m=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
    ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    m.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False); return m.to(dev).eval()
FEAT=build_clay()
@torch.no_grad()
def feats(win):  # (W,W) torch [0,1] -> (37,37,C) numpy
    x=F.interpolate(win[None,None],size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=FEAT.forward_features(x.to(dev))
    p=f[0,PRE:,:].float().cpu().numpy(); n=int(round(p.shape[0]**0.5)); return p.reshape(n,n,-1)
FSTRIDE=W/37.0
def appear(w,g):
    h,wd=w.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,wd),indexing="ij")
    w=(w*(1+g.uniform(-0.35,0.35)*xs+g.uniform(-0.35,0.35)*ys)).clamp(0,1)
    w=w.clamp(1e-4,1)**g.uniform(0.75,1.4); w=((w-0.5)*g.uniform(0.85,1.2)+0.5).clamp(0,1)
    hz,air=g.uniform(0.1,0.35),g.uniform(0.55,0.8); w=w*(1-hz)+air*hz
    return (w+torch.randn_like(w)*0.03).clamp(0,1)
def win(M,cx,cy): return M[cy-W//2:cy+W//2, cx-W//2:cx+W//2]
def run(seed):
    g=np.random.default_rng(seed); sh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.seed(seed); random.shuffle(sh)
    M=None
    for s in sh:
        t=tarfile.open(s); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
        for m in ns[:10]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))
            if a[0].std()>14: M=torch.from_numpy(a[0].astype(np.float32)/255.0); break
        if M is not None: break
    x0,y0=120.0,120.0; vx,vy=3.5,2.0; truth=[(x0+vx*k,y0+vy*k) for k in range(STEPS)]
    off=np.array([g.uniform(-30,30),g.uniform(-30,30)])
    mean=np.array([(x0+off[0])*GSD,(y0+off[1])*GSD,2000.0,0,0,-20.0])
    cov=np.diag([(40*GSD)**2]*2+[25.0]+[100.,100.,25.])
    ekf=PhaseAwareEKF(NavState(mean=mean,cov=cov,phase=Phase.POWERED)); gate=GrossErrorGate()
    errs=[]; gross_steps=set(range(5,STEPS,8)); gc=0
    for k in range(STEPS):
        ekf.predict(DT); pred=ekf.state; cx,cy=truth[k]
        live=appear(win(M,int(round(cx)),int(round(cy))).clone(),g)
        px=int(np.clip(round(pred.position[0]/GSD),W//2+1,512-W//2-1)); py=int(np.clip(round(pred.position[1]/GSD),W//2+1,512-W//2-1))
        ref=win(M,px,py)
        a=align_coarse_to_fine(live.numpy(), ref.numpy(), live_feat=feats(live), ref_feat=feats(ref), feat_stride_px=FSTRIDE, gate_px=30.0)
        fix_xy=np.array([px,py])*GSD - a.shift_xy_px*GSD
        cov3=assemble_pose_cov(px_to_metric_cov(a.cov_px,GSD))
        if k in gross_steps: fix_xy=fix_xy+np.array([180.0,-140.0]); cov3=assemble_pose_cov(np.eye(2)*25.0)
        fix=PoseFix(position_m=np.array([fix_xy[0],fix_xy[1],pred.position[2]]),covariance=cov3,frame="f",confidence=0.8,source="A")
        dec=gate.evaluate([fix],pred)
        if dec.action=="fuse": ekf.update(fix)
        elif k in gross_steps: gc+=1
        ekf.update_altimeter(2000.0,2.0)
        errs.append(np.linalg.norm(ekf.state.position[:2]-np.array([cx*GSD,cy*GSD])))
    return np.array(errs), len(gross_steps), gc
log(f"=== TRN REHEARSAL v2 (Head A coarse->fine) {time.strftime('%Y-%m-%d %H:%M')} | {STEPS} steps, budget {BUDGET_M}m ===")
allе=[]; gt=0; gc=0
for seed in range(12):
    e,ng,ngc=run(seed); allе.append(e); gt+=ng; gc+=ngc
allе=np.array(allе); conv=allе[:,10:]
log(f"horizontal error (m): median {np.median(conv):.1f} | mean {conv.mean():.1f} | p95 {np.percentile(conv,95):.1f} | final {allе[:,-1].mean():.1f}")
log(f"within {BUDGET_M}m budget (converged): {100*np.mean(conv<BUDGET_M):.0f}%")
log(f"injected gross errors caught: {gc}/{gt} ({100*gc/max(gt,1):.0f}%)")
log("DONE")

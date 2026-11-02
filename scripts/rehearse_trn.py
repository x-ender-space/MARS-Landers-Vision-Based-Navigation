#!/usr/bin/env python
"""End-to-end TRN descent rehearsal on REAL CTX (CPU): prior -> Head A render-and-compare -> gross-error
gate -> phase-aware EKF, over a simulated descent trajectory. Ground truth is known (we generate the
descent frames), so we report closed-loop horizontal localisation error vs an EDL budget, and verify
injected gross errors are rejected."""
import glob, random, tarfile, io, time, os, numpy as np, torch, torch.nn.functional as F
from velarya.head_a.render_compare import align_translation
from velarya.head_a.pose_cov import px_to_metric_cov, assemble_pose_cov
from velarya.estimator.state import NavState, Phase, ProcessModelRegistry
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.gate import GrossErrorGate
from velarya.common.types import PoseFix
OUT="/mnt/mars-trn/corpus/rehearse_trn.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
GSD=5.0; W=200; STEPS=40; DT=1.0; BUDGET_M=30.0
def appear(w,g):  # descent-domain appearance shift on a map window
    h,wd=w.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,wd),indexing="ij")
    w=(w*(1+g.uniform(-0.35,0.35)*xs+g.uniform(-0.35,0.35)*ys)).clamp(0,1)
    w=w.clamp(1e-4,1)**g.uniform(0.75,1.4); w=((w-0.5)*g.uniform(0.85,1.2)+0.5).clamp(0,1)
    hz,air=g.uniform(0.1,0.35),g.uniform(0.55,0.8); w=w*(1-hz)+air*hz
    return (w+torch.randn_like(w)*0.03).clamp(0,1)
def win(M,cx,cy): return M[cy-W//2:cy+W//2, cx-W//2:cx+W//2]
def run(seed):
    g=np.random.default_rng(seed)
    # pick a high-texture real CTX tile as the map
    sh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.seed(seed); random.shuffle(sh)
    M=None
    for s in sh:
        t=tarfile.open(s); ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
        for m in ns[:10]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))
            if a[0].std()>14: M=torch.from_numpy(a[0].astype(np.float32)/255.0); break
        if M is not None: break
    # descent trajectory (true horizontal path in tile px), lander drifting while descending
    x0,y0=120.0,120.0; vx,vy=3.5,2.0
    truth=[(x0+vx*k, y0+vy*k) for k in range(STEPS)]
    # EKF init: coarse prior offset from truth[0], large covariance
    off=np.array([g.uniform(-30,30), g.uniform(-30,30)])  # px
    mean=np.array([(x0+off[0])*GSD,(y0+off[1])*GSD,2000.0, 0,0,-20.0])
    cov=np.diag([ (40*GSD)**2 ]*2 + [25.0] + [100.,100.,25.])
    ekf=PhaseAwareEKF(NavState(mean=mean,cov=cov,phase=Phase.POWERED))
    gate=GrossErrorGate()
    errs=[]; n_acc=0; n_rej=0; gross_steps=set(range(5,STEPS,8)); gross_caught=0
    for k in range(STEPS):
        ekf.predict(DT)
        pred=ekf.state
        cx,cy=truth[k]
        live=appear(win(M,int(round(cx)),int(round(cy))).clone(),g)
        # reference = map window at the EKF-predicted horizontal position
        px=int(np.clip(round(pred.position[0]/GSD), W//2+1, 512-W//2-1))
        py=int(np.clip(round(pred.position[1]/GSD), W//2+1, 512-W//2-1))
        ref=win(M,px,py)
        a=align_translation(live.numpy(), ref.numpy())
        fix_xy=np.array([px,py])*GSD - a.shift_xy_px*GSD          # HeadA convention: prior - shift
        cov3=assemble_pose_cov(px_to_metric_cov(a.cov_px,GSD))
        if k in gross_steps:  # inject an overconfident wrong-peak fix
            fix_xy=fix_xy+np.array([180.0,-140.0]); cov3=assemble_pose_cov(np.eye(2)*25.0)
        fix=PoseFix(position_m=np.array([fix_xy[0],fix_xy[1],pred.position[2]]),
                    covariance=cov3, frame="f", confidence=0.8, source="A")
        dec=gate.evaluate([fix], pred)
        if dec.action=="fuse":
            n_acc+=1; ekf.update(fix)
        else:
            n_rej+=1
            if k in gross_steps: gross_caught+=1
        ekf.update_altimeter(2000.0-20.0*k*0 + pred.position[2]*0 + 2000.0- k*0, 2.0)  # altimeter pins z
        err=np.linalg.norm(ekf.state.position[:2]-np.array([cx*GSD,cy*GSD]))
        errs.append(err)
    return np.array(errs), n_acc, n_rej, len(gross_steps), gross_caught
log(f"=== TRN REHEARSAL {time.strftime('%Y-%m-%d %H:%M')} | {STEPS} steps, GSD {GSD}, budget {BUDGET_M}m ===")
all_err=[]; gc=0; gt=0; acc=0; rej=0
for seed in range(12):
    e,na,nr,ngt,ngc=run(seed); all_err.append(e); gc+=ngc; gt+=ngt; acc+=na; rej+=nr
all_err=np.array(all_err)  # (runs, steps)
converged=all_err[:,10:]  # after initial convergence
log(f"horizontal error (m): median {np.median(converged):.1f} | mean {converged.mean():.1f} | p95 {np.percentile(converged,95):.1f} | final {all_err[:,-1].mean():.1f}")
log(f"within {BUDGET_M}m budget (converged): {100*np.mean(converged<BUDGET_M):.0f}%")
log(f"gate: accepted {acc}, rejected {rej} | injected gross errors caught: {gc}/{gt} ({100*gc/max(gt,1):.0f}%)")
log("DONE")

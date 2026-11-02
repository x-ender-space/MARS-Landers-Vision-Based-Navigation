#!/usr/bin/env python
"""(1) TERMINAL-DESCENT Head-B rehearsal at HiRISE scale (0.25 m/px) -- the regime where the #1 fine
head should WIN (small sharp craters), the complement to the CTX result. Self-consistent A/B: crater
catalog AND live detection from the SAME detector (LoG/LoG vs fine/fine), so no cross-detector penalty.
Reports Head B fire %, PnP inliers, final metric error, both/HIGH, gross rejection. Validates the
phase-aware Head B: LoG for the coarse/CTX phase, FineFuseCraterHead for terminal descent."""
import glob, random, tarfile, io, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from velarya.head_a.render_compare import align_coarse_to_fine
from velarya.head_a.pose_cov import px_to_metric_cov, assemble_pose_cov
from velarya.head_b.crater_detect import detect_craters
from velarya.head_b.crater_head import FineFuseCraterHead, heatmap_target, detect_from_heatmap
from velarya.head_b.pnp import solve_pnp_nadir
from velarya.head_b.catalog import Correspondence
from velarya.estimator.state import NavState, Phase
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.gate import GrossErrorGate, ConfidenceLevel
from velarya.common.types import PoseFix
dev="cuda" if torch.cuda.is_available() else "cpu"
OUT="/mnt/mars-trn/corpus/rehearse_hirise_terminal.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
GSD=0.25; W=256; STEPS=30; DT=1.0; ALT=120.0; FOCAL=ALT/GSD; PP=(W/2.0,W/2.0); BUDGET=5.0
PRE=5; CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"; GF=128; SF=W/GF; MATCH=8.0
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
def train_fine(n_win=200, iters=900):
    head=FineFuseCraterHead(in_dim=1024,gfine=GF).to(dev); sh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/hirise/*.tar"))
    random.seed(3); random.shuffle(sh); Xs=[];Is=[];Ys=[]
    for s in sh:
        try: t=tarfile.open(s)
        except Exception: continue
        ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
        for m in ns[:8]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
            if a.shape[0]<W or a.std()<12: continue
            i=random.randint(0,a.shape[0]-W); j=random.randint(0,a.shape[1]-W); win=a[i:i+W,j:j+W]
            cr=detect_craters(win, threshold=0.03, max_craters=80)
            if len(cr)<5: continue
            wt=torch.from_numpy(win.astype(np.float32)/255.0)
            Xs.append(feats_t(wt).cpu()); Is.append(wt[None]); Ys.append(torch.from_numpy(heatmap_target(np.array([c.uv for c in cr]),GF,SF,sigma=1.5)))
            if len(Xs)>=n_win: break
        if len(Xs)>=n_win: break
    X=torch.cat(Xs).to(dev); I=torch.stack(Is).to(dev); Y=torch.stack(Ys).to(dev); ntr=len(X)
    opt=torch.optim.Adam(head.parameters(),lr=1e-3); lf=nn.BCEWithLogitsLoss(); head.train()
    for it in range(iters):
        idx=torch.randperm(ntr)[:12]; opt.zero_grad(); lf(head(X[idx],I[idx]),Y[idx]).backward(); opt.step()
    head.eval(); torch.save(head.state_dict(),"/mnt/mars-trn/checkpoints/fine_crater_head_hirise.pt")
    log(f"fine head trained on {ntr} HiRISE windows -> saved"); return head
FINE=train_fine()
@torch.no_grad()
def fine_detect(win_np,size_px,thr=0.35,maxc=100):
    wt=torch.from_numpy(win_np.astype(np.float32)); wt=wt/255.0 if wt.max()>1.5 else wt
    pr=torch.sigmoid(FINE(feats_t(wt),wt[None,None].to(dev)))[0].cpu().numpy()
    return detect_from_heatmap(pr,size_px/GF,threshold=thr,max_craters=maxc)
def appear(w,g):
    h,wd=w.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,wd),indexing="ij")
    w=(w*(1+g.uniform(-0.3,0.3)*xs+g.uniform(-0.3,0.3)*ys)).clamp(0,1)
    w=w.clamp(1e-4,1)**g.uniform(0.8,1.3); w=((w-0.5)*g.uniform(0.9,1.15)+0.5).clamp(0,1)
    return (w+torch.randn_like(w)*0.025).clamp(0,1)
def win(M,cx,cy): return M[cy-W//2:cy+W//2, cx-W//2:cx+W//2]
def pick_map(seed,fine_cat):
    sh=sorted(glob.glob("/mnt/mars-trn/corpus/shards/hirise/*.tar")); random.seed(seed*7+1); random.shuffle(sh)
    for s in sh:
        try: t=tarfile.open(s)
        except Exception: continue
        ns=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(ns)
        for m in ns[:12]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))[0]
            if a.shape[0]<512 or a.std()<16: continue
            cr=detect_craters(a, threshold=0.03, max_craters=80)
            if len(cr)>=15:
                M=torch.from_numpy(a.astype(np.float32)/255.0)
                if fine_cat:
                    uv,sc=fine_detect(a,a.shape[0],thr=0.30,maxc=160)
                    if len(uv)<12: continue
                    cat=uv*GSD
                else: cat=np.array([c.uv for c in cr],float)*GSD
                return M,cat
    return None,None
def run(seed,fine):
    g=np.random.default_rng(seed); M,cat=pick_map(seed,fine)
    if M is None: return None
    x0,y0=150.0,150.0; vx,vy=1.5,1.0; truth=[(x0+vx*k,y0+vy*k) for k in range(STEPS)]
    off=np.array([g.uniform(-40,40),g.uniform(-40,40)])
    mean=np.array([(x0+off[0])*GSD,(y0+off[1])*GSD,ALT,0,0,-3.0]); cov=np.diag([(50*GSD)**2]*2+[9.]+[25,25,4.])
    ekf=PhaseAwareEKF(NavState(mean=mean,cov=cov,phase=Phase.TERMINAL if hasattr(Phase,"TERMINAL") else Phase.POWERED)); gate=GrossErrorGate()
    errs=[]; nB=nboth=nhigh=0; inl=[]; gross=set(range(4,STEPS,7)); gc=0
    for k in range(STEPS):
        ekf.predict(DT); pred=ekf.state; cx,cy=truth[k]
        live=appear(win(M,int(round(cx)),int(round(cy))).clone(),g)
        px=int(np.clip(round(pred.position[0]/GSD),W//2+1,M.shape[1]-W//2-1)); py=int(np.clip(round(pred.position[1]/GSD),W//2+1,M.shape[0]-W//2-1))
        fixes=[]; ref=win(M,px,py)
        a=align_coarse_to_fine(live.numpy(),ref.numpy(),live_feat=feats(live),ref_feat=feats(ref),feat_stride_px=W/37.0,gate_px=30.0)
        fa=np.array([px,py])*GSD - a.shift_xy_px*GSD; covA=assemble_pose_cov(px_to_metric_cov(a.cov_px,GSD))
        if k in gross: fa=fa+np.array([40.,-30.]); covA=assemble_pose_cov(np.eye(2)*5.0)
        fixes.append(PoseFix(position_m=np.array([fa[0],fa[1],pred.position[2]]),covariance=covA,frame="f",confidence=0.8,source="A"))
        if fine: uv,sc=fine_detect(live.numpy(),W); det=list(zip(uv,sc))
        else: det=[(c.uv,c.score) for c in detect_craters(live.numpy(),threshold=0.04,max_craters=60)]
        corrs=[]
        for uv,score in det:
            u,v=uv; ew=pred.position[:2]+(np.array([u,v])-np.array(PP))*GSD
            d=np.linalg.norm(cat-ew,axis=1); j=int(np.argmin(d))
            if d[j]<MATCH: corrs.append(Correspondence(image_uv=np.array([u,v],float),world_xy=cat[j],score=float(score)))
        r=solve_pnp_nadir(corrs,focal_px=FOCAL,principal_pt=PP,altitude_m=ALT,inlier_tol_m=2.0) if len(corrs)>=4 else None
        if r is not None and r.n_inliers>=4 and r.reproj_rms_m<6.0:
            covB=assemble_pose_cov(r.cov_xy_m,reg_cov_m2=0.0)
            fixes.append(PoseFix(position_m=np.array([r.position_xy_m[0],r.position_xy_m[1],pred.position[2]]),covariance=covB,frame="f",confidence=float(np.clip(r.n_inliers/10,0,1)),source="B")); nB+=1; inl.append(r.n_inliers)
        dec=gate.evaluate(fixes,pred); srcs={f.source for f in dec.accepted}
        if "A" in srcs and "B" in srcs: nboth+=1
        if dec.confidence==ConfidenceLevel.HIGH: nhigh+=1
        if k in gross and not any(f.source=="A" for f in dec.accepted): gc+=1
        for f in dec.accepted: ekf.update(f)
        ekf.update_altimeter(ALT,1.0); errs.append(np.linalg.norm(ekf.state.position[:2]-np.array([cx*GSD,cy*GSD])))
    return dict(errs=np.array(errs),nB=nB,nboth=nboth,nhigh=nhigh,inl=inl,gross=len(gross),gc=gc,steps=STEPS)
log(f"=== HiRISE TERMINAL A/B {time.strftime('%Y-%m-%d %H:%M')} | {STEPS} steps, GSD {GSD}m, ALT {ALT}m, budget {BUDGET}m ===")
for fine,label in [(False,"LoG both"),(True,"fine-head #1 both")]:
    E=[]; NB=Nboth=Nhigh=Gt=Gc=Ntot=0; INL=[]
    for seed in range(12):
        r=run(seed,fine)
        if r is None: continue
        E.append(r["errs"]); NB+=r["nB"]; Nboth+=r["nboth"]; Nhigh+=r["nhigh"]; Gt+=r["gross"]; Gc+=r["gc"]; Ntot+=r["steps"]; INL+=r["inl"]
    if not len(E): log(f"[{label}] no crater-rich HiRISE maps found"); continue
    E=np.array(E); conv=E[:,6:]
    log(f"[{label:<18}] med {np.median(conv):.2f}m p95 {np.percentile(conv,95):.2f}m within{BUDGET}m {100*np.mean(conv<BUDGET):.0f}% | HeadB fire {100*NB/max(Ntot,1):.0f}% inliers {np.mean(INL) if INL else 0:.1f} | both {100*Nboth/max(Ntot,1):.0f}% HIGH {100*Nhigh/max(Ntot,1):.0f}% | gross {Gc}/{Gt}")
log("DONE")

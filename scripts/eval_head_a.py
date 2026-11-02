#!/usr/bin/env python
"""Head A validation on real CTX with GROUND TRUTH: render-and-compare localization.
Live = map window at TRUE center + descent appearance shift; Ref = map window at PRIOR center (clean).
Head A aligns live->ref to recover the prior error -> corrected position. Error measured in meters
(GSD 5). Compares PIXEL alignment (velarya.head_a.render_compare) vs FM-FEATURE-metric alignment
(descent-FM, CLAY) -> does appearance-robust FM alignment beat raw pixels under the descent domain?"""
import glob, random, tarfile, io, time, os, traceback, numpy as np, torch, torch.nn.functional as F, timm
from velarya.head_a.render_compare import align_translation, _subpixel_peak
dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); random.seed(0)
OUT="/mnt/mars-trn/corpus/eval_head_a_results.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"; PRE=5; GSD=5.0
DESC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
M=int(os.environ.get("M","200")); W=252; PRIOR_PX=float(os.environ.get("PRIOR_PX","40"))
def appear(w,g):  # w (H,W) torch float [0,1] -> descent appearance shift (no geometric warp; GT exact)
    h,wd=w.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,wd),indexing="ij")
    w=(w*(1+g.uniform(-0.4,0.4)*xs+g.uniform(-0.4,0.4)*ys)).clamp(0,1)
    w=w.clamp(1e-4,1)**g.uniform(0.7,1.5); w=((w-0.5)*g.uniform(0.8,1.3)+0.5).clamp(0,1)
    hz,air=g.uniform(0.1,0.4),g.uniform(0.55,0.8); w=w*(1-hz)+air*hz
    s=g.uniform(0.8,1.8); t=w[None,None]; sm=F.interpolate(t,scale_factor=1/s,mode="bilinear",align_corners=False)
    w=F.interpolate(sm,size=(h,wd),mode="bilinear",align_corners=False)[0,0]
    return (w+torch.randn_like(w)*0.03).clamp(0,1)
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
def build_clay():
    m=vitl(); ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    m.load_state_dict({k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")},strict=False); return m.to(dev).eval()
def build_pref(p,pref="t."):
    m=vitl(); ck=torch.load(p,map_location="cpu",weights_only=False)
    m.load_state_dict({k[len(pref):]:v for k,v in ck["model"].items() if k.startswith(pref)},strict=False); return m.to(dev).eval()
@torch.no_grad()
def feats(model,win):  # win (W,W) torch [0,1] -> (Hf,Wf,C) numpy
    x=F.interpolate(win[None,None],size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): f=model.forward_features(x.to(dev))
    p=f[0,PRE:,:].float().cpu().numpy(); n=int(np.sqrt(p.shape[0])); return p.reshape(n,n,-1)
def feat_align(A,B):  # multi-channel ZNCC surface -> subpixel shift (feature px)
    A=A-A.mean((0,1),keepdims=True); B=B-B.mean((0,1),keepdims=True)
    A=A/(np.linalg.norm(A,axis=(0,1),keepdims=True)+1e-8); B=B/(np.linalg.norm(B,axis=(0,1),keepdims=True)+1e-8)
    Fa=np.fft.rfft2(A,axes=(0,1)); Fb=np.fft.rfft2(B,axes=(0,1))
    corr=np.fft.fftshift(np.fft.irfft2(Fa*np.conj(Fb),s=A.shape[:2],axes=(0,1)).sum(-1))
    shift,_,_=_subpixel_peak(corr); return shift  # (dx,dy) feature px
def main():
    shards=sorted(glob.glob("/mnt/mars-trn/corpus/shards/ctx/*.tar")); random.shuffle(shards); tiles=[]
    for s in shards:
        t=tarfile.open(s); npys=[m for m in t.getmembers() if m.name.endswith(".npy")]; random.shuffle(npys)
        for m in npys[:6]:
            a=np.load(io.BytesIO(t.extractfile(m).read()))
            if a[0].std()>12: tiles.append(a[0])
            if len(tiles)>=M: break
        if len(tiles)>=M: break
    M2=len(tiles); log(f"=== HEAD A (render-and-compare) {time.strftime('%Y-%m-%d %H:%M')} | trials={M2} W={W} prior=+-{PRIOR_PX}px GSD={GSD} ===")
    g=np.random.default_rng(7); lo=W//2+4; hi=512-W//2-4
    cases=[]  # (tile, c_t, c_p, live_win, ref_win)
    for x in tiles:
        T=torch.from_numpy(x.astype(np.float32)/255.0)
        cx=int(g.integers(lo,hi)); cy=int(g.integers(lo,hi))
        ex=float(g.uniform(-PRIOR_PX,PRIOR_PX)); ey=float(g.uniform(-PRIOR_PX,PRIOR_PX))
        px=int(np.clip(cx+ex,lo,hi)); py=int(np.clip(cy+ey,lo,hi))
        live=appear(T[cy-W//2:cy+W//2, cx-W//2:cx+W//2].clone(),g)
        ref =T[py-W//2:py+W//2, px-W//2:px+W//2].clone()
        cases.append((np.array([cx,cy]),np.array([px,py]),live,ref))
    def report(name, recover):  # recover(live,ref)->shift(px, image units)
        errs=[]; nofix=[]
        for c_t,c_p,live,ref in cases:
            sh=recover(live,ref)
            corr=c_p - sh  # HeadA convention: corrected = prior - shift
            errs.append(np.linalg.norm(corr-c_t)*GSD); nofix.append(np.linalg.norm(c_p-c_t)*GSD)
        errs=np.array(errs); nofix=np.array(nofix)
        log(f"{name:<20} med={np.median(errs):6.1f}m  <25m={100*np.mean(errs<25):4.0f}%  <50m={100*np.mean(errs<50):4.0f}%  <100m={100*np.mean(errs<100):4.0f}%   (no-fix med={np.median(nofix):.0f}m)")
    # pixel alignment (real Head A code)
    report("pixel-ZNCC", lambda live,ref: align_translation(live.numpy(), ref.numpy()).shift_xy_px)
    # feature alignment
    for nm,fn in [("descent-FM-feat",lambda:build_pref(DESC)),("CLAY-feat",build_clay)]:
        mdl=fn(); scale=W/ feats(mdl, cases[0][2]).shape[0]
        report(nm, lambda live,ref,mdl=mdl,scale=scale: feat_align(feats(mdl,live),feats(mdl,ref))*scale)
        del mdl; torch.cuda.empty_cache()
    # Head A v2: coarse-to-fine = FM-feature lock (robust) GATES pixel-ZNCC refine (precise)
    mdl=build_clay(); scale=W/feats(mdl,cases[0][2]).shape[0]
    def c2f(live,ref,mdl=mdl,scale=scale,R=30.0):
        sc=feat_align(feats(mdl,live),feats(mdl,ref))*scale
        sp=align_translation(live.numpy(),ref.numpy()).shift_xy_px
        return sp if float(np.linalg.norm(sp-sc))<R else sc
    report("coarse2fine(CLAYlock+px)", c2f); del mdl; torch.cuda.empty_cache()
    log("DONE")
if __name__=="__main__":
    try: main()
    except Exception: log("ERROR:\n"+traceback.format_exc())

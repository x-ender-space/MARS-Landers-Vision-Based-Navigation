#!/usr/bin/env python
"""Full-DINOv2-core adaptation of CLAY on Mars CTX: CLS-head DINO + KoLeo + multi-crop + strong aug.
Warm-starts student+teacher from CLAY (so it STARTS at CLAY quality) and must HOLD >= CLAY on
eval_fm_hard.py while adapting. iBOT is a later stage. Memory-safe co-tenant; resumable."""
import os, math, time, torch, torch.nn as nn, torch.nn.functional as F, timm, numpy as np
from velarya.fm.data import webdataset_batches
R="/mnt/mars-trn"; SHARDS=f"{R}/corpus/shards/ctx/*.tar"
CKPT=f"{R}/checkpoints/fm_clay_vitl_dinov2.pt"; LOG=f"{R}/corpus/pretrain_dinov2.log"
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"; PRE=5  # cls + 4 reg ; CLS index 0
NG=int(os.environ.get("NG","2")); NL=int(os.environ.get("NL","4"))  # global / local crop counts
GSZ=int(os.environ.get("GSZ","518")); LSZ=int(os.environ.get("LSZ","224"))
def log(m):
    s=f"{time.strftime('%H:%M:%S')} {m}"; print(s,flush=True); open(LOG,"a").write(s+"\n")
def mem_avail_gb():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"): return int(ln.split()[1])/1024/1024
    except Exception: pass
    return 999.0
def clay_vitl():
    m=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,
                        num_classes=0,dynamic_img_size=True)  # dynamic -> local crops at LSZ work
    ck=torch.load(CLAY,map_location="cpu",weights_only=False)
    t={k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")}
    m.load_state_dict(t,strict=False); return m
class Head(nn.Module):
    def __init__(self,d=1024,h=512,b=256,K=16384):
        super().__init__(); self.mlp=nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,h),nn.GELU(),nn.Linear(h,b))
        self.last=nn.utils.weight_norm(nn.Linear(b,K,bias=False)); self.last.weight_g.data.fill_(1); self.last.weight_g.requires_grad=False
    def forward(self,x): return self.last(F.normalize(self.mlp(x),dim=-1))
def koleo(z,eps=1e-8):  # differential-entropy spread (anti-collapse), z (n,D)
    z=F.normalize(z,dim=-1); sim=z@z.T; n=z.shape[0]
    sim.view(-1)[::n+1]=-2.0
    nn_=sim.max(1).values; d2=(2.0-2.0*nn_).clamp_min(eps)
    return -0.5*torch.log(d2).mean()
class DINOv2(nn.Module):
    def __init__(self,K=16384,tt=0.04,ts=0.1,cm=0.9,kw=0.1):
        super().__init__(); self.s=clay_vitl(); self.t=clay_vitl(); self.hs=Head(K=K); self.ht=Head(K=K)
        try: self.s.set_grad_checkpointing(True)
        except Exception as e: log(f"grad_ckpt off: {e}")
        self.tt=tt; self.ts=ts; self.cm=cm; self.kw=kw
        for p in list(self.t.parameters())+list(self.ht.parameters()): p.requires_grad_(False)
        self._sync(0.0); self.register_buffer("center",torch.zeros(1,K))
    @torch.no_grad()
    def _sync(self,m):
        for ts,ss in ((self.t,self.s),(self.ht,self.hs)):
            for tp,sp in zip(ts.parameters(),ss.parameters()): tp.mul_(m).add_(sp.detach(),alpha=1-m)
    @torch.no_grad()
    def update_teacher(self,m=0.996): self._sync(m)
    def cls(self,model,x): return model.forward_features(x)[:,0]  # CLS token
    def forward(self,globs,locs):
        B=globs.shape[0]//NG
        sg=self.cls(self.s,globs); sl=self.cls(self.s,locs)            # (NG*B,D),(NL*B,D)
        s_g=self.hs(sg); s_l=self.hs(sl)                               # proto logits
        with torch.no_grad():
            tg=self.ht(self.cls(self.t,globs))                        # (NG*B,K)
            tsoft=F.softmax((tg-self.center)/self.tt,dim=-1)          # sharpened targets
        s_crops=[s_g[i*B:(i+1)*B] for i in range(NG)]+[s_l[i*B:(i+1)*B] for i in range(NL)]
        t_crops=[tsoft[i*B:(i+1)*B] for i in range(NG)]
        loss=0.0; n=0
        for ti in range(NG):
            for si,sc in enumerate(s_crops):
                if si==ti: continue                                    # skip same global-view pair
                loss=loss-(t_crops[ti]*F.log_softmax(sc/self.ts,dim=-1)).sum(-1).mean(); n+=1
        loss=loss/max(n,1)
        loss=loss+self.kw*0.5*(koleo(sg[:B])+koleo(sg[B:2*B]))         # KoLeo on the 2 global student views
        with torch.no_grad(): self.center.mul_(self.cm).add_(tg.mean(0,keepdim=True),alpha=1-self.cm)
        return loss
# ---- augmentations: strong, per-crop; input x (B,1,512,512) uint8 ----
def _blur(t,g):  # cheap gaussian-ish via down/up
    if g.random()<0.5: return t
    f=g.uniform(1.3,2.5); s=F.interpolate(t,scale_factor=1.0/f,mode="bilinear",align_corners=False)
    return F.interpolate(s,size=t.shape[-2:],mode="bilinear",align_corners=False)
def _photo(t,g):
    b=t.shape[0]
    t=t.clamp(1e-4,1)**torch.tensor(g.uniform(0.6,1.6,(b,1,1,1)),dtype=t.dtype)
    t=(t-0.5)*torch.tensor(g.uniform(0.7,1.4,(b,1,1,1)),dtype=t.dtype)+0.5
    t=t*torch.tensor(g.uniform(0.7,1.3,(b,1,1,1)),dtype=t.dtype)
    return (t+torch.randn_like(t)*float(g.uniform(0.0,0.05))).clamp(0,1)
def crop(xf,g,scale_lo,scale_hi,out):  # xf (B,1,512,512) float; random-resized-crop -> (B,3,out,out)
    B,_,H,W=xf.shape; s=g.uniform(scale_lo,scale_hi); ch=int(H*math.sqrt(s)); cw=ch
    i=int(g.integers(0,H-ch+1)); j=int(g.integers(0,W-cw+1)); c=xf[:,:,i:i+ch,j:j+cw]
    c=F.interpolate(c,size=out,mode="bilinear",align_corners=False)
    if g.random()<0.5: c=torch.flip(c,[-1])
    if g.random()<0.5: c=torch.flip(c,[-2])
    k=int(g.integers(0,4)); 
    if k: c=torch.rot90(c,k,[-2,-1])
    c=_photo(_blur(c,g),g)
    return c.repeat(1,3,1,1)
def make_views(x,g):
    xf=x.float()/255.0
    globs=torch.cat([crop(xf,g,0.4,1.0,GSZ) for _ in range(NG)],0)
    locs =torch.cat([crop(xf,g,0.05,0.4,LSZ) for _ in range(NL)],0)
    return globs,locs
def save(m,opt,step):
    t=CKPT+".tmp"; torch.save({"model":m.state_dict(),"opt":opt.state_dict(),"step":step},t); os.rename(t,CKPT)
def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS","4")))
    min_start=float(os.environ.get("MIN_MEM_GB","35")); min_yield=float(os.environ.get("YIELD_MEM_GB","8"))
    if mem_avail_gb()<min_start: log(f"REFUSE START: {mem_avail_gb():.0f}GB<{min_start}"); return
    dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(1234)
    m=DINOv2().to(dev); lr=float(os.environ.get("LR","4e-5")); warmup=int(os.environ.get("WARMUP","500"))
    max_steps=int(os.environ.get("MAX_STEPS","1500")); bs=int(os.environ.get("BATCH","14")); freeze_last=1000
    ckpt_every=int(os.environ.get("CKPT_EVERY","250"))
    ps=[p for p in m.s.parameters() if p.requires_grad]+[p for p in m.hs.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(ps,lr=lr,weight_decay=0.04,betas=(0.9,0.95)); step=0
    if os.path.exists(CKPT):
        c=torch.load(CKPT,map_location=dev); m.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step=c["step"]; log(f"RESUMED @ {step}")
    else: log(f"START DINOv2-core NG={NG} NL={NL} G={GSZ} L={LSZ} bs={bs}")
    def lra(s): return lr*s/warmup if s<warmup else lr*0.5*(1+math.cos(math.pi*min((s-warmup)/max(1,max_steps-warmup),1)))
    m.train(); m.t.eval(); m.ht.eval(); log(f"dev={dev} steps={max_steps} lr={lr} mem={mem_avail_gb():.0f}GB")
    while step<max_steps:
        for b in webdataset_batches(SHARDS,batch_size=bs,steps=None,seed=1234+step):
            for gp in opt.param_groups: gp["lr"]=lra(step)
            g=np.random.default_rng(1234+step); globs,locs=make_views(b.x,g); globs,locs=globs.to(dev),locs.to(dev)
            opt.zero_grad()
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): loss=m(globs,locs)
            loss.backward()
            if step<freeze_last:
                for p in m.hs.last.parameters(): p.grad=None
            torch.nn.utils.clip_grad_norm_(ps,3.0); opt.step(); m.update_teacher(0.996); step+=1
            if step%25==0: log(f"step {step}/{max_steps} loss {float(loss.detach()):.4f} lr {lra(step):.2e}")
            if step%ckpt_every==0: save(m,opt,step)
            if step%100==0 and mem_avail_gb()<min_yield:
                save(m,opt,step); log(f"YIELD mem {mem_avail_gb():.0f}GB<{min_yield} @ {step}"); return
            if step>=max_steps: break
    save(m,opt,step); log(f"DONE @ {step}")
if __name__=="__main__": main()

#!/usr/bin/env python
"""DINOv2+iBOT adaptation of CLAY on Mars CTX WITH DESCENT-DOMAIN AUGMENTATION.
Same recipe as pretrain_clay_dinov2_ibot.py but crop() adds oblique-perspective warp + illumination
gradient + haze, so the FM learns descent->orbital invariance (the cross-modal gap). Early-stop ~1500."""
import os, math, time, torch, torch.nn as nn, torch.nn.functional as F, timm, numpy as np
import torch.utils.checkpoint as cp
from velarya.fm.data import webdataset_batches
R="/mnt/mars-trn"; SHARDS=f"{R}/corpus/shards/hirise/*.tar"
CKPT=f"{R}/checkpoints/fm_mars_hirise_tier.pt"; LOG=f"{R}/corpus/pretrain_hirise_tier.log"
CLAY="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"  # warm-start from the CTX descent-FM; PRE=5
PRE=5
NG=int(os.environ.get("NG","2")); NL=int(os.environ.get("NL","4"))
GSZ=int(os.environ.get("GSZ","518")); LSZ=int(os.environ.get("LSZ","224"))
MASK_R=float(os.environ.get("MASK_R","0.3")); IBOT_W=float(os.environ.get("IBOT_W","1.0"))
def log(m):
    s=f"{time.strftime('%H:%M:%S')} {m}"; print(s,flush=True); open(LOG,"a").write(s+"\n")
def mem_avail_gb():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"): return int(ln.split()[1])/1024/1024
    except Exception: pass
    return 999.0
def clay_vitl():
    m=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0,dynamic_img_size=True)
    ck=torch.load(CLAY,map_location="cpu")
    m.load_state_dict({k[2:]:v for k,v in ck["model"].items() if k.startswith("t.")},strict=False); return m
class Head(nn.Module):
    def __init__(self,d=1024,h=512,b=256,K=8192):
        super().__init__(); self.mlp=nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,h),nn.GELU(),nn.Linear(h,b))
        self.last=nn.utils.weight_norm(nn.Linear(b,K,bias=False)); self.last.weight_g.data.fill_(1); self.last.weight_g.requires_grad=False
    def forward(self,x): return self.last(F.normalize(self.mlp(x),dim=-1))
def koleo(z,eps=1e-8):
    z=F.normalize(z,dim=-1); sim=z@z.T; n=z.shape[0]; sim.view(-1)[::n+1]=-2.0
    return -0.5*torch.log((2.0-2.0*sim.max(1).values).clamp_min(eps)).mean()
def enc_tokens(model,x,mask=None,mask_tok=None,ckpt=False):
    pe=model.patch_embed(x); B,H,W,D=pe.shape
    if mask is not None:
        pe=pe.reshape(B,H*W,D); pe=torch.where(mask.unsqueeze(-1),mask_tok.to(pe.dtype),pe); pe=pe.reshape(B,H,W,D)
    y=model._pos_embed(pe); y=getattr(model,"patch_drop",nn.Identity())(y); y=getattr(model,"norm_pre",nn.Identity())(y)
    y=cp.checkpoint_sequential(model.blocks,4,y,use_reentrant=False) if (ckpt and model.training) else model.blocks(y)
    return model.norm(y)
class DINOv2(nn.Module):
    def __init__(self,K=16384,Ki=8192,tt=0.04,ts=0.1,cm=0.9,kw=0.1):
        super().__init__(); self.s=clay_vitl(); self.t=clay_vitl()
        self.hs=Head(K=K); self.ht=Head(K=K); self.hs_i=Head(K=Ki); self.ht_i=Head(K=Ki)
        self.mask_tok=nn.Parameter(torch.zeros(1,1024)); nn.init.normal_(self.mask_tok,std=0.02)
        self.tt=tt; self.ts=ts; self.cm=cm; self.kw=kw
        for p in list(self.t.parameters())+list(self.ht.parameters())+list(self.ht_i.parameters()): p.requires_grad_(False)
        try: self.s.set_grad_checkpointing(True)
        except Exception: pass
        self._sync(0.0); self.register_buffer("center",torch.zeros(1,K)); self.register_buffer("center_i",torch.zeros(1,Ki))
    @torch.no_grad()
    def _sync(self,m):
        for ts,ss in ((self.t,self.s),(self.ht,self.hs),(self.ht_i,self.hs_i)):
            for tp,sp in zip(ts.parameters(),ss.parameters()): tp.mul_(m).add_(sp.detach(),alpha=1-m)
    @torch.no_grad()
    def update_teacher(self,m=0.996): self._sync(m)
    def forward(self,globs,locs):
        B=globs.shape[0]//NG; P=(GSZ//14)**2
        mask=(torch.rand(globs.shape[0],P,device=globs.device)<MASK_R)
        for r in range(mask.shape[0]):
            if mask[r].sum()==0: mask[r,0]=True
            if mask[r].all(): mask[r,0]=False
        yg=enc_tokens(self.s,globs,mask=mask,mask_tok=self.mask_tok,ckpt=True); sg=yg[:,0]; sg_p=yg[:,PRE:]
        yl=enc_tokens(self.s,locs,ckpt=True); sl=yl[:,0]
        s_g=self.hs(sg); s_l=self.hs(sl)
        with torch.no_grad():
            ytg=enc_tokens(self.t,globs); tg=self.ht(ytg[:,0]); tsoft=F.softmax((tg-self.center)/self.tt,dim=-1)
            tg_p=self.ht_i(ytg[:,PRE:]); tip=F.softmax((tg_p-self.center_i)/self.tt,dim=-1)
        s_crops=[s_g[i*B:(i+1)*B] for i in range(NG)]+[s_l[i*B:(i+1)*B] for i in range(NL)]
        t_crops=[tsoft[i*B:(i+1)*B] for i in range(NG)]
        dino=0.0; n=0
        for ti in range(NG):
            for si,sc in enumerate(s_crops):
                if si==ti: continue
                dino=dino-(t_crops[ti]*F.log_softmax(sc/self.ts,dim=-1)).sum(-1).mean(); n+=1
        dino=dino/max(n,1)
        si_p=self.hs_i(sg_p); ibot=-(tip[mask]*F.log_softmax(si_p[mask]/self.ts,dim=-1)).sum(-1).mean()
        kl=self.kw*0.5*(koleo(sg[:B])+koleo(sg[B:2*B]))
        with torch.no_grad():
            self.center.mul_(self.cm).add_(tg.mean(0,keepdim=True),alpha=1-self.cm)
            self.center_i.mul_(self.cm).add_(tg_p.reshape(-1,tg_p.shape[-1]).mean(0,keepdim=True),alpha=1-self.cm)
        return dino+IBOT_W*ibot+kl, dino.detach(), ibot.detach()
def _blur(t,g):
    if g.random()<0.5: return t
    f=g.uniform(1.3,2.5); s=F.interpolate(t,scale_factor=1.0/f,mode="bilinear",align_corners=False)
    return F.interpolate(s,size=t.shape[-2:],mode="bilinear",align_corners=False)
def _photo(t,g):
    b=t.shape[0]
    t=t.clamp(1e-4,1)**torch.tensor(g.uniform(0.6,1.6,(b,1,1,1)),dtype=t.dtype)
    t=(t-0.5)*torch.tensor(g.uniform(0.7,1.4,(b,1,1,1)),dtype=t.dtype)+0.5
    t=t*torch.tensor(g.uniform(0.7,1.3,(b,1,1,1)),dtype=t.dtype)
    return (t+torch.randn_like(t)*float(g.uniform(0.0,0.05))).clamp(0,1)
def _warp(t,g):  # batched oblique perspective + affine
    B,_,h,w=t.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing="ij")
    px,py=g.uniform(-0.25,0.25),g.uniform(-0.25,0.25); den=(1+px*xs+py*ys).clamp(min=0.4); xs2,ys2=xs/den,ys/den
    a=g.uniform(-0.35,0.35); ca,sa=math.cos(a),math.sin(a); sh=g.uniform(-0.15,0.15); scx,scy=g.uniform(0.9,1.2),g.uniform(0.9,1.2)
    grid=torch.stack([scx*(ca*xs2-sa*ys2)+sh*ys2,scy*(sa*xs2+ca*ys2)],-1).unsqueeze(0).expand(B,-1,-1,-1)
    return F.grid_sample(t,grid,mode="bilinear",padding_mode="reflection",align_corners=False)
def crop(xf,g,lo,hi,out):
    B,_,H,W=xf.shape; s=g.uniform(lo,hi); ch=int(H*math.sqrt(s)); cw=ch
    i=int(g.integers(0,H-ch+1)); j=int(g.integers(0,W-cw+1)); c=xf[:,:,i:i+ch,j:j+cw]
    c=F.interpolate(c,size=out,mode="bilinear",align_corners=False)
    if g.random()<0.7: c=_warp(c,g)                                  # DESCENT: oblique viewpoint
    if g.random()<0.5: c=torch.flip(c,[-1])
    if g.random()<0.5: c=torch.flip(c,[-2])
    k=int(g.integers(0,4))
    if k: c=torch.rot90(c,k,[-2,-1])
    if g.random()<0.7:                                               # DESCENT: illumination gradient
        _,_,h,w=c.shape; ys,xs=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing="ij")
        c=(c*(1+g.uniform(-0.45,0.45)*xs+g.uniform(-0.45,0.45)*ys)).clamp(0,1)
    c=_photo(c,g)
    if g.random()<0.5:                                              # DESCENT: atmospheric haze
        hz,air=g.uniform(0.1,0.4),g.uniform(0.55,0.8); c=c*(1-hz)+air*hz
    c=_blur(c,g)
    return c.repeat(1,3,1,1)
def make_views(x,g):
    xf=x.float()/255.0
    return (torch.cat([crop(xf,g,0.4,1.0,GSZ) for _ in range(NG)],0),
            torch.cat([crop(xf,g,0.05,0.4,LSZ) for _ in range(NL)],0))
def save(m,opt,step):
    t=CKPT+".tmp"; torch.save({"model":m.state_dict(),"opt":opt.state_dict(),"step":step},t); os.rename(t,CKPT)
def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS","4")))
    ms=float(os.environ.get("MIN_MEM_GB","30")); my=float(os.environ.get("YIELD_MEM_GB","8"))
    if mem_avail_gb()<ms: log(f"REFUSE START {mem_avail_gb():.0f}<{ms}"); return
    dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(1234)
    m=DINOv2().to(dev); lr=float(os.environ.get("LR","4e-5")); warmup=int(os.environ.get("WARMUP","500"))
    max_steps=int(os.environ.get("MAX_STEPS","1500")); bs=int(os.environ.get("BATCH","14")); freeze_last=1000
    ce=int(os.environ.get("CKPT_EVERY","250")); snap=int(os.environ.get("SNAP_EVERY","500"))
    ps=[p for p in m.s.parameters() if p.requires_grad]+[p for p in m.hs.parameters() if p.requires_grad] \
       +[p for p in m.hs_i.parameters() if p.requires_grad]+[m.mask_tok]
    opt=torch.optim.AdamW(ps,lr=lr,weight_decay=0.04,betas=(0.9,0.95)); step=0
    if os.path.exists(CKPT):
        c=torch.load(CKPT,map_location=dev); m.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step=c["step"]; log(f"RESUMED @ {step}")
    else: log(f"START DINOv2+iBOT+DESCENT-AUG NG={NG} NL={NL} bs={bs}")
    def lra(s): return lr*s/warmup if s<warmup else lr*0.5*(1+math.cos(math.pi*min((s-warmup)/max(1,max_steps-warmup),1)))
    m.train(); m.t.eval(); m.ht.eval(); m.ht_i.eval(); log(f"dev={dev} steps={max_steps} lr={lr} mem={mem_avail_gb():.0f}GB")
    while step<max_steps:
        for b in webdataset_batches(SHARDS,batch_size=bs,steps=None,seed=1234+step):
            for gp in opt.param_groups: gp["lr"]=lra(step)
            g=np.random.default_rng(1234+step); globs,locs=make_views(b.x,g); globs,locs=globs.to(dev),locs.to(dev)
            opt.zero_grad()
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): loss,dl,il=m(globs,locs)
            loss.backward()
            if step<freeze_last:
                for p in m.hs.last.parameters(): p.grad=None
                for p in m.hs_i.last.parameters(): p.grad=None
            torch.nn.utils.clip_grad_norm_(ps,3.0); opt.step(); m.update_teacher(0.996); step+=1
            if step%25==0: log(f"step {step}/{max_steps} loss {float(loss.detach()):.3f} dino {float(dl):.3f} ibot {float(il):.3f} lr {lra(step):.2e}")
            if step%ce==0: save(m,opt,step)
            if step%snap==0:
                import shutil; shutil.copy(CKPT, CKPT.replace(".pt",f"_s{step}.pt")); log(f"snapshot s{step}")
            if step%100==0 and mem_avail_gb()<my: save(m,opt,step); log(f"YIELD {mem_avail_gb():.0f}<{my} @ {step}"); return
            if step>=max_steps: break
    save(m,opt,step); log(f"DONE @ {step}")
if __name__=="__main__": main()

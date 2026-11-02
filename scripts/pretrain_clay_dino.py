#!/usr/bin/env python
"""CLAY-warm-started DINO self-distillation on Mars CTX: adapt to Mars while PRESERVING retrieval.
Gentle LR + EMA teacher(from CLAY) + centering/sharpening. Resumable, outage-safe.
Polite co-tenant: gradient checkpointing, small batch, startup+runtime memory guards, nice/idle IO."""
import os, math, time, torch, torch.nn as nn, torch.nn.functional as F, timm, numpy as np
from velarya.fm.data import webdataset_batches
R="/mnt/mars-trn"; SHARDS=f"{R}/corpus/shards/ctx/*.tar"
CKPT=f"{R}/checkpoints/fm_clay_vitl_dino.pt"; LOG=f"{R}/corpus/pretrain_dino.log"
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"; PRE=5
def log(m):
    s=f"{time.strftime('%H:%M:%S')} {m}"; print(s,flush=True); open(LOG,"a").write(s+"\n")
def mem_avail_gb():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"): return int(ln.split()[1])/1024/1024
    except Exception: pass
    return 999.0
def clay_vitl():
    m=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0)
    ck=torch.load(CLAY,map_location="cpu",weights_only=False); t={k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")}
    m.load_state_dict(t,strict=False); return m
class Head(nn.Module):
    def __init__(self,d=1024,h=512,b=256,K=8192):
        super().__init__(); self.mlp=nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,b))
        self.last=nn.utils.weight_norm(nn.Linear(b,K,bias=False)); self.last.weight_g.data.fill_(1); self.last.weight_g.requires_grad=False
    def forward(self,x): return self.last(F.normalize(self.mlp(x),dim=-1))
class ClayDINO(nn.Module):
    def __init__(self,K=8192,tt=0.04,ts=0.1,cm=0.9):
        super().__init__(); self.s=clay_vitl(); self.t=clay_vitl(); self.hs=Head(K=K); self.ht=Head(K=K)
        try: self.s.set_grad_checkpointing(True)  # cut student backward-graph memory (the hog)
        except Exception as e: log(f"grad_ckpt unavailable: {e}")
        self.tt=tt; self.ts=ts; self.cm=cm
        for p in list(self.t.parameters())+list(self.ht.parameters()): p.requires_grad_(False)
        self._sync(0.0); self.register_buffer("center",torch.zeros(1,K))
    @torch.no_grad()
    def _sync(self,m):
        for ts,ss in ((self.t,self.s),(self.ht,self.hs)):
            for tp,sp in zip(ts.parameters(),ss.parameters()): tp.mul_(m).add_(sp.detach(),alpha=1-m)
    @torch.no_grad()
    def update_teacher(self,m=0.996): self._sync(m)
    def emb(self,model,x): return model.forward_features(x)[:,PRE:,:].mean(1)  # pooled patch tokens (matches eval)
    def _ce(self,s,t):
        tt=F.softmax((t-self.center)/self.tt,dim=-1).detach(); return -(tt*F.log_softmax(s/self.ts,dim=-1)).sum(-1).mean()
    def forward(self,v1,v2):
        s1=self.hs(self.emb(self.s,v1)); s2=self.hs(self.emb(self.s,v2))
        with torch.no_grad(): t1=self.ht(self.emb(self.t,v1)); t2=self.ht(self.emb(self.t,v2))
        loss=0.5*(self._ce(s1,t2)+self._ce(s2,t1))
        with torch.no_grad(): self.center.mul_(self.cm).add_(torch.cat([t1,t2]).mean(0,keepdim=True),alpha=1-self.cm)
        return loss
def views(x):  # x (B,1,512,512) uint8 -> two augmented global 3x518 views
    def one(t):
        b=t.shape[0]
        if torch.rand(1).item()<0.5: t=torch.flip(t,[-1])
        if torch.rand(1).item()<0.5: t=torch.flip(t,[-2])
        t=t*(0.8+0.4*torch.rand(b,1,1,1)) + torch.randn_like(t)*0.02
        t=F.interpolate(t.clamp(0,1),size=518,mode="bilinear",align_corners=False)
        return t.repeat(1,3,1,1)
    xf=x.float()/255.0; return one(xf), one(xf)
def save(m,opt,step):
    t=CKPT+".tmp"; torch.save({"model":m.state_dict(),"opt":opt.state_dict(),"step":step},t); os.rename(t,CKPT)
def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS","4")))
    min_start=float(os.environ.get("MIN_MEM_GB","35")); min_yield=float(os.environ.get("YIELD_MEM_GB","8"))
    if mem_avail_gb()<min_start:
        log(f"REFUSE START: only {mem_avail_gb():.0f}GB avail < {min_start}GB — box busy, not saturating it"); return
    dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(1234)
    m=ClayDINO().to(dev); lr=float(os.environ.get("LR","5e-5")); warmup=int(os.environ.get("WARMUP","2000"))
    max_steps=int(os.environ.get("MAX_STEPS","40000")); bs=int(os.environ.get("BATCH","12")); freeze_last=1500
    ckpt_every=int(os.environ.get("CKPT_EVERY","500"))
    ps=[p for p in m.s.parameters() if p.requires_grad]+[p for p in m.hs.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(ps,lr=lr,weight_decay=0.04,betas=(0.9,0.95)); step=0
    if os.path.exists(CKPT):
        c=torch.load(CKPT,map_location=dev); m.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step=c["step"]; log(f"RESUMED @ {step}")
    else: log("START CLAY-ViT-L DINO (grad-ckpt, batch %d)"%bs)
    def lra(s): return lr*s/warmup if s<warmup else lr*0.5*(1+math.cos(math.pi*min((s-warmup)/max(1,max_steps-warmup),1)))
    m.train(); m.t.eval(); m.ht.eval(); log(f"dev={dev} steps={max_steps} bs={bs} lr={lr} mem={mem_avail_gb():.0f}GB")
    while step<max_steps:
        for b in webdataset_batches(SHARDS,batch_size=bs,steps=None,seed=1234+step):
            for g in opt.param_groups: g["lr"]=lra(step)
            v1,v2=views(b.x); v1,v2=v1.to(dev),v2.to(dev); opt.zero_grad()
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): loss=m(v1,v2)
            loss.backward()
            if step<freeze_last:
                for p in m.hs.last.parameters(): p.grad=None
            torch.nn.utils.clip_grad_norm_(ps,3.0); opt.step(); m.update_teacher(0.996); step+=1
            if step%25==0: log(f"step {step}/{max_steps} loss {float(loss.detach()):.4f} lr {lra(step):.2e}")
            if step%ckpt_every==0: save(m,opt,step)
            if step%200==0 and mem_avail_gb()<min_yield:
                save(m,opt,step); log(f"YIELD: mem {mem_avail_gb():.0f}GB<{min_yield}GB — checkpointed @ {step}, exiting to protect co-tenants"); return
            if step>=max_steps: break
    save(m,opt,step); log(f"DONE @ {step}")
if __name__=="__main__": main()

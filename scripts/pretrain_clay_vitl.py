#!/usr/bin/env python
"""CLAY-warm-started ViT-L MAE continue-pretrain on Mars CTX (timm encoder + MAE decoder)."""
import os, math, time, torch, torch.nn as nn, torch.nn.functional as F, timm
from velarya.fm.data import webdataset_batches
R="/mnt/mars-trn"; SHARDS=f"{R}/corpus/shards/ctx/*.tar"
CKPT=f"{R}/checkpoints/fm_clay_vitl_mae.pt"; LOG=f"{R}/corpus/pretrain_clay.log"
CLAY="/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
def log(m):
    s=f"{time.strftime('%H:%M:%S')} {m}"; print(s,flush=True); open(LOG,"a").write(s+"\n")
class ClayMAE(nn.Module):
    def __init__(self, mask_ratio=0.75, dd=512, ddep=8):
        super().__init__()
        self.enc=timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=518,in_chans=3,num_classes=0)
        ck=torch.load(CLAY,map_location="cpu",weights_only=False)
        t={k[14:]:v for k,v in ck["state_dict"].items() if k.startswith("model.teacher.")}
        miss,unexp=self.enc.load_state_dict(t,strict=False); log(f"CLAY load: miss={len(miss)} unexp={len(unexp)}")
        self.dim=self.enc.embed_dim; self.mr=mask_ratio; self.p=14
        self.N=self.enc.patch_embed.num_patches; self.pre=1+self.enc.num_reg_tokens
        self.to_dec=nn.Linear(self.dim,dd); self.mask=nn.Parameter(torch.zeros(1,1,dd)); nn.init.normal_(self.mask,std=.02)
        self.dpos=nn.Parameter(torch.zeros(1,self.N,dd)); nn.init.normal_(self.dpos,std=.02)
        self.dec=nn.TransformerEncoder(nn.TransformerEncoderLayer(dd,8,dd*2,batch_first=True),ddep)
        self.recon=nn.Linear(dd,self.p*self.p*3)
    def forward(self,img):
        B=img.shape[0]; x=self.enc.patch_embed(img)+self.enc.pos_embed
        keep=int(self.N*(1-self.mr)); idx=torch.rand(B,self.N,device=x.device).argsort(1); ke,ma=idx[:,:keep],idx[:,keep:]
        vis=torch.gather(x,1,ke[...,None].expand(-1,-1,self.dim))
        pre=torch.cat([self.enc.cls_token.expand(B,-1,-1),self.enc.reg_token.expand(B,-1,-1)],1)
        h=self.enc.norm(self.enc.blocks(torch.cat([pre,vis],1)))
        ev=self.to_dec(h[:,self.pre:,:]); full=self.mask.to(ev.dtype).expand(B,self.N,-1).clone()
        full.scatter_(1,ke[...,None].expand(-1,-1,ev.shape[-1]),ev); full=full+self.dpos
        pred=self.recon(self.dec(full))
        ph=img.shape[2]//self.p; tgt=img.reshape(B,3,ph,self.p,ph,self.p).permute(0,2,4,1,3,5).reshape(B,ph*ph,3*self.p*self.p)
        tgt=(tgt-tgt.mean(-1,keepdim=True))/(tgt.std(-1,keepdim=True)+1e-6)
        m=torch.zeros(B,self.N,device=img.device,dtype=torch.bool); m.scatter_(1,ma,True)
        return (((pred-tgt)**2).mean(-1)*m).sum()/m.sum().clamp(min=1)
def prep(x): return F.interpolate((x.float()/255.0),size=518,mode="bilinear",align_corners=False).repeat(1,3,1,1)
def main():
    dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(1234)
    m=ClayMAE().to(dev); lr=float(os.environ.get("LR","1e-4")); warmup=1000
    max_steps=int(os.environ.get("MAX_STEPS","80000")); bs=int(os.environ.get("BATCH","16"))
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.05,betas=(0.9,0.95)); step=0
    if os.path.exists(CKPT):
        c=torch.load(CKPT,map_location=dev); m.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step=c["step"]; log(f"RESUMED @ {step}")
    else: log("START CLAY-ViT-L MAE")
    def lra(s): return lr*s/warmup if s<warmup else lr*0.5*(1+math.cos(math.pi*min((s-warmup)/max(1,max_steps-warmup),1)))
    m.train(); log(f"dev={dev} steps={max_steps} bs={bs}")
    while step<max_steps:
        for b in webdataset_batches(SHARDS,batch_size=bs,steps=None,seed=1234+step):
            for g in opt.param_groups: g["lr"]=lra(step)
            img=prep(b.x).to(dev); opt.zero_grad()
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")): loss=m(img)
            loss.backward(); opt.step(); step+=1
            if step%25==0: log(f"step {step}/{max_steps} loss {float(loss.detach()):.4f} lr {lra(step):.2e}")
            if step%1000==0:
                t=CKPT+".tmp"; torch.save({"model":m.state_dict(),"opt":opt.state_dict(),"step":step},t); os.rename(t,CKPT)
            if step>=max_steps: break
    log(f"DONE @ {step}")
if __name__=="__main__": main()

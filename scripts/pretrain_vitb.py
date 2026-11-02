#!/usr/bin/env python
"""Resumable ViT-B MAE pretrain (proper decoder + LR warmup/cosine), bf16, outage-safe."""
import os, math, time, torch
from velarya.fm.mae import MarsMAE
from velarya.fm.aux_heads import AuxHeads
from velarya.fm.backbone import FMConfig
from velarya.fm.data import webdataset_batches
R="/mnt/mars-trn"; SHARDS=f"{R}/corpus/shards/ctx/*.tar"
CKPT=f"{R}/checkpoints/fm_vitb_mae.pt"; LOG=f"{R}/corpus/pretrain_vitb.log"
def log(m):
    s=f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"; print(s,flush=True); open(LOG,"a").write(s+"\n")
def save(mae,aux,opt,step):
    os.makedirs(os.path.dirname(CKPT),exist_ok=True); t=CKPT+".tmp"
    torch.save({"model":mae.state_dict(),"aux":aux.state_dict(),"opt":opt.state_dict(),"step":step},t); os.rename(t,CKPT)
def main():
    dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(1234)
    cfg=FMConfig.vit_b()
    mae=MarsMAE(cfg, dec_dim=512, dec_depth=8).to(dev)            # proper MAE decoder
    aux=AuxHeads(dim=cfg.dim,n_mineral_classes=12).to(dev)
    lr=float(os.environ.get("LR","1.5e-4")); wd=0.05; warmup=2000
    max_steps=int(os.environ.get("MAX_STEPS","150000")); bs=int(os.environ.get("BATCH","32")); ck_every=1000
    opt=torch.optim.AdamW(list(mae.parameters())+list(aux.parameters()),lr=lr,weight_decay=wd,betas=(0.9,0.95))
    def lr_at(s):
        if s<warmup: return lr*s/warmup
        p=(s-warmup)/max(1,max_steps-warmup); return lr*0.5*(1+math.cos(math.pi*min(p,1.0)))
    step=0
    if os.path.exists(CKPT):
        ck=torch.load(CKPT,map_location=dev); mae.load_state_dict(ck["model"]); aux.load_state_dict(ck["aux"])
        opt.load_state_dict(ck["opt"]); step=ck["step"]; log(f"RESUMED @ {step}")
    else: log("START ViT-B MAE (dec 512x8, warmup+cosine)")
    log(f"dev={dev} max_steps={max_steps} batch={bs} lr={lr}")
    mae.train()
    while step<max_steps:
        for b in webdataset_batches(SHARDS,batch_size=bs,steps=None,seed=1234+step):
            for g in opt.param_groups: g["lr"]=lr_at(step)
            x=(b.x.float()/255.0).to(dev); opt.zero_grad()
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")):
                out=mae(x,b.band_ids.to(dev),b.gsd_m)
                lti,lmin=aux.loss(out.pooled,b.ti_target.to(dev),b.ti_mask.to(dev),b.min_target.to(dev),b.min_mask.to(dev))
                loss=out.loss+0.1*(lti+lmin)
            loss.backward(); opt.step(); step+=1
            if step%50==0: log(f"step {step}/{max_steps} loss {float(loss.detach()):.4f} lr {lr_at(step):.2e}")
            if step%ck_every==0: save(mae,aux,opt,step)
            if step>=max_steps: break
    save(mae,aux,opt,step); log(f"DONE @ {step}")
if __name__=="__main__": main()

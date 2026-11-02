#!/usr/bin/env python
"""#4 (PROXY, not flight HIL): inference latency + INT8-vs-FP retention on the DGX GB10 GPU.
This is a DGX-GPU compute proxy for the flight budget; true flight numbers need the target SoC
(RAD750/rad-hard FPGA/Snapdragon-class) which we do NOT have. Measures FM encoder + the new #1
fine-fuse crater head latency, and INT8 (dynamic) vs FP32 embedding retention (cosine)."""
import os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
dev="cuda" if torch.cuda.is_available() else "cpu"; PRE=5; INPUT=518
OUT="/mnt/mars-trn/corpus/eval_latency_proxy.txt"
def log(m): print(m,flush=True); open(OUT,"a").write(m+"\n")
RC="/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
def vitl(): return timm.create_model("vit_large_patch14_reg4_dinov2",pretrained=False,img_size=INPUT,in_chans=3,num_classes=0,dynamic_img_size=True)
def build():
    m=vitl(); ck=torch.load(RC,map_location="cpu",weights_only=False)
    m.load_state_dict({k[2:]:v for k,v in ck["model"].items() if k.startswith("t.")},strict=False); return m.to(dev).eval()
def sync():
    if dev=="cuda": torch.cuda.synchronize()
@torch.no_grad()
def bench(fn,warm=5,iters=30):
    for _ in range(warm): fn()
    sync(); t0=time.time()
    for _ in range(iters): fn()
    sync(); return 1000.0*(time.time()-t0)/iters
gpu=torch.cuda.get_device_name(0) if dev=="cuda" else "CPU"
log(f"=== LATENCY PROXY {time.strftime('%Y-%m-%d %H:%M')} | {gpu} (DGX-GPU PROXY, NOT flight SoC) ===")
m=build()
for bs,dt,tag in [(1,torch.float32,"fp32"),(1,torch.bfloat16,"bf16"),(8,torch.bfloat16,"bf16")]:
    x=torch.randn(bs,3,INPUT,INPUT,device=dev)
    def f():
        with torch.autocast("cuda",dtype=dt,enabled=(dev=="cuda" and dt!=torch.float32)):
            return m.forward_features(x)
    ms=bench(f); log(f"FM ViT-L encoder   bs={bs} {tag:<5} {ms:>7.1f} ms/batch  {1000*bs/ms:>6.1f} img/s")
# fine-fuse crater head (#1) latency on top of features
class FineFuse(nn.Module):
    def __init__(s,d=1024,g=148):
        super().__init__(); s.g=g; s.proj=nn.Conv2d(d,256,1)
        s.up=nn.Sequential(nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),nn.Conv2d(256,128,3,padding=1),nn.GELU(),
                           nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),nn.Conv2d(128,64,3,padding=1),nn.GELU())
        s.stem=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.GELU(),nn.Conv2d(16,32,3,2,1),nn.GELU(),nn.Conv2d(32,32,3,1,1),nn.GELU())
        s.headc=nn.Sequential(nn.Conv2d(64+32,64,3,padding=1),nn.GELU(),nn.Conv2d(64,1,1))
    def forward(s,f,img):
        x=F.interpolate(s.up(s.proj(f.permute(0,3,1,2))),size=s.g,mode="bilinear",align_corners=False)
        si=F.interpolate(s.stem(img),size=s.g,mode="bilinear",align_corners=False)
        return s.headc(torch.cat([x,si],1))[:,0]
head=FineFuse().to(dev).eval(); feat=torch.randn(1,37,37,1024,device=dev); img=torch.randn(1,1,512,512,device=dev)
with torch.no_grad():
    ms=bench(lambda: head(feat,img)); log(f"#1 fine-fuse head  bs=1 fp32  {ms:>7.1f} ms/batch")
# INT8 (dynamic, CPU) retention vs fp32 -- Linear layers only; GPU INT8 needs TensorRT (noted)
log("--- INT8 retention (dynamic-quant Linear, CPU) vs FP32 embedding cosine ---")
mc=build().to("cpu").eval()
try:
    qm=torch.ao.quantization.quantize_dynamic(mc,{nn.Linear},dtype=torch.qint8)
    xs=torch.randn(4,3,INPUT,INPUT)
    with torch.no_grad():
        a=F.normalize(mc.forward_features(xs)[:,0],dim=-1)
        b=F.normalize(qm.forward_features(xs)[:,0],dim=-1)
    cos=(a*b).sum(-1).mean().item()
    import os as _os
    def sz(mm):
        p=f"/tmp/_q.pt"; torch.save(mm.state_dict(),p); s=_os.path.getsize(p)/1e6; _os.remove(p); return s
    log(f"INT8 vs FP32 CLS cosine: {cos:.4f} (flight target >0.8; laptop test had >0.8)")
except Exception as e:
    log(f"INT8 dynamic-quant unavailable here: {type(e).__name__} {e}")
log("(latency is a DGX-GPU proxy; flight SoC will be ~10-100x slower -> use distilled student + TensorRT INT8)")
log("DONE")

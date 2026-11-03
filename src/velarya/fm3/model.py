"""FM v3 dense matcher: frozen Mars-FM tokens + coarse dual-softmax matching + fine CNN/token branch.

Shapes (S = 512): tokens T ∈ R^{37×37×1024} (ViT-L/14 at 518), coarse descriptors F_c ∈ R^{37×37×256},
fine descriptors F_f ∈ R^{128×128×128} (stride 4). Coarse cell size = S/37 ≈ 13.84 px.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

S = 512
G = 37  # coarse grid
CELL = S / G
FG = 128  # fine grid (stride 4)


class DenseMatcherV3(nn.Module):
    def __init__(self, d_tok: int = 1024, d_c: int = 256, d_f: int = 128):
        super().__init__()
        self.coarse = nn.Sequential(nn.Linear(d_tok, 512), nn.GELU(), nn.Linear(512, d_c))
        self.tok_up = nn.Conv2d(d_tok, 96, 1)
        self.stem = nn.Sequential(  # 512 -> 128 (stride 4)
            nn.Conv2d(1, 32, 5, 2, 2), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(64 + 96, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, d_f, 3, 1, 1))
        self.log_tau_c = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))
        self.log_tau_f = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))

    def forward(self, tok: torch.Tensor, img: torch.Tensor):
        """tok (B,37,37,1024), img (B,1,512,512) -> F_c (B,1369,d_c) normalised, F_f (B,d_f,128,128)."""
        Fc = F.normalize(self.coarse(tok).flatten(1, 2), dim=-1)
        t = self.tok_up(tok.permute(0, 3, 1, 2))
        t = F.interpolate(t, size=(FG, FG), mode="bilinear", align_corners=False)
        s = self.stem(img)
        Ff = F.normalize(self.fuse(torch.cat([s, t], 1)), dim=1)
        return Fc, Ff


def _cell(uv: torch.Tensor) -> torch.Tensor:
    ij = torch.clamp((uv / CELL).long(), 0, G - 1)
    return ij[..., 1] * G + ij[..., 0]


def _sample(Ff: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of fine descriptors at pixel coords uv (B,N,2) -> (B,N,d)."""
    grid = (uv / (S - 1)) * 2 - 1
    out = F.grid_sample(Ff, grid[:, :, None, :], mode="bilinear", align_corners=True)
    return out[..., 0].permute(0, 2, 1)


def losses(model: DenseMatcherV3, tok_l, img_l, tok_r, img_r, uv_l, uv_r, mask, win: int = 7):
    """Coarse dual-softmax NLL + fine window InfoNCE + heteroscedastic sub-pixel regression.

    uv_l/uv_r: (B,N,2) GT correspondences in S-pixel coords (padded), mask (B,N) valid.
    """
    Fcl, Ffl = model(tok_l, img_l)
    Fcr, Ffr = model(tok_r, img_r)
    tau_c = model.log_tau_c.exp()
    Ssim = torch.einsum("bid,bjd->bij", Fcl, Fcr) / tau_c
    logP = F.log_softmax(Ssim, 1) + F.log_softmax(Ssim, 2)
    il, jr = _cell(uv_l), _cell(uv_r)
    lp = torch.gather(logP.flatten(1), 1, il * (G * G) + jr)
    L_c = -(lp * mask).sum() / mask.sum().clamp(min=1)
    # fine: live descriptor at GT live point vs ref window around the GT ref point (jittered centre)
    B, N, _ = uv_r.shape
    fl = _sample(Ffl, uv_l)  # (B,N,d)
    jitter = (torch.rand_like(uv_r) - 0.5) * CELL
    centre = uv_r + jitter
    offs = torch.arange(win, device=uv_r.device, dtype=uv_r.dtype) - win // 2
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    grid_off = torch.stack([ox.flatten(), oy.flatten()], -1) * 4.0  # (W²,2) px
    cand = centre[:, :, None, :] + grid_off[None, None]  # (B,N,W²,2)
    fr = _sample(Ffr, cand.reshape(B, N * win * win, 2)).reshape(B, N, win * win, -1)
    tau_f = model.log_tau_f.exp()
    logits = torch.einsum("bnd,bnkd->bnk", fl, fr) / tau_f
    p = logits.softmax(-1)
    d2 = ((cand - uv_r[:, :, None, :]) ** 2).sum(-1)
    tgt = d2.argmin(-1)
    L_nce = F.cross_entropy(logits.reshape(-1, win * win), tgt.reshape(-1), reduction="none").reshape(B, N)
    mu = (p[..., None] * cand).sum(2)
    var = (p * ((cand - mu[:, :, None, :]) ** 2).sum(-1)).sum(-1).clamp(min=0.25)
    L_reg = ((mu - uv_r) ** 2).sum(-1) / var + var.log()
    L_f = ((L_nce + 0.1 * L_reg) * mask).sum() / mask.sum().clamp(min=1)
    with torch.no_grad():
        acc_c = ((Ssim.argmax(2).gather(1, il) == jr).float() * mask).sum() / mask.sum().clamp(min=1)
        err_f = (((mu - uv_r) ** 2).sum(-1).sqrt() * mask).sum() / mask.sum().clamp(min=1)
    return L_c, L_f, {"coarse_acc": acc_c.item(), "fine_err_px": err_f.item()}


@torch.no_grad()
def match(model: DenseMatcherV3, tok_l, img_l, tok_r, img_r, ref_valid=None, thr: float = 0.05,
          win: int = 7, max_matches: int = 800):
    """Inference: mutual-NN dual-softmax coarse matches, fine soft-argmax on the reference side.

    Returns uv_live (M,2), uv_ref (M,2) in S-pixel coords and confidences (M,)."""
    Fcl, Ffl = model(tok_l, img_l)
    Fcr, Ffr = model(tok_r, img_r)
    Ssim = torch.einsum("bid,bjd->bij", Fcl, Fcr)[0] / model.log_tau_c.exp()
    P = Ssim.softmax(0) * Ssim.softmax(1)
    j_of_i = P.argmax(1)
    i_of_j = P.argmax(0)
    ii = torch.arange(P.shape[0], device=P.device)
    mutual = (i_of_j[j_of_i] == ii) & (P[ii, j_of_i] > thr)
    if ref_valid is not None:
        rv = torch.as_tensor(ref_valid, device=P.device).flatten()
        mutual &= rv[j_of_i]
    ii = ii[mutual]
    jj = j_of_i[mutual]
    conf = P[ii, jj]
    if len(ii) > max_matches:
        top = conf.argsort(descending=True)[:max_matches]
        ii, jj, conf = ii[top], jj[top], conf[top]
    cen = lambda k: torch.stack([(k % G).float() + 0.5, (k // G).float() + 0.5], -1) * CELL  # noqa: E731
    uv_l = cen(ii)[None]
    uv_r0 = cen(jj)[None]
    offs = torch.arange(win, device=P.device, dtype=torch.float32) - win // 2
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    grid_off = torch.stack([ox.flatten(), oy.flatten()], -1) * 4.0
    cand = uv_r0[:, :, None, :] + grid_off[None, None]
    M = uv_l.shape[1]
    if M == 0:
        z = np.zeros((0, 2))
        return z, z, np.zeros(0)
    fl = _sample(Ffl, uv_l)
    fr = _sample(Ffr, cand.reshape(1, M * win * win, 2)).reshape(1, M, win * win, -1)
    p = (torch.einsum("bnd,bnkd->bnk", fl, fr) / model.log_tau_f.exp()).softmax(-1)
    uv_r = (p[..., None] * cand).sum(2)
    return uv_l[0].cpu().numpy(), uv_r[0].cpu().numpy(), conf.cpu().numpy()

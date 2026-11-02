#!/usr/bin/env python
"""Experiment C — fine-tune light heads on the frozen Mars FM (RC) using ORBITAL data only.

Never sees a real descent frame. Pairs are rendered from a site's DTM + ortho:
  ref  = ortho rendered at a descent pose (what the onboard map predicts)
  live = the same view re-lit and degraded the way real LVS frames differ from the ortho: new sun
         direction (Lambert from DTM normals), opposition hotspot around the anti-solar point, haze,
         vignetting, gamma/gain, blur, noise.
Dense adapter: dense InfoNCE between live/ref tokens at the same pose. Retrieval head: InfoNCE between a
re-lit nadir tile (offset by up to a quarter stride, like DB quantisation) and the ortho tile.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory  # noqa: E402

require_memory(25)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter, zoom  # noqa: E402

from velarya.fm.adapter import DenseAdapter, RetrievalHead, dense_infonce, gem, global_infonce  # noqa: E402
from velarya.fm.dense import FrozenViT  # noqa: E402
from velarya.geometry.camera import PinholeCamera  # noqa: E402
from velarya.geometry.se3 import nadir_rotation, rot_x  # noqa: E402
from velarya.geometry.terrain import render_view  # noqa: E402
from velarya.runtime.vision import _crop_for_view  # noqa: E402

POOL = "/mnt/mars-trn/v2/finetune"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def descent_look(ortho_img, shaded_img, pts, C, sun, rng):
    """Re-light + degrade an ortho render the way a real descent frame differs from it."""
    a = np.nan_to_num(ortho_img, nan=float(np.nanmean(ortho_img)))
    s = np.nan_to_num(shaded_img, nan=float(np.nanmean(shaded_img)))
    w = rng.uniform(0.2, 0.7)
    x = (1 - w) * a + w * s * (a.mean() / max(s.mean(), 1e-6))
    view = C[None, None, :] - pts
    view /= np.linalg.norm(view, axis=-1, keepdims=True) + 1e-9
    g = np.arccos(np.clip(view @ sun, -1, 1))  # phase angle per pixel
    x = x * (1 + rng.uniform(0.2, 1.2) * np.exp(-np.nan_to_num(g, nan=3.0) / rng.uniform(0.05, 0.25)))  # hotspot
    h, wd = x.shape
    yy, xx = np.mgrid[0:h, 0:wd]
    r2 = ((yy - h / 2) ** 2 + (xx - wd / 2) ** 2) / (0.5 * h) ** 2
    x = x * (1 - rng.uniform(0, 0.35) * r2)  # vignetting
    x = x * (1 + rng.uniform(-0.3, 0.3) * (xx / wd - 0.5)) + rng.uniform(0, 0.15) * x.mean()  # gradient + haze
    x = np.clip(x, 1e-4, None) ** rng.uniform(0.7, 1.4)
    x = gaussian_filter(x, rng.uniform(0.3, 1.5))
    return (x + rng.normal(0, rng.uniform(0.003, 0.02), x.shape) * x.mean()).astype(np.float32)


def random_sun(rng):
    el = np.radians(rng.uniform(15, 60))
    az = rng.uniform(0, 2 * np.pi)
    return np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])


def load_terrain(site):
    if site == "jezero":
        from velarya.bench.m2020 import load_m2020_sequence

        return load_m2020_sequence(sclk_fraction="decimal", width=64).terrain
    from velarya.bench.sites import load_site_terrain

    return load_site_terrain(site)


def make_pools(terrain, n_dense, n_retr, vit, out, seed=0):
    rng = np.random.default_rng(seed)
    big = max(terrain.levels, key=lambda t: t.shape[0] * t.gsd)
    ext = (big.shape[0] - 1) * big.gsd / 2 * 0.85
    cam = PinholeCamera.from_fov(86.0, 320)
    os.makedirs(out, exist_ok=True)
    dl = np.lib.format.open_memmap(f"{out}/dense_live.npy", "w+", np.float16, (n_dense, 37, 37, 1024))
    dr = np.lib.format.open_memmap(f"{out}/dense_ref.npy", "w+", np.float16, (n_dense, 37, 37, 1024))
    i = 0
    t0 = time.time()
    while i < n_dense:
        C = np.array([rng.uniform(-ext, ext), rng.uniform(-ext, ext), 0.0])
        agl = rng.uniform(700, 6000)
        gz = float(terrain.height(np.array(C[0]), np.array(C[1])))
        C[2] = gz + agl
        R = nadir_rotation(rng.uniform(0, 2 * np.pi)) @ rot_x(np.radians(rng.uniform(0, 20)))
        sub = _crop_for_view(terrain, cam, R, C, 0.0)
        if sub is None:
            continue
        ref = render_view(sub, cam, R, C)
        if ref.coverage < 0.97:
            continue
        sun = random_sun(rng)
        sh = render_view(sub, cam, R, C, shading=sun)
        live = descent_look(ref.image, sh.image, ref.points, C, sun, rng)
        dl[i] = vit._tokens(live).reshape(37, 37, -1).astype(np.float16)
        dr[i] = vit._tokens(ref.image).reshape(37, 37, -1).astype(np.float16)
        i += 1
        if i % 200 == 0:
            log(f"dense pool {i}/{n_dense} ({time.time()-t0:.0f}s)")
    rq = np.zeros((n_retr, 1024), np.float32)
    rk = np.zeros((n_retr, 1024), np.float32)
    rc = np.zeros((n_retr, 3), np.float32)
    tg = torch.tensor
    i = 0
    while i < n_retr:
        half = float(np.exp(rng.uniform(np.log(350), np.log(2500))))
        omap = big.downsample(max(1, int(round(2 * half / 128 / big.gsd))))
        cx, cy = rng.uniform(-ext + half, ext - half, 2)
        off = rng.uniform(-half / 8, half / 8, 2)
        n = int(round(2 * half / omap.gsd))
        tiles = []
        for (x, y) in ((cx + off[0], cy + off[1]), (cx, cy)):
            r, c = omap.world_to_rc(np.array(x), np.array(y))
            t = omap.ortho[int(r) - n // 2:int(r) + n // 2, int(c) - n // 2:int(c) + n // 2]
            tiles.append(t)
        if any(t.size == 0 or np.isfinite(t).mean() < 0.97 for t in tiles):
            continue
        q, k = [zoom(np.nan_to_num(t, nan=float(np.nanmean(t))), 128 / t.shape[0], order=1) for t in tiles]
        # nadir re-lighting for the query tile (shaded DEM at the same grid)
        r, c = omap.world_to_rc(np.array(cx + off[0]), np.array(cy + off[1]))
        dem = omap.dem[int(r) - n // 2:int(r) + n // 2, int(c) - n // 2:int(c) + n // 2]
        gy, gx = np.gradient(zoom(dem, 128 / dem.shape[0], order=1), 2 * half / 128)
        nrm = np.stack([-gx, gy, np.ones_like(gx)], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        sun = random_sun(rng)
        lam = np.clip(nrm @ sun, 0, None)
        pts = np.zeros(q.shape + (3,))
        q = descent_look(q, q * lam, pts, np.array([0, 0, 1.0]), sun, rng)
        rq[i] = gem(tg(vit._tokens(q))[None]).numpy()[0]
        rk[i] = gem(tg(vit._tokens(k))[None]).numpy()[0]
        rc[i] = (cx, cy, half)
        i += 1
        if i % 500 == 0:
            log(f"retrieval pool {i}/{n_retr}")
    np.save(f"{out}/retr_q.npy", rq)
    np.save(f"{out}/retr_k.npy", rk)
    np.save(f"{out}/retr_meta.npy", rc)


def train(out, steps, dev, ckpt):
    dl = np.load(f"{out}/dense_live.npy", mmap_mode="r")
    dr = np.load(f"{out}/dense_ref.npy", mmap_mode="r")
    rq = torch.from_numpy(np.load(f"{out}/retr_q.npy")).to(dev)
    rk = torch.from_numpy(np.load(f"{out}/retr_k.npy")).to(dev)
    nd, nr = len(dl), len(rq)
    vd, vr = int(nd * 0.9), int(nr * 0.9)  # last 10 % = synthetic validation
    dense = DenseAdapter().to(dev)
    retr = RetrievalHead().to(dev)
    opt = torch.optim.AdamW(list(dense.parameters()) + list(retr.parameters()), lr=3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    mu = torch.from_numpy(np.asarray(dr[: min(200, vd)], np.float32).reshape(-1, 1024).mean(0)).to(dev)
    for st in range(steps):
        idx = np.sort(rng.choice(vd, 6, replace=False))
        a = torch.from_numpy(np.asarray(dl[idx], np.float32)).to(dev) - mu
        b = torch.from_numpy(np.asarray(dr[idx], np.float32)).to(dev) - mu
        ld = dense_infonce(dense(a), dense(b))
        j = torch.from_numpy(rng.choice(vr, 64, replace=False)).to(dev)
        lr_ = global_infonce(retr(rq[j]), retr(rk[j]))
        loss = ld + lr_
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if st % 200 == 0 or st == steps - 1:
            with torch.no_grad():
                vi = np.arange(vd, nd)[:12]
                va = torch.from_numpy(np.asarray(dl[vi], np.float32)).to(dev) - mu
                vb = torch.from_numpy(np.asarray(dr[vi], np.float32)).to(dev) - mu
                vld = dense_infonce(dense(va), dense(vb)).item()
                qv, kv = retr(rq[vr:]), retr(rk[vr:])
                r1 = (torch.argmax(qv @ kv.T, 1) == torch.arange(len(qv), device=dev)).float().mean().item()
                q0 = torch.nn.functional.normalize(rq[vr:], dim=1)
                k0 = torch.nn.functional.normalize(rk[vr:], dim=1)
                r1_0 = (torch.argmax(q0 @ k0.T, 1) == torch.arange(len(q0), device=dev)).float().mean().item()
            log(f"step {st:5d} dense {ld.item():.3f} (val {vld:.3f}) retr {lr_.item():.3f} | "
                f"val R@1 head {r1:.3f} vs frozen-GeM {r1_0:.3f}")
    sd = {k: v.cpu() for k, v in dense.state_dict().items()}
    torch.save({"dense": sd, "dense_cfg": {"d_in": 1024, "k": 8, "hidden": 256}, "token_mean": mu.cpu(),
                "retr": {k: v.cpu() for k, v in retr.state_dict().items()}, "retr_cfg": {"d_in": 1024, "d_out": 256}},
               ckpt)
    log(f"saved {ckpt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="jezero")
    ap.add_argument("--n-dense", type=int, default=2000)
    ap.add_argument("--n-retr", type=int, default=6000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--skip-pools", action="store_true")
    args = ap.parse_args()
    out = f"{POOL}/{args.site}"
    vit = FrozenViT.load("rc")
    if not args.skip_pools:
        make_pools(load_terrain(args.site), args.n_dense, args.n_retr, vit, out)
    train(out, args.steps, vit.device, f"{out}/adapter_{args.site}.pt")


if __name__ == "__main__":
    main()

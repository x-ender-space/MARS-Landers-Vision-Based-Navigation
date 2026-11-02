#!/usr/bin/env python
"""Tile a Murray Lab CTX mosaic zip -> WebDataset shard (uint8 .npy + .json), windowed via
GDAL /vsizip (no unzip). Skips nodata windows. Output matches velarya.fm.data loader."""
import sys, io, os, json, zipfile, tarfile, argparse
import numpy as np, rasterio
from rasterio.windows import Window, bounds as win_bounds

def inner_tif(zp):
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            if n.lower().endswith(".tif") and "mosaic" in n.lower(): return n

def tile_zip(zp, out, tile=512, stride=512, nodata_frac_max=0.2, max_tiles=None, gsd=5.0):
    tif=inner_tif(zp); assert tif, "no mosaic tif"
    base=os.path.splitext(os.path.basename(zp))[0]
    os.makedirs(out, exist_ok=True); sp=os.path.join(out, base+".tar"); tmp=sp+".part"; n=0
    with rasterio.open(f"/vsizip/{zp}/{tif}") as src, tarfile.open(tmp,"w") as tar:
        nod = 0 if src.nodata is None else src.nodata
        for y in range(0, src.height-tile+1, stride):
            for x in range(0, src.width-tile+1, stride):
                arr=src.read(1, window=Window(x,y,tile,tile))
                if (arr==nod).mean()>nodata_frac_max: continue
                b=win_bounds(Window(x,y,tile,tile), src.transform); key=f"{base}_{y}_{x}"
                meta={"tile_id":key,"source":base,"band_ids":[0],"gsd":gsd,
                      "minx":b[0],"miny":b[1],"maxx":b[2],"maxy":b[3]}
                buf=io.BytesIO(); np.save(buf, arr[None]); d=buf.getvalue()
                for name,payload in [(key+".npy",d),(key+".json",json.dumps(meta).encode())]:
                    ti=tarfile.TarInfo(name); ti.size=len(payload); tar.addfile(ti, io.BytesIO(payload))
                n+=1
                if max_tiles and n>=max_tiles: os.rename(tmp,sp); return sp,n
    os.rename(tmp,sp); return sp,n

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("zip"); ap.add_argument("--out",default="/mnt/mars-trn/corpus/shards/ctx")
    ap.add_argument("--stride",type=int,default=512); ap.add_argument("--max-tiles",type=int)
    a=ap.parse_args(); sp,n=tile_zip(a.zip,a.out,stride=a.stride,max_tiles=a.max_tiles)
    print(f"{os.path.basename(a.zip)}: {n} tiles -> {sp}")

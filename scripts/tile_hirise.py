#!/usr/bin/env python
"""Tile a HiRISE RED .JP2 (0.25-0.5 m/px) -> WebDataset shard (uint8 .npy + .json), windowed via GDAL.
Fine-scale tier for the FM (terminal-descent regime). Same shard layout as the CTX loader.
Downsample option (--bin) lets us also produce a mid-scale (~1-2 m/px) set to bridge CTX<->HiRISE."""
import sys, io, os, json, tarfile, argparse
import numpy as np, rasterio
from rasterio.windows import Window, bounds as win_bounds
from rasterio.enums import Resampling

def tile_jp2(jp2, out, tile=512, stride=512, nodata_frac_max=0.2, max_tiles=None, bin_factor=1):
    base=os.path.splitext(os.path.basename(jp2))[0]
    os.makedirs(out, exist_ok=True); sp=os.path.join(out, base+".tar")
    if os.path.exists(sp): return sp, -1  # already tiled (idempotent)
    tmp=sp+".part"; n=0; rd=tile*bin_factor  # read a larger window then bin down
    with rasterio.open(jp2) as src, tarfile.open(tmp,"w") as tar:
        gsd=abs(src.transform.a)*bin_factor; nod=0 if src.nodata is None else src.nodata
        for y in range(0, src.height-rd+1, rd):
            for x in range(0, src.width-rd+1, rd):
                w=Window(x,y,rd,rd)
                arr=src.read(1, window=w, out_shape=(tile,tile), resampling=Resampling.average) if bin_factor>1 else src.read(1, window=w)
                if (arr==nod).mean()>nodata_frac_max: continue
                if arr.std()<=8: continue  # skip flat/blank
                b=win_bounds(w, src.transform); key=f"{base}_{y}_{x}"
                meta={"tile_id":key,"source":base,"band_ids":[0],"gsd":round(float(gsd),3),
                      "minx":b[0],"miny":b[1],"maxx":b[2],"maxy":b[3],"sensor":"HiRISE"}
                buf=io.BytesIO(); np.save(buf, arr[None].astype(np.uint8)); d=buf.getvalue()
                for name,payload in [(key+".npy",d),(key+".json",json.dumps(meta).encode())]:
                    ti=tarfile.TarInfo(name); ti.size=len(payload); tar.addfile(ti, io.BytesIO(payload))
                n+=1
                if max_tiles and n>=max_tiles: break
            if max_tiles and n>=max_tiles: break
    os.rename(tmp,sp); return sp,n

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("jp2"); ap.add_argument("--out",default="/mnt/mars-trn/corpus/shards/hirise")
    ap.add_argument("--stride",type=int,default=512); ap.add_argument("--bin",type=int,default=1); ap.add_argument("--max-tiles",type=int)
    a=ap.parse_args()
    try:
        sp,n=tile_jp2(a.jp2,a.out,stride=a.stride,max_tiles=a.max_tiles,bin_factor=a.bin)
        print(f"{os.path.basename(a.jp2)}: {n} tiles -> {sp}")
    except Exception as e:
        print(f"{os.path.basename(a.jp2)}: ERROR {e}")

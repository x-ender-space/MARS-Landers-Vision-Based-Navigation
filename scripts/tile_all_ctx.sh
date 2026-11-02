#!/usr/bin/env bash
source /mnt/mars-trn/code/velarya/marstrn.env
RAW=/mnt/mars-trn/corpus/raw/ctx; SH=/mnt/mars-trn/corpus/shards/ctx; mkdir -p "$SH"
echo "START $(date -u)"
for z in "$RAW"/*.zip; do
  base=$(basename "$z" .zip); out="$SH/$base.tar"
  [ -f "$out" ] && continue                       # already tiled
  unzip -l "$z" >/dev/null 2>&1 || { echo "skip (incomplete): $base"; continue; }
  python /mnt/mars-trn/code/velarya/scripts/tile_ctx.py "$z" --stride 1280 && echo "tiled: $base"
done
echo "DONE $(date -u) — $(ls "$SH"/*.tar 2>/dev/null|wc -l) shards, $(du -sh "$SH"|cut -f1)"

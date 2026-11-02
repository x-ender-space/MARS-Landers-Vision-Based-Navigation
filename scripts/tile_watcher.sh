#!/usr/bin/env bash
# Re-run the (idempotent) CTX tiler every 10 min while the download runs, then a final pass.
source /mnt/mars-trn/code/velarya/marstrn.env
echo "WATCHER START $(date -u)"
while pgrep -f get_ctx_parallel >/dev/null 2>&1; do
  bash /mnt/mars-trn/code/velarya/scripts/tile_all_ctx.sh
  sleep 600
done
echo "download finished — final tiling pass $(date -u)"
bash /mnt/mars-trn/code/velarya/scripts/tile_all_ctx.sh
echo "WATCHER DONE $(date -u) — $(ls /mnt/mars-trn/corpus/shards/ctx/*.tar|wc -l) shards, $(du -sh /mnt/mars-trn/corpus/shards/ctx|cut -f1)"

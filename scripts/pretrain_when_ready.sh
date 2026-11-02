#!/usr/bin/env bash
source /mnt/mars-trn/code/velarya/marstrn.env
L=/mnt/mars-trn/corpus/pretrain_launch.log; echo "$(date -u) armed; waiting for tiling to finalize" >> $L
prev=-1
while true; do
  dl=$(pgrep -f get_ctx_parallel | grep -vc pgrep); tw=$(pgrep -f 'tile_watcher|tile_all_ctx' | grep -vc pgrep)
  sh=$(ls /mnt/mars-trn/corpus/shards/ctx/*.tar 2>/dev/null | wc -l)
  if [ "$dl" -eq 0 ] && [ "$tw" -eq 0 ] && [ "$sh" -eq "$prev" ] && [ "$sh" -gt 1300 ]; then
    echo "$(date -u) FINALIZED: $sh shards -> launching ViT-B pretrain" >> $L; break; fi
  prev=$sh; sleep 300
done
pgrep -f pretrain_vitb.py >/dev/null || nohup python /mnt/mars-trn/code/velarya/scripts/pretrain_vitb.py >> /mnt/mars-trn/corpus/pretrain_vitb.log 2>&1 &
echo "$(date -u) pretrain launched" >> $L

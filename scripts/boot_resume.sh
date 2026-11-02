#!/usr/bin/env bash
for i in $(seq 1 18); do findmnt /mnt/mars-trn >/dev/null 2>&1 && break; sleep 10; done
findmnt /mnt/mars-trn >/dev/null 2>&1 || exit 1
sleep 20; source /mnt/mars-trn/code/velarya/marstrn.env; cd /mnt/mars-trn/corpus
S=/mnt/mars-trn/code/velarya/scripts
if [ -f /mnt/mars-trn/checkpoints/fm_clay_vitl_dino.pt ]; then
  pgrep -f pretrain_clay_dino.py >/dev/null || nohup python $S/pretrain_clay_dino.py >> pretrain_vitb.log 2>&1 &
  echo "$(date -u) boot_resume: resumed pretrain" >> boot.log
else
  RAW=/mnt/mars-trn/corpus/raw/ctx
  comp=$(for z in $RAW/*.zip; do unzip -l "$z" >/dev/null 2>&1 && basename "$z"; done | sort)
  comm -23 <(sort ctx_global_urls.txt) <(echo "$comp") > ctx_remaining.txt
  pgrep -f get_ctx_parallel >/dev/null || nohup bash $S/get_ctx_parallel.sh >> ctx_parallel_download.log 2>&1 &
  pgrep -f tile_watcher      >/dev/null || nohup bash $S/tile_watcher.sh      >> tiling.log 2>&1 &
  pgrep -f pretrain_when_ready >/dev/null || nohup bash $S/pretrain_when_ready.sh >> pretrain_launch.log 2>&1 &
  echo "$(date -u) boot_resume: resumed data pipeline + armed pretrain" >> boot.log
fi

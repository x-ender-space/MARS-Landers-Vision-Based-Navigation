#!/usr/bin/env bash
export TMPDIR=/mnt/mars-trn/cache
BASE="https://murray-lab.caltech.edu/CTX/V01/tiles"; cd /mnt/mars-trn/corpus/raw/ctx
echo "START $(date -u) parallel-8, $(wc -l < /mnt/mars-trn/corpus/ctx_remaining.txt) remaining"
xargs -a /mnt/mars-trn/corpus/ctx_remaining.txt -P 8 -I{} wget -c -q --no-check-certificate "$BASE/{}"
echo "DONE $(date -u)"

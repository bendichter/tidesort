#!/bin/zsh
# dartsort.sh <dir> <out name> <device> [time limit s]: run the DARTsort baseline on a prepared folder and score it
V=/Users/bdichter/dev/tidesort-baselines/dartsort-venv; D=$1; export PATH=$PATH:/usr/sbin
timeout ${4:-7200} env PYTORCH_ENABLE_MPS_FALLBACK=1 DYLD_LIBRARY_PATH=$V/lib/python3.12/site-packages/torch/lib NUMBA_THREADING_LAYER=omp KMP_DUPLICATE_LIB_OK=TRUE $V/bin/python bench/run_dartsort.py $D/data.bin $D/gt.npz $D/$2 $3 > $D/$2.log 2>&1 || echo "FAILED $?"
tr '\r' '\n' < $D/$2.log | grep -vE "it/s|^ *$" | tail -12 | cut -c1-220
.venv/bin/python bench/score_si.py $D/gt.npz $D/$2 2>&1 | tail -1

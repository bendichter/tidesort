#!/bin/zsh
# ks4_queue.sh <recording folder names under ks4sim>...: Kilosort4 (default settings, nblocks 5) on each, then score
export PYTORCH_ENABLE_MPS_FALLBACK=1 PATH=$PATH:/usr/sbin; B=${BENCH_DATA:?set BENCH_DATA to the benchmark folder}/ks4sim
for k in $@; do T=$B/$k; [ -f $T/gt.npz ] || { echo "no $k"; continue; }
 [ -f $T/ks4_nb5/time.json ] || timeout 14400 ${KILOSORT_PYTHON:?set KILOSORT_PYTHON to the Python of a Kilosort4 environment} bench/run_ks4.py $T/data.bin $T/gt.npz $T/ks4_nb5 mps 5 > $T/ks4_nb5.log 2>&1 || echo "FAILED $k"
 .venv/bin/python bench/score.py $T/gt.npz $T/ks4_nb5 | cut -c1-300; done; echo ALLDONE

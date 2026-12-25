#!/bin/zsh
# mearec_ks4.sh <folder with the nine recordings>: Kilosort4 with nblocks 1 (its default) and 5 on each, scored with SpikeInterface
export PYTORCH_ENABLE_MPS_FALLBACK=1 PATH=$PATH:/usr/sbin
for T in $1/*_*(/); do for nb in 1 5; do O=$T/ks4_nb$nb
 [ -f $O/time.json ] || timeout 1800 ${KILOSORT_PYTHON:?set KILOSORT_PYTHON to the Python of a Kilosort4 environment} bench/run_ks4.py $T/data.bin $T/gt.npz $O mps $nb > $O.log 2>&1 || { echo "FAILED ${T:t} nblocks $nb"; tail -2 $O.log | cut -c1-200; continue; }
 echo "${T:t} nblocks $nb $(.venv/bin/python bench/score_si.py $T/gt.npz $O 2>&1 | tail -1 | cut -c1-300)"; done; done; echo ALLDONE

#!/bin/zsh
# mearec_lupin.sh <folder with the nine recordings> <output name>: Lupin without and with its motion correction on each, scored with SpikeInterface
L=${LUPIN_PYTHON:?set LUPIN_PYTHON to the Python of an environment with SpikeInterface}
for T in $1/*_*(/); do [ -f $T/gt.npz ] || continue; for m in 0 1; do O=$T/$2_m$m
 [ -f $O/time.json ] || timeout 1800 $L bench/run_lupin.py $T/data.bin $T/gt.npz $O $m ${LUPIN_JOBS:-10} > $O.log 2>&1 || { echo "FAILED ${T:t} motion $m"; tail -2 $O.log | cut -c1-200; continue; }
 echo "${T:t} motion $m $(.venv/bin/python bench/score_si.py $T/gt.npz $O 2>&1 | tail -1 | cut -c1-400)"; done; done; echo ALLDONE

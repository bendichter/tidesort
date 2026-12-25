#!/bin/zsh
# lupin_queue.sh <motion 0/1> <recording folder names under ks4sim>...: Lupin on each published recording, then score. Finished recordings are skipped.
export PATH=$PATH:/usr/sbin; m=$1; shift; B=${BENCH_DATA:?set BENCH_DATA to the benchmark folder}/ks4sim; L=${LUPIN_PYTHON:?set LUPIN_PYTHON to the Python of an environment with SpikeInterface}
for k in $@; do T=$B/$k; O=$T/lupin_main_m$m; [ -f $T/gt.npz ] || { echo "no $k"; continue; }
 [ -f $O/time.json ] || $L bench/run_lupin.py $T/data.bin $T/gt.npz $O $m ${LUPIN_JOBS:-10} > $O.log 2>&1 || { echo "FAILED $k"; tail -2 $O.log | cut -c1-300; continue; }
 echo "$k motion $m $(.venv/bin/python bench/score.py $T/gt.npz $O | cut -c1-300) $(cut -c1-60 $O/time.json)"; done; echo ALLDONE

export PYTORCH_ENABLE_MPS_FALLBACK=1
for k in med high step fast none; do for nb in 5 1; do T=/Volumes/Data/spikesort-bench/dev/$k
 timeout 1800 /Users/bdichter/dev/Kilosort/.venv/bin/python bench/run_ks4.py $T/data.bin $T/gt.npz $T/ks4_nb$nb mps $nb > $T/ks4_nb$nb.log 2>&1 || echo "FAILED $k $nb"
 .venv/bin/python bench/score.py $T/gt.npz $T/ks4_nb$nb; done; done; echo ALLDONE

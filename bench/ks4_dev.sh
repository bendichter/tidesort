export PYTORCH_ENABLE_MPS_FALLBACK=1
for k in med high step fast none; do for nb in 5 1; do T=${BENCH_DATA:?set BENCH_DATA to the benchmark folder}/dev/$k
 timeout 1800 ${KILOSORT_PYTHON:?set KILOSORT_PYTHON to the Python of a Kilosort4 environment} bench/run_ks4.py $T/data.bin $T/gt.npz $T/ks4_nb$nb mps $nb > $T/ks4_nb$nb.log 2>&1 || echo "FAILED $k $nb"
 .venv/bin/python bench/score.py $T/gt.npz $T/ks4_nb$nb; done; done; echo ALLDONE

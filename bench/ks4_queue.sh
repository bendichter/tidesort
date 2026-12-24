export PYTORCH_ENABLE_MPS_FALLBACK=1
while pgrep -f bench/run_ks4.py >/dev/null; do sleep 2; done
[ -f /Volumes/Data/spikesort-bench/dev/step/ks4_nb5/spike_times.npy ] && .venv/bin/python bench/score.py /Volumes/Data/spikesort-bench/dev/step/gt.npz /Volumes/Data/spikesort-bench/dev/step/ks4_nb5
for T in /Volumes/Data/spikesort-bench/ks4sim/med /Volumes/Data/spikesort-bench/dev/fast /Volumes/Data/spikesort-bench/dev/none /Volumes/Data/spikesort-bench/ks4sim/hyb_KS042; do
 timeout 14400 /Users/bdichter/dev/Kilosort/.venv/bin/python bench/run_ks4.py $T/data.bin $T/gt.npz $T/ks4_nb5 mps 5 > $T/ks4_nb5.log 2>&1 || echo "FAILED $T"
 .venv/bin/python bench/score.py $T/gt.npz $T/ks4_nb5; cat $T/ks4_nb5/time.json; echo; done; echo ALLDONE

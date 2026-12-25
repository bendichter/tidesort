#!/bin/zsh
# dartsort.sh <dir> <out name> [time limit s]: DARTsort baseline on a prepared folder.
# Its denoiser network is trained on the Apple GPU (the run then stops by itself), everything else runs on its native CPU path.
V=${DARTSORT_VENV:?set DARTSORT_VENV to a virtual environment with DARTsort}; D=$1; O=$D/$2; export PATH=$PATH:/usr/sbin
run() { timeout ${3:-14400} env PYTORCH_ENABLE_MPS_FALLBACK=1 DYLD_LIBRARY_PATH=$V/lib/python3.12/site-packages/torch/lib NUMBA_THREADING_LAYER=omp KMP_DUPLICATE_LIB_OK=TRUE $V/bin/python bench/run_dartsort.py $D/data.bin $D/gt.npz $O $1 > $O.$2.log 2>&1; }
S=$SECONDS
if [ ! -f $O/subtraction.h5 ]; then  # otherwise an earlier run was stopped later on: DARTsort continues from its last finished stage
DARTSORT_DENOISER_ONLY=1 run mps train 3600
[ -f $O/subtraction_models/subtraction_denoising_pipeline.pt ] || { echo "FAILED denoiser training"; tail -3 $O.train.log; exit 1; }
rm -f $O/subtraction_models/collisioncleaned_featurization_pipeline.pt
fi
# a stage file left half-written by a stopped run cannot be opened: drop it, so that only this stage is repeated
for h in $O/*.h5(N); do $V/bin/python -I -c 'import sys, h5py; h5py.File(sys.argv[1], "r").close()' $h 2>/dev/null || { echo "repeating ${h:t}"; rm $h; }; done
run cpu sort $3 || { echo "FAILED sorting"; tr '\r' '\n' < $O.sort.log | grep -E "Error" | tail -3; exit 1; }
echo "$2 this session $((SECONDS - S)) s"; .venv/bin/python bench/score_si.py $D/gt.npz $O 2>&1 | tail -1

#!/bin/zsh
# crops.sh <output name> [rounds]: run the two development sections of the KS042 hybrid and compare with Kilosort4's full-probe run
export LOKY_MAX_CPU_COUNT=12 PATH=$PATH:/usr/sbin TIDE_DEV=1; B=${BENCH_DATA:?set BENCH_DATA to the benchmark folder}/dev
for c in hybcrop hybcrop2; do .venv/bin/python bench/full.py $B/$c ${2:-8} $1 > $B/$c/$1.log 2>&1; grep -E "RESULT|Error" $B/$c/$1.log | tail -3 | cut -c1-230
.venv/bin/python - $c $1 <<'P'
import os, sys, numpy as np; sys.path.insert(0,"bench"); from score import load_sorting, score
c,o=sys.argv[1:]; B=os.environ["BENCH_DATA"]+"/"; H=B+"ks4sim/hyb_KS042/"; z=np.load(H+"gt.npz"); k=score(z["st"],z["cl"],*load_sorting(H+"ks4_nb5"))["score"]
g=np.load(B+f"dev/{c}/gt.npz"); a=score(g["st"],g["cl"],*load_sorting(B+f"dev/{c}/{o}"))["score"]; q=k[g["ids"]]; r=lambda m:[(int(g["ids"][u]),round(float(a[u]),2),round(float(q[u]),2)) for u in np.flatnonzero(m)]
print(c,"tidesort",(a>=.8).sum(),"Kilosort4",(q>=.8).sum(),"of",len(a),"| >=0.9:",(a>=.9).sum(),(q>=.9).sum(),"| only Kilosort4 (id, tide, ks):",r((a<.8)&(q>=.8)),"only tidesort:",r((a>=.8)&(q<.8)),"neither:",r((a<.8)&(q<.8)))
P
done

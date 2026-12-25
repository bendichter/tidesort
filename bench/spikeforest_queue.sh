#!/bin/zsh
# spikeforest_queue.sh <minutes> "<sorter> <setting>"...: sorts every prepared recording, shortest first, and picks up new ones as they are prepared. Stops starting runs after <minutes>. Finished and failed runs are skipped.
W=${0:a:h}; R=${BENCH_DATA:?}/spikeforest/rec; end=$(( $(date +%s) + $1 * 60 )); shift
while [ $(date +%s) -lt $end ]; do n=0
  for r in $(ls -S -r $R/*/data.bin | awk -F/ '{print $(NF-1)}'); do [ -f $R/$r/info.json ] || { n=1; continue; }
    for s in "$@"; do a=(${=s}); O=$R/$r/$a[1]_$a[2]; [ -f $O/run.json -o -f $O/failed.json ] && continue
      [ $(date +%s) -lt $end ] || { echo "TIME LIMIT"; exit 0; }; n=1; $W/spikeforest_one.sh $a[1] $a[2] $r; done; done
  [ $n = 0 ] && [ -f $R/survey.json ] && [ $(ls -d $R/*/ | wc -l) -ge ${SF_EXPECT:-123} ] && { echo "ALL DONE"; exit 0; }; sleep 20
done; echo "TIME LIMIT"

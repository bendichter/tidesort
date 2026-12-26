#!/bin/zsh
# spikeforest_one.sh <sorter> <setting> <recording name> [time limit s]: one run with the right Python. Finished runs are skipped, and failures are recorded.
B=${BENCH_DATA:?set BENCH_DATA to the benchmark folder}; W=${0:a:h}; R=$B/spikeforest/rec/$3; O=$R/$1_$2; L=$B/spikeforest/logs; mkdir -p $L; export PATH=$PATH:/usr/sbin
[ -f $O/run.json ] && exit 0
case $1 in
 tidesort) P=$B/sf_env/bin/python;;
 kilosort4) P=${KILOSORT_PYTHON:?}; export PYTHONPATH=${KILOSORT_SOURCE:?};;
 lupin) P=${LUPIN_PYTHON:?};;
esac
cd $B/spikeforest; $B/sf_env/bin/python $W/run_guarded.py ${4:-3600} ${SF_MEMORY_GB:-40} $P $W/spikeforest_run.py $1 $2 $R > $L/$3.$1_$2.log 2>&1 < /dev/null; c=$?
if [ $c = 0 ]; then tail -1 $L/$3.$1_$2.log; else mkdir -p $O; echo "{\"sorter\": \"$1\", \"setting\": \"$2\", \"failed\": $c}" > $O/failed.json; echo "FAILED $1 $2 $3 exit $c: $(grep -v '^ *$' $L/$3.$1_$2.log | tail -1 | cut -c1-250)"; fi

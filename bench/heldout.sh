#!/bin/zsh
# heldout.sh <version tag> <recording folder>...: run the frozen, committed sorter with default settings on held-out recordings.
# Results go to <recording>/v1 for tag v1 and for v1-fast, which gives identical output (bench/check_same.py, bench/check_match.py).
# Refuses to run if tidesort/ or the runner differ from the tagged commit, never prints per-round scores, and never overwrites a result.
# A run that was stopped continues from its last finished round.
export LOKY_MAX_CPU_COUNT=12 PATH=$PATH:/usr/sbin; export TIDE_RESUME=1; unset TIDE_DEV TIDE_KW TIDE_CACHE; c=$1; v=${c%-fast}; shift
git diff --quiet $c -- tidesort bench/full.py bench/score.py || { echo "code differs from $c"; exit 1; }
[ -z "$(git status --porcelain -- tidesort)" ] || { echo "uncommitted files in tidesort/"; exit 1; }
for T in $@; do [ -f $T/$v/result.json ] && { echo "$T done already: $(cat $T/$v/result.json)"; continue; }
 ps -Ao command | grep -q "[f]ull.py $T " && { echo "${T:t} is running in another queue"; continue; }
 git rev-parse $c >> $T/$v.commit; .venv/bin/python bench/full.py $T 8 $v >> $T/$v.log 2>&1; echo "${T:t} $(grep -E 'RESULT|Error|error' $T/$v.log | tail -1 | cut -c1-300)"; done

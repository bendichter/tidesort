#!/bin/zsh
# dart_queue.sh <folder> <recordings>...: DARTsort on each, skipping finished ones and ones another queue is working on; results go to dart.out
M=$1; shift
for k in $@; do [ -f $M/$k/dart.done ] && continue; ps -Ao command | grep -q "[r]un_dartsort.py $M/$k/" && continue
 r=$(bench/dartsort.sh $M/$k dart 7000 2>&1 | cut -c1-400); echo "$k $r"; echo $r | grep -q well_detected && { touch $M/$k/dart.done; echo "$k $r" >> $M/dart.out; }; done; echo ALLDONE

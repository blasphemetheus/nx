#!/usr/bin/env bash
# Runs the probe over the synthetic graphs (small ones first, the scale ones one at a time).
S=/tmp/claude-1000/s/451842053319/scratchpad/xla_probe
P=/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe
ls $S/graphs/*.txt | grep -v scale_ | xargs $P > $S/graphs.out 2>&1
for n in 1000 4000 16000 64000; do
  for f in random ckpt; do
    timeout 900 $P $S/graphs/scale_${f}_$n.txt > $S/scale_${f}_$n.out 2>&1
    echo "scale_${f}_$n exit $?" >> $S/scale_status.txt
  done
done

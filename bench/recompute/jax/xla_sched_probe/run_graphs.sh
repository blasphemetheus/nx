#!/usr/bin/env bash
# Runs the probe over the real programs, the synthetic graphs, and the scale graphs one at a time.
S=/tmp/claude-1000/s/451842053319/scratchpad
X=$S/xla_probe
P=/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe
$P $S/rc_ties/sched/*.pre.txt $S/jax/sched56210/relu4_262144_*.pre.txt $S/jax/models/*.pre.txt > $X/real.out 2>&1
ls $X/graphs/*.txt | grep -v scale_ | xargs $P > $X/graphs.out 2>&1
rm -f $X/scale_status.txt $X/scale_*.out
for n in 1000 4000 16000; do
  for f in random ckpt; do
    timeout 1200 $P $X/graphs/scale_${f}_$n.txt > $X/scale_${f}_$n.out 2>&1
    echo "scale_${f}_$n exit $?" >> $X/scale_status.txt
  done
done

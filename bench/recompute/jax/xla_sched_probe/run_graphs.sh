#!/usr/bin/env bash
# Runs the probe over the real programs, the synthetic graphs, and the scale graphs one at a time.
S=/tmp/claude-1000/s/451842053319/scratchpad
X=$S/xla_probe
P=/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe
export LOCAL_SAMPLE=50 LOCAL_SWEEPS=1
$P $S/rc_ties/sched/*.pre.txt $S/jax/sched56210/relu?_262144_*.pre.txt $S/jax/models/*.pre.txt > $X/real4.out 2>&1
ls $X/graphs/*.txt | grep -v scale_ | xargs $P > $X/graphs4.out 2>&1
rm -f $X/scale4_status.txt $X/scale4_*.out
for n in 1000 4000 16000 64000; do
  for f in random ckpt; do
    timeout 1500 $P $X/graphs/scale_${f}_$n.txt > $X/scale4_${f}_$n.out 2>&1
    echo "scale_${f}_$n exit $?" >> $X/scale4_status.txt
  done
done

#!/usr/bin/env bash
# Runs the probe with tables indexed by id (5) and keyed by pointer (5m), three times each on the scale graphs.
S=/tmp/claude-1000/s/451842053319/scratchpad
X=$S/xla_probe
P=/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe
export LOCAL_SAMPLE=50 LOCAL_SWEEPS=1
$P $S/rc_ties/sched/*.pre.txt $S/jax/sched56210/relu?_262144_*.pre.txt $S/jax/models/*.pre.txt > $X/real5.out 2>&1
ls $X/graphs/*.txt | grep -v scale_ | xargs $P > $X/graphs5.out 2>&1
rm -f $X/scale5_*.out $X/scale5m_*.out
for run in 1 2 3; do
  for n in 1000 4000 16000 64000; do
    for f in random ckpt; do
      $P $X/graphs/scale_${f}_$n.txt >> $X/scale5_${f}_$n.out 2>&1
      PROBE_MAPS=1 $P $X/graphs/scale_${f}_$n.txt >> $X/scale5m_${f}_$n.out 2>&1
    done
  done
done

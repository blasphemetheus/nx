#!/usr/bin/env bash
# Times the heap simulation of each candidate's order: the issue's modules and the scale graphs, three runs.
S=/tmp/claude-1000/s/451842053319/scratchpad
X=$S/xla_probe
P=/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe
export LOCAL_SAMPLE=50 LOCAL_SWEEPS=1
rm -f $X/sim_*.out
for run in 1 2 3; do
  $P $S/rc_ties/sched/*.pre.txt $S/jax/sched56210/relu?_262144_*.pre.txt $S/jax/models/*.pre.txt >> $X/sim_real.out 2>&1
  for n in 1000 4000 16000 64000; do
    for f in random ckpt; do
      $P $X/graphs/scale_${f}_$n.txt >> $X/sim_scale.out 2>&1
    done
  done
done

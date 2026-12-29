#!/usr/bin/env bash
# Local search under smaller budgets on the real programs, then on the synthetic graphs.
S=/tmp/claude-1000/s/451842053319/scratchpad
X=$S/xla_probe
P=/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe
for b in "25 1" "50 1" "50 3" "100 2"; do
  set -- $b
  LOCAL_SAMPLE=$1 LOCAL_SWEEPS=$2 $P $S/rc_ties/sched/*.pre.txt $S/jax/sched56210/relu?_262144_*.pre.txt > $X/budget_real_$1_$2.out 2>&1
  ls $X/graphs/*.txt | grep -v scale_ | LOCAL_SAMPLE=$1 LOCAL_SWEEPS=$2 xargs $P > $X/budget_graphs_$1_$2.out 2>&1
  LOCAL_SAMPLE=$1 LOCAL_SWEEPS=$2 $P $X/graphs/scale_random_16000.txt $X/graphs/scale_ckpt_16000.txt > $X/budget_scale_$1_$2.out 2>&1
done

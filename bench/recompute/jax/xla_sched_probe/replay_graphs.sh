#!/usr/bin/env bash
# Replays every ordering on the synthetic graphs (one process per family) and on the real programs.
S=/tmp/claude-1000/s/451842053319/scratchpad
X=$S/xla_probe
R=/home/blewf/git/nx-mincut/bench/recompute/jax/replay_schedulers.exs
for f in random grad ckpt tree trap fan; do
  elixir $R --table $X/graphs/${f}_*.txt > $X/replay2_$f.out 2>&1 &
done
elixir $R --table $S/jax/sched56210/relu4_262144_deferred.txt $S/jax/sched56210/relu4_262144_fused.txt $S/jax/models/*[0-9a-z].txt > $X/replay2_real_small.out 2>&1 &
elixir $R --table $S/rc_ties/sched/relu16_barrier.txt $S/rc_ties/sched/relu16_barrier_side.txt $S/rc_ties/sched/relu16_barrier_inputs.txt > $X/replay2_real_big1.out 2>&1 &
elixir $R --table $S/rc_ties/sched/relu16_barrier_token.txt $S/rc_ties/sched/relu16_barrier_token_side.txt $S/rc_ties/sched/relu16_token_rev.txt > $X/replay2_real_big2.out 2>&1 &
wait

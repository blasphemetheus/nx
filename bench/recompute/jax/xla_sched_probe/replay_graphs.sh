#!/usr/bin/env bash
# Replays every ordering on the synthetic graphs, one process per family.
S=/tmp/claude-1000/s/451842053319/scratchpad/xla_probe
R=/home/blewf/git/nx-mincut/bench/recompute/jax/replay_schedulers.exs
for f in random grad ckpt tree trap fan; do
  elixir $R --table $S/graphs/${f}_*.txt > $S/replay_$f.out 2>&1 &
done
wait

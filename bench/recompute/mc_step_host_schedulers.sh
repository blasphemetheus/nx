#!/usr/bin/env bash
# mc_step.exs on four host models, with XLA's default CPU scheduler and the memory-optimized one.
S=${OUT:-/tmp/claude-1000/s/451842053319/scratchpad/gap1}
mkdir -p $S
B=/home/blewf/git/nx-mincut/bench/recompute
cd /home/blewf/git/nx-mincut/exla
export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
SAVED="$XLA_FLAGS"
for sched in default memory; do
  flags="$SAVED"; [ $sched = memory ] && flags="$SAVED --xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED"
  for model in "gelu_split 8 1024 4096" "relu_split 8 1024 4096" "encoder_split 4 256 32" "conv 8 32 64" "gelu 8 1024 4096" "encoder 4 256 32"; do
    name=$(echo $model | tr ' ' '_')
    XLA_FLAGS="$flags" timeout 1800 mix run $B/mc_step.exs $model > $S/${name}_$sched.log 2>&1
    echo "$name $sched exit $?"
  done
done

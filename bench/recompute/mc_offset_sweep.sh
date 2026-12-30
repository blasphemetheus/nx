#!/usr/bin/env bash
# The estimate against the measured memory of the 40 candidates with the lowest estimates of
# each start, three models. Usage: mc_offset_sweep.sh CLIENT LABEL
# CLIENT is cuda, host (XLA's default CPU scheduler) or hostmem (the memory-optimized one).
S=${OUT:-/tmp/claude-1000/s/451842053319/scratchpad/offset}
B=/home/blewf/git/nx-mincut/bench/recompute
CLIENT=$1; LABEL=$2
mkdir -p $S
cd /home/blewf/git/nx-mincut/exla
if [ "$CLIENT" = host ]; then export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
elif [ "$CLIENT" = hostmem ]; then export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host XLA_FLAGS="$XLA_FLAGS --xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED"
else export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_level=0"; fi
for model in "gelu 8 1024 32768" "relu 8 1024 32768" "encoder 4 512 64"; do
  name=$(echo $model | cut -d' ' -f1)
  ALL=40 mix run $B/mc_search.exs $model > $S/sweep_${CLIENT}_${LABEL}_${name}_none.log 2>&1
  ALL=40 PRICE=0.003 mix run $B/mc_search.exs $model > $S/sweep_${CLIENT}_${LABEL}_${name}_price.log 2>&1
  echo "$CLIENT $LABEL $name exit $?"
done

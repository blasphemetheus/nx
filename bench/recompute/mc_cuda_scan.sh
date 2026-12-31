#!/usr/bin/env bash
# CUDA, autotuner off: plain, default plan and search on more models and depths (mc_step.exs, mc_axon.exs),
# then whether a plan found at one batch size is the plan at another (mc_reuse.exs).
S=/tmp/claude-1000/s/451842053319/scratchpad/gap2
B=/home/blewf/git/nx-mincut/bench/recompute
cd /home/blewf/git/nx-mincut/exla
export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_level=0"
export AXON_SOURCE=/home/blewf/git/exphil/deps/axon POLARIS_SOURCE=/home/blewf/git/exphil/deps/polaris
for model in "gelu_split 8 1024 32768" "relu_split 8 1024 32768" "encoder_split 4 512 64" "conv 8 32 64" "gelu 8 1024 32768" "encoder 4 512 64" \
             "gelu_split 2 1024 32768" "relu_split 2 1024 32768" "gelu_split 4 1024 32768" "relu_split 4 1024 32768" "relu_split 16 1024 16384" "gelu_split 16 1024 16384" \
             "encoder_split 1 512 64" "encoder_split 2 512 64" "encoder_split 8 256 64" "conv 2 32 64" "conv 4 32 64" "relu_split 8 256 32768" "relu_split 8 4096 4096"; do
  name=$(echo $model | tr ' ' '_')
  timeout 1800 mix run $B/mc_step.exs $model > $S/step_$name.log 2>&1
  echo "step $name exit $?"
done
for model in "mlp 32768" "conv 64" "mlp 4096" "conv 16"; do
  name=$(echo $model | tr ' ' '_')
  timeout 1800 mix run $B/mc_axon.exs $model > $S/axon_$name.log 2>&1
  echo "axon $name exit $?"
done
for model in "gelu 8 1024 16384" "relu 8 1024 16384" "encoder 4 512 32"; do
  name=$(echo $model | tr ' ' '_')
  timeout 2400 mix run $B/mc_reuse.exs $model > $S/reuse_$name.log 2>&1
  echo "reuse $name exit $?"
done

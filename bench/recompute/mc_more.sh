#!/usr/bin/env bash
# CUDA, autotuner off: mc_step.exs and mc_edifice.exs with MORE set, which adds the plans of
# the starts of the search as they are and the search that drops at the peak.
# Usage: mc_more.sh [step] [edifice]
S=${OUT:-/tmp/claude-1000/s/451842053319/scratchpad/more}
B=/home/blewf/git/nx-mincut/bench/recompute
mkdir -p $S
cd /home/blewf/git/nx-mincut/exla
export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_level=0" MORE=1
export AXON_SOURCE=/home/blewf/git/exphil/deps/axon POLARIS_SOURCE=/home/blewf/git/exphil/deps/polaris
export EDIFICE_SOURCE=/home/blewf/git/edifice EDIFICE_BUILD=/home/blewf/git/edifice/_build/dev/lib
if [[ " $* " == *" step "* ]]; then
  for model in "gelu_split 8 1024 32768" "relu_split 8 1024 32768" "encoder_split 4 512 64" "conv 8 32 64" "gelu 8 1024 32768" "encoder 4 512 64" \
               "relu_split 16 1024 16384" "gelu_split 16 1024 16384" "encoder_split 8 256 64" "conv 2 32 64"; do
    name=$(echo $model | tr ' ' '_')
    timeout 1800 mix run $B/mc_step.exs $model > $S/step_$name.log 2>&1
    echo "step $name exit $?"
  done
fi
if [[ " $* " == *" edifice "* ]]; then
  for model in "mamba 32 64 256 2" "mamba 32 64 256 4" "mamba 32 256 256 2" "mamba2 32 64 256 2" "gated_ssm 32 64 256 2"; do
    name=$(echo $model | tr ' ' '_')
    timeout 1800 mix run $B/mc_edifice.exs $model > $S/edifice_$name.log 2>&1
    echo "edifice $name exit $?"
  done
fi

#!/usr/bin/env bash
# The search profile on four CUDA models, autotuner off, and two on the host.
S=/tmp/claude-1000/s/451842053319/scratchpad/profile
B=/home/blewf/git/nx-mincut/bench/recompute
cd /home/blewf/git/nx-mincut/exla
SAVED="$XLA_FLAGS"
export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda XLA_FLAGS="$SAVED --xla_gpu_autotune_level=0"
mix run $B/mc_search_profile.exs gelu_split 8 1024 32768 > $S/cuda_gelu.log 2>&1; echo $?
mix run $B/mc_search_profile.exs relu_split 8 1024 32768 > $S/cuda_relu.log 2>&1; echo $?
mix run $B/mc_search_profile.exs encoder_split 4 512 64 > $S/cuda_encoder.log 2>&1; echo $?
mix run $B/mc_search_profile.exs conv 8 64 256 > $S/cuda_conv.log 2>&1; echo $?
export XLA_FLAGS="$SAVED"
mix run $B/mc_search_profile.exs encoder_split 4 512 64 > $S/cuda_encoder_autotune.log 2>&1; echo $?

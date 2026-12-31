#!/usr/bin/env bash
# One planned gradient compiled with XLA's compilation statistics and scoped timers.
S=/tmp/claude-1000/s/451842053319/scratchpad
B=/home/blewf/git/nx-mincut/bench/recompute
cd /home/blewf/git/nx-mincut/exla
export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
export XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_level=0 --xla_gpu_print_compilation_stats=true --xla_enable_scoped_logging_timers=true"
export TF_CPP_VMODULE=gpu_compiler=1,nvptx_compiler=1,nvptx_backend=1,priority_fusion=1,thunk_emitter=1
mix run $B/mc_dump.exs encoder 4 512 64 marks $S/mc_dump/encoder.options > $S/profile/xla_encoder.log 2>&1; echo $?
mix run $B/mc_dump.exs gelu 8 1024 32768 marks $S/mc_dump/gelu.options > $S/profile/xla_gelu.log 2>&1; echo $?
mix run $B/mc_dump.exs encoder 4 512 64 plain > $S/profile/xla_encoder_plain.log 2>&1; echo $?

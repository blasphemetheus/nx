#!/usr/bin/env bash
# Usage: mc_edifice_why_run.sh CLIENT MODEL BATCH LENGTH HIDDEN LAYERS [plans] [planner]
# Runs mc_edifice_why.exs with the sources of the Axon, Polaris and Edifice checkouts, read only.
S=${OUT:-/tmp/claude-1000/s/451842053319/scratchpad/why}
B=/home/blewf/git/nx-mincut/bench/recompute
CLIENT=$1; shift
mkdir -p $S
cd /home/blewf/git/nx-mincut/exla
export AXON_SOURCE=/home/blewf/git/exphil/deps/axon POLARIS_SOURCE=/home/blewf/git/exphil/deps/polaris
export EDIFICE_SOURCE=/home/blewf/git/edifice EDIFICE_BUILD=/home/blewf/git/edifice/_build/dev/lib
if [ "$CLIENT" = host ]; then export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
else export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_level=0"; fi
name=$(echo "$@" | tr ' ' '_')
timeout 3000 mix run $B/mc_edifice_why.exs "$@" > $S/${CLIENT}_$name.log 2>&1
echo "$CLIENT $name exit $?"

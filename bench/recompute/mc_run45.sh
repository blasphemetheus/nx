# Usage: mc_run45.sh OUTDIR
# After removing options: compile, tests, and the search on both encoders from the cuts that are left.
B=/tmp/claude-1000/s/451842053319/scratchpad/bench
O=$B/$1
mkdir -p $O
cd /home/blewf/git/nx-mincut/nx && mix format lib/nx/defn/recompute.ex test/nx/defn/recompute_test.exs && mix compile --force --warnings-as-errors > $O/compile.log 2>&1; echo compile=$?
mix test test/nx/defn/recompute_test.exs > $O/unit.log 2>&1; echo unit=$?
cd /home/blewf/git/nx-mincut/exla
export BASES=2
unset EXLA_CPU_ONLY; export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
SAVED_FLAGS="$XLA_FLAGS"
export XLA_FLAGS="$SAVED_FLAGS --xla_gpu_autotune_level=0"
timeout 3000 mix run $B/mc_judge.exs encoder 4 512 64 > $O/cuda_encoder.log 2>&1; echo cuda_encoder=$?
export XLA_FLAGS="$SAVED_FLAGS"
export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
timeout 3000 mix run $B/mc_judge.exs encoder 4 256 32 > $O/host_encoder.log 2>&1; echo host_encoder=$?
timeout 3000 mix run $B/mc_judge.exs gelu 8 1024 4096 > $O/host_gelu.log 2>&1; echo host_gelu=$?

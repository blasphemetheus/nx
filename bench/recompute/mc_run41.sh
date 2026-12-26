# Usage: mc_run41.sh OUTDIR
B=/tmp/claude-1000/s/451842053319/scratchpad/bench
O=$B/$1
mkdir -p $O
cd /home/blewf/git/nx-mincut/nx && mix format lib/nx/defn/recompute.ex test/nx/defn/recompute_test.exs && mix compile --force --warnings-as-errors > $O/compile.log 2>&1; echo compile=$?
mix test test/nx/defn/recompute_test.exs > $O/unit.log 2>&1; echo unit=$?
uptime
cd /home/blewf/git/nx-mincut/exla
unset EXLA_CPU_ONLY; export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
SAVED_FLAGS="$XLA_FLAGS"
export XLA_FLAGS="$SAVED_FLAGS --xla_gpu_autotune_level=0"
# No budget and no time, then a loose and a tight budget, each without and with a time.
run() { name=$1; loose=$2; tight=$3; shift 3
  timeout 2400 mix run $B/mc_search.exs "$@" > $O/${name}_least.log 2>&1; echo ${name}_least=$?
  for budget in $loose $tight; do
    BUDGET_MB=$budget timeout 2400 mix run $B/mc_search.exs "$@" > $O/${name}_${budget}_untimed.log 2>&1; echo ${name}_${budget}_untimed=$?
    TIMED=1 BUDGET_MB=$budget timeout 2400 mix run $B/mc_search.exs "$@" > $O/${name}_${budget}_timed.log 2>&1; echo ${name}_${budget}_timed=$?
  done
}
run cuda_gelu 1400 900 gelu 8 1024 32768
run cuda_relu 1000 800 relu 8 1024 32768
run cuda_encoder 1000 600 encoder 4 512 64
export XLA_FLAGS="$SAVED_FLAGS"
export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
run host_gelu 300 170 gelu 8 1024 4096
run host_relu 200 130 relu 8 1024 4096
run host_encoder 450 220 encoder 4 256 32
uptime

# Usage: mc_run60.sh OUTDIR
# The search from the default cut alone against the search over three
# starts, for the least memory and under a budget of 60% of plain.
S=/home/blewf/git/nx-mincut/bench/recompute
O=$1
mkdir -p $O
cd /home/blewf/git/nx-mincut/exla
SAVED_FLAGS="$XLA_FLAGS"

run() { name=$1; budget=$2; shift 2
  for starts in one all; do
    STARTS=$starts timeout 1800 mix run $S/mc_search.exs "$@" > $O/${name}_least_$starts.log 2>&1; echo ${name}_least_$starts=$?
    STARTS=$starts BUDGET_MB=$budget timeout 1800 mix run $S/mc_search.exs "$@" > $O/${name}_budget_$starts.log 2>&1; echo ${name}_budget_$starts=$?
  done
}

export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
run host_gelu 259 gelu 8 1024 4096
run host_relu 169 relu 8 1024 4096
run host_encoder 385 encoder 4 256 32

unset EXLA_CPU_ONLY; export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
export XLA_FLAGS="$SAVED_FLAGS --xla_gpu_autotune_level=0"
run cuda_gelu 1218 gelu 8 1024 32768
run cuda_relu 735 relu 8 1024 32768
run cuda_encoder 798 encoder 4 512 64

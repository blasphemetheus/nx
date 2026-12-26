# Usage: mc_run61.sh OUTDIR [cuda]
# The search over three starts without a budget, on the six cases, or on
# the three CUDA ones alone.
S=/home/blewf/git/nx-mincut/bench/recompute
O=$1
mkdir -p $O
cd /home/blewf/git/nx-mincut/exla
SAVED_FLAGS="$XLA_FLAGS"

run() { name=$1; shift
  timeout 1800 mix run $S/mc_search.exs "$@" > $O/${name}_least.log 2>&1; echo ${name}_least=$?
}

if [ "$2" != cuda ]; then
  export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
  run host_gelu gelu 8 1024 4096
  run host_relu relu 8 1024 4096
  run host_encoder encoder 4 256 32
fi

unset EXLA_CPU_ONLY; export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
export XLA_FLAGS="$SAVED_FLAGS --xla_gpu_autotune_level=0"
run cuda_gelu gelu 8 1024 32768
run cuda_relu relu 8 1024 32768
run cuda_encoder encoder 4 512 64

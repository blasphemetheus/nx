# Usage: mc_run64.sh OUTDIR
# The gradient of the dense models as a forward and a backward program.
S=/home/blewf/git/nx-mincut/bench/recompute
O=$1
mkdir -p $O
cd /home/blewf/git/nx-mincut/exla
SAVED_FLAGS="$XLA_FLAGS"

run() { name=$1; shift
  timeout 1800 mix run $S/mc_split.exs "$@" > $O/$name.log 2>&1; echo $name=$?
}

export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
run host_gelu gelu 8 1024 4096
run host_relu relu 8 1024 4096

unset EXLA_CPU_ONLY; export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
export XLA_FLAGS="$SAVED_FLAGS --xla_gpu_autotune_level=0"
run cuda_gelu gelu 8 1024 32768
run cuda_relu relu 8 1024 32768

# Usage: mc_run67.sh OUTDIR
# A training step on models with one tensor of weights for each layer and
# on a convolutional one: plain, `recompute: true`, and the search.
S=/home/blewf/git/nx-mincut/bench/recompute
O=$1
mkdir -p $O
cd /home/blewf/git/nx-mincut/exla
SAVED_FLAGS="$XLA_FLAGS"

run() { name=$1; shift
  timeout 1800 mix run $S/mc_step.exs "$@" > $O/$name.log 2>&1; echo $name=$?
}

export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
run host_gelu_split gelu_split 8 1024 4096
run host_relu_split relu_split 8 1024 4096
run host_encoder_split encoder_split 4 256 32
run host_conv conv 8 32 64

unset EXLA_CPU_ONLY; export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
export XLA_FLAGS="$SAVED_FLAGS --xla_gpu_autotune_level=0"
run cuda_gelu_split gelu_split 8 1024 32768
run cuda_relu_split relu_split 8 1024 32768
run cuda_encoder_split encoder_split 4 512 64
run cuda_conv conv 8 64 256

# Usage: mc_run47.sh OUTDIR
# What XLA does by itself: the memory-optimized scheduler on host, and
# rematerialization under a tight memory limit on CUDA.
B=/tmp/claude-1000/s/451842053319/scratchpad/bench
O=$B/$1
mkdir -p $O
cd /home/blewf/git/nx-mincut/exla
SAVED_FLAGS="$XLA_FLAGS"

export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host
host() { name=$1; flag=$2
  export XLA_FLAGS="$SAVED_FLAGS $flag"
  timeout 900 mix run $B/mc_search.exs gelu 8 1024 4096 > $O/host_gelu_$name.log 2>&1; echo host_gelu_$name=$?
  timeout 900 mix run $B/mc_search.exs relu 8 1024 4096 > $O/host_relu_$name.log 2>&1; echo host_relu_$name=$?
  timeout 900 mix run $B/mc_search.exs encoder 4 256 32 > $O/host_encoder_$name.log 2>&1; echo host_encoder_$name=$?
}
host default ""
host memory "--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED"
host memory_old "--xla_cpu_enable_concurrency_optimized_scheduler=false"
host concurrency "--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_CONCURRENCY_OPTIMIZED"

unset EXLA_CPU_ONLY; export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
for slop in 95 5 3 2 1; do
  export XLA_FLAGS="$SAVED_FLAGS --xla_gpu_autotune_level=0 --xla_gpu_memory_limit_slop_factor=$slop"
  timeout 900 mix run $B/mc_search.exs gelu 8 1024 32768 > $O/cuda_gelu_slop$slop.log 2>&1; echo cuda_gelu_slop$slop=$?
  timeout 900 mix run $B/mc_search.exs relu 8 1024 32768 > $O/cuda_relu_slop$slop.log 2>&1; echo cuda_relu_slop$slop=$?
  timeout 900 mix run $B/mc_search.exs encoder 4 512 64 > $O/cuda_encoder_slop$slop.log 2>&1; echo cuda_encoder_slop$slop=$?
done

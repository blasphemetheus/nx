#!/usr/bin/env bash
# The search profile with an XLA autotune cache directory: empty at first, then filled.
S=/tmp/claude-1000/s/451842053319/scratchpad/profile
B=/home/blewf/git/nx-mincut/bench/recompute
cd /home/blewf/git/nx-mincut/exla
export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
SAVED="$XLA_FLAGS"
for model in "encoder_split 4 512 64" "gelu_split 8 1024 32768"; do
  name=${model%% *}
  for tune in 0 on; do
    C=$S/cache_${name}_$tune; rm -rf $C; mkdir -p $C
    level=""; [ $tune = 0 ] && level="--xla_gpu_autotune_level=0"
    for pass in first second; do
      XLA_FLAGS="$SAVED $level --xla_gpu_per_fusion_autotune_cache_dir=$C" mix run $B/mc_search_profile.exs $model > $S/cache_${name}_${tune}_$pass.log 2>&1
      echo "$name autotune=$tune $pass exit $? files $(ls $C | wc -l)"
    done
  done
done

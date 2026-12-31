#!/usr/bin/env bash
# Usage: cache_runs.sh TAG RUNS LAYERS WIDTH BATCH
# Compiles one program RUNS times with the autotuner on, each time with a
# fresh autotune cache directory that is kept, and records the memory and the
# number of cuBLAS calls and separate maximum fusions in the schedule.
cd /tmp/claude-1000/s/451842053319/scratchpad/jax
S=/home/blewf/git/nx-mincut/bench/recompute/jax
tag=$1; runs=$2; shift 2
log=cache_$tag.log
: > $log
for i in $(seq 1 $runs); do
  d=cache_$tag/$i
  rm -rf $d; mkdir -p $d/cache $d/dump
  XLA_FLAGS="--xla_autotune_cache_dir=$PWD/$d/cache --xla_dump_to=$PWD/$d/dump --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=remat" \
    venv/bin/python $S/remat_increase.py "$@" > $d/out.log 2>&1
  f=$(ls $d/dump/*jit_loss.0001.remat-pipeline.after_pipeline-start.before_rematerialization.txt)
  echo "run $i: $(grep -E '^jax' $d/out.log)  cublas $(awk '/^ENTRY/{e=1} e' $f | grep -c cublas)  cache files $(ls $d/cache | wc -l)  before-pass $(venv/bin/python $S/schedule.py $f 100000 | tail -1)  warn $(grep -c "Can't reduce" $d/out.log)" >> $log
done
cat $log

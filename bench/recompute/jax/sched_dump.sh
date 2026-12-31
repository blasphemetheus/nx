#!/usr/bin/env bash
# Usage: sched56210.sh TAG RUN LAYERS WIDTH BATCH
# Replays one kept autotune cache of the 56210 reproducer (cache_TAG/RUN) with
# XLA's memory scheduler logging on, and keeps the module before and after
# scheduling in sched56210/.
cd /tmp/claude-1000/s/451842053319/scratchpad/jax
S=/home/blewf/git/nx-mincut/bench/recompute/jax
tag=$1; run=$2; shift 2
out=sched56210/${tag}_$run; rm -rf $out; mkdir -p $out/dump
TF_CPP_VMODULE=hlo_memory_scheduler=2 TF_CPP_MAX_VLOG_LEVEL=0 \
XLA_FLAGS="--xla_autotune_cache_dir=$PWD/cache_$tag/$run/cache --xla_autotune_cache_mode=AUTOTUNE_CACHE_MODE_READ --xla_dump_to=$PWD/$out/dump --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.*" \
  venv/bin/python $S/remat_increase.py "$@" > $out/out.log 2>&1
echo "exit $?"; grep -a "^jax" $out/out.log
grep -a "sequence:" $out/out.log | sed 's/.*\] //' | sort | uniq -c | sort -k1,1n | tail -8
ls $out/dump | grep -a "jit_loss.*\(pre-scheduling-passes\|scheduled-gpu-module\)" 

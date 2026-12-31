#!/usr/bin/env bash
# Dumps the module just before scheduling for plain, default, searched-with-marks and searched-without-marks, three models, CUDA, autotuner off.
S=/tmp/claude-1000/s/451842053319/scratchpad/mc_dump
B=/home/blewf/git/nx-mincut/bench/recompute
cd /home/blewf/git/nx-mincut/exla
export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
BASE="$XLA_FLAGS --xla_gpu_autotune_level=0"
one() { model=$1; shift
  XLA_FLAGS="$BASE" mix run $B/mc_dump.exs $model "$@" search $S/$model.options > $S/${model}_search.log 2>&1
  echo "$model search exit $?"
  for mode in plain default marks nomarks; do
    D=$S/tmp_${model}_$mode; rm -rf $D
    extra=""; case $mode in marks|nomarks) extra=$S/$model.options;; esac
    XLA_FLAGS="$BASE --xla_dump_to=$D --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.*" mix run $B/mc_dump.exs $model "$@" $mode $extra > $S/${model}_$mode.log 2>&1
    echo "$model $mode exit $?"
    big=$(ls -S $D/module_*.pre-scheduling-passes.*.txt 2>/dev/null | head -1)
    mod=$(basename "$big" | cut -d. -f1)
    cp "$(ls $D/$mod.*.pre-scheduling-passes.*.txt | sort | tail -1)" $S/${model}_$mode.pre.txt
    rm -rf $D
  done
}
one gelu 8 1024 32768
one relu 8 1024 32768
one encoder 4 512 64

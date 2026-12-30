#!/usr/bin/env bash
# The searched plan with its marks left alone by EXLA, dumped before scheduling.
S=/tmp/claude-1000/s/451842053319/scratchpad/mc_dump
B=/home/blewf/git/nx-mincut/bench/recompute
cd /home/blewf/git/nx-mincut/exla
export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda
BASE="$XLA_FLAGS --xla_gpu_autotune_level=0"
one() { model=$1; shift; mode=ignored
  D=$S/tmp_${model}_$mode; rm -rf $D
  XLA_FLAGS="$BASE --xla_dump_to=$D --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.*" mix run $B/mc_dump.exs $model "$@" $mode $S/$model.options > $S/${model}_$mode.log 2>&1
  echo "$model $mode exit $?"
  big=$(ls -S $D/module_*.pre-scheduling-passes.*.txt 2>/dev/null | head -1)
  mod=$(basename "$big" | cut -d. -f1)
  cp "$(ls $D/$mod.*.pre-scheduling-passes.*.txt | sort | tail -1)" $S/${model}_$mode.pre.txt
  rm -rf $D
}
one gelu 8 1024 32768
one relu 8 1024 32768
one encoder 4 512 64
P=/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe
LOCAL_SAMPLE=400 LOCAL_SWEEPS=3 $P $S/*.pre.txt > $S/probe2.out 2>&1

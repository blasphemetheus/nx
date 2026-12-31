#!/usr/bin/env bash
# What the estimate counts at its peak next to what XLA holds at its own, for one plan: runs
# mc_offset.exs with the program dumped before scheduling, then the scheduler probe on the dump.
# Usage: mc_offset_live.sh CLIENT LABEL MODEL LAYERS WIDTH BATCH [OPTIONS_FILE]
# Writes LABEL.est.log (the estimate), LABEL.pre.txt (the program) and LABEL.live.out (the probe).
S=${OUT:-/tmp/claude-1000/s/451842053319/scratchpad/est2}
B=/home/blewf/git/nx-mincut/bench/recompute
P=${PROBE:-/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe}
CLIENT=$1; LABEL=$2; shift 2
mkdir -p $S
cd /home/blewf/git/nx-mincut/exla
if [ "$CLIENT" = host ]; then export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host; BASE="$XLA_FLAGS"
else export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda; BASE="$XLA_FLAGS --xla_gpu_autotune_level=0"; fi
D=$S/tmp_$LABEL; rm -rf $D
XLA_FLAGS="$BASE --xla_dump_to=$D --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.*" mix run $B/mc_offset.exs "$@" > $S/$LABEL.est.log 2>&1
echo "$LABEL estimate exit $?"
big=$(ls -S $D/module_*.pre-scheduling-passes.*.txt 2>/dev/null | head -1)
mod=$(basename "$big" | cut -d. -f1)
cp "$(ls $D/$mod.*.pre-scheduling-passes.*.txt | sort | tail -1)" $S/$LABEL.pre.txt
rm -rf $D
PEAK_OF=${PEAK_OF:-dfs} LOCAL_SAMPLE=1 LOCAL_SWEEPS=1 $P $S/$LABEL.pre.txt > $S/$LABEL.live.out 2>&1
echo "$LABEL probe exit $?"

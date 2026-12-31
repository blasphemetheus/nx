#!/usr/bin/env bash
# What the estimate counts next to what XLA holds at its peak, for one plan of an Edifice model:
# the `offset` mode of mc_edifice_why.exs with the programs dumped before scheduling, then the
# scheduler probe on the largest of them, the training step.
# Usage: mc_edifice_offset_live.sh CLIENT LABEL MODEL BATCH LENGTH HIDDEN LAYERS
# Env: OPTIONS (a file with the options of the plan), STEPS, OUT, PROBE, PEAK_OF.
# Writes LABEL.est.log, LABEL.pre.txt and LABEL.live.out.
S=${OUT:-/tmp/claude-1000/s/451842053319/scratchpad/est2}
B=/home/blewf/git/nx-mincut/bench/recompute
P=${PROBE:-/home/blewf/git/xla-sched-probe/bazel-bin/xla/tools/sched_probe/sched_probe}
CLIENT=$1; LABEL=$2; shift 2
mkdir -p $S
cd /home/blewf/git/nx-mincut/exla
export AXON_SOURCE=/home/blewf/git/exphil/deps/axon POLARIS_SOURCE=/home/blewf/git/exphil/deps/polaris
export EDIFICE_SOURCE=/home/blewf/git/edifice EDIFICE_BUILD=/home/blewf/git/edifice/_build/dev/lib
if [ "$CLIENT" = host ]; then export EXLA_CPU_ONLY=1 XLA_TARGET=cpu EXLA_TARGET=host BENCH_CLIENT=host; BASE="$XLA_FLAGS"
else export XLA_TARGET=cuda12 EXLA_TARGET=cuda BENCH_CLIENT=cuda; BASE="$XLA_FLAGS --xla_gpu_autotune_level=0"; fi
D=$S/tmp_$LABEL; rm -rf $D
XLA_FLAGS="$BASE --xla_dump_to=$D --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.*" mix run $B/mc_edifice_why.exs "$@" offset > $S/$LABEL.est.log 2>&1
echo "$LABEL estimate exit $?"
big=$(ls -S $D/module_*.pre-scheduling-passes.*.txt 2>/dev/null | head -1)
mod=$(basename "$big" | cut -d. -f1)
cp "$(ls $D/$mod.*.pre-scheduling-passes.*.txt | sort | tail -1)" $S/$LABEL.pre.txt
rm -rf $D
PEAK_OF=${PEAK_OF:-dfs} LOCAL_SAMPLE=1 LOCAL_SWEEPS=1 $P $S/$LABEL.pre.txt > $S/$LABEL.live.out 2>&1
echo "$LABEL probe exit $?"

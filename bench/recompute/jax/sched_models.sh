#!/usr/bin/env bash
# Usage: models.sh NAME...   compiles each model of sched_models.py on the GPU with the autotuner off and keeps
# the module before scheduling (models/NAME.pre.txt) and as scheduled (models/NAME.txt).
cd /tmp/claude-1000/s/451842053319/scratchpad/jax
S=/home/blewf/git/nx-mincut/bench/recompute/jax
for name in "$@"; do
  d=models/tmp_$name; rm -rf $d; mkdir -p $d
  XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_dump_to=$PWD/$d --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.*" \
    venv/bin/python $S/sched_models.py $name > models/$name.log 2>&1
  echo "$name exit=$? $(grep -a "MiB\|Error" models/$name.log | tail -1 | cut -c1-200)"
  f=$(ls $d/*jit_loss*.scheduled-gpu-module.after_pipeline-start.before_pipeline-end.txt 2>/dev/null | head -1)
  [ -n "$f" ] && cp $f models/$name.txt && cp "$(ls $d/*jit_loss*.pre-scheduling-passes.*.txt | sort | tail -1)" models/$name.pre.txt
  rm -rf $d
done

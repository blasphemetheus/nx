#!/usr/bin/env bash
# Compiles the 26 layer program several times with the autotuner on and
# records the memory and which matmul path each compile chose.
cd /tmp/claude-1000/s/451842053319/scratchpad/jax
S=/home/blewf/git/nx-mincut/bench/recompute/jax
: > autotune_runs.log
for i in 1 2 3 4; do
  rm -rf at$i
  echo "--- run $i" >> autotune_runs.log
  XLA_FLAGS="--xla_dump_to=$PWD/at$i --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=remat" \
    venv/bin/python $S/remat_increase.py 26 1024 262144 2>&1 | grep -E "Can't reduce|^jax|rror" >> autotune_runs.log
  f=at$i/module_0000.jit_loss.0001.remat-pipeline.after_pipeline-start.before_rematerialization.txt
  echo "cublas calls: $(awk '/^ENTRY/{e=1} e' $f | grep -c 'cublas')  gemm fusions: $(awk '/^ENTRY/{e=1} e' $f | grep -c ' = .*gemm_fusion')" >> autotune_runs.log
  venv/bin/python $S/schedule.py $f 100 | tail -1 >> autotune_runs.log
done

# Benchmarks of Nx.Defn.Recompute

Scripts behind the figures in the description of the prototype. The
`mc_run*.sh` scripts take the directory to write their logs to, and name
this directory in their `S=` line: point that at your checkout.

## Elixir

Run from `exla/` with `mix run PATH/script.exs ARGS`.

  * `mc_models.exs` - the three models: dense + ReLU, dense + GELU, encoder
  * `mc_search.exs MODEL LAYERS WIDTH BATCH` - the plain gradient, then one
    `search/3`. Environment: `BENCH_CLIENT` (`host` or `cuda`), `BUDGET_MB`,
    `TIMED=1`, `PRICE`, `MAX_MEASURED`, `ALL=N`
  * `mc_judge.exs` - a search from each starting cut
  * `mc_reuse.exs` - a plan found at one batch size used at another
  * `mc_plan_time.exs` - the time the planner takes
  * `mc_export.exs OUTDIR` - writes the dense GELU gradient as StableHLO text,
    plain and with the plan of the search with nothing marked as early, the
    value marked, and the value and the gradients of the weights marked
  * `mc_ties.exs MODEL LAYERS WIDTH BATCH` - the plan the search finds with
    each choice of what the planner marks, and with EXLA acting on the marks
    or not
  * `mc_release_early.exs MODEL LAYERS WIDTH BATCH` - the kinds of
    `release_early:` of EXLA on the plain gradient and on the plan of the
    search
  * `mc_step.exs MODEL LAYERS WIDTH BATCH` - a step of gradient descent
    written with `Nx.Defn.value_and_grad/2`, compiled with the `:recompute`
    option, and `EXLA.Defn.Recompute.search/3` on it
  * `mc_run67.sh OUTDIR` - `mc_step.exs` on models with one tensor of
    weights for each layer and on convolutions
  * `mc_axon.exs MODEL BATCH` - a model built with Axon and trained with
    its training step; needs `AXON_SOURCE` and `POLARIS_SOURCE`
  * `mc_axon_why.exs BATCH` - what the plan keeps in an Axon dense model
    with and without a bias, with the activation as a block or written out
  * `mc_while.exs STEPS K BATCH` - the gradient of layers run by a `while`
    with the backward loop written by hand under five schedules
  * `mc_reversible.exs LAYERS WIDTH BATCH` - reversible layers with a
    gradient that computes each input back from the output
  * `mc_oom.exs MODEL LAYERS WIDTH BATCH` - a batch that does not fit in
    the memory of the device, plain and planned
  * `mc_train.exs MODEL LAYERS WIDTH BATCH` - 300 steps of training plain
    and planned, and the difference of the losses
  * `mc_fuzz.exs [PROGRAMS] [FIRST_SEED]` - random programs, the gradient
    with each list of options against the plain one
  * `mc_scoped.exs` - the dense + GELU layers in the clauses of a `cond`
    and in the body of a `while`, plain and planned (`BATCH`, default 4096)
  * `mc_split.exs MODEL LAYERS WIDTH BATCH` - the gradient of a dense model
    as a forward and a backward program
  * `mc_run61.sh OUTDIR` - the search without a budget on the six cases;
    `STARTS=one` searches from the default cut alone
  * `mc_run66.sh OUTDIR` - the search under a budget of 60% of plain, with a
    time function and without
  * `mc_run65.sh OUTDIR` - `mc_ties.exs` on the six cases
  * `mc_run63.sh OUTDIR` - `mc_release_early.exs` on the six cases
  * `mc_run64.sh OUTDIR` - `mc_split.exs` on the dense models
  * `mc_run60.sh OUTDIR` - one start against three, with and without a budget
  * `mc_run41.sh`, `mc_run45.sh`, `mc_run47.sh` - earlier runs over the six
    cases, the starting cuts, and XLA's own settings

The six cases are `gelu 8 1024 32768`, `relu 8 1024 32768` and
`encoder 4 512 64` on CUDA, and `gelu 8 1024 4096`, `relu 8 1024 4096` and
`encoder 4 256 32` on host. On CUDA pass
`XLA_FLAGS=--xla_gpu_autotune_level=0`, or the memory varies between
compilations.

## JAX

Two findings about XLA, checked against the XLA of a JAX nightly
(0.12.3.dev20261223, CUDA 13 wheels).

    uv venv --python 3.12 venv
    uv pip install --python venv/bin/python "jax[cuda13]"
    uv pip install --python venv/bin/python --pre -U --no-deps \
      jax jaxlib jax-cuda13-plugin jax-cuda13-pjrt \
      --index-url https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/

  * `jax/dense.py relu 8 1024 32768` - XLA's rematerialization pass raises
    the memory of the plain gradient. With
    `XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_memory_limit_slop_factor=3"`
    it takes 2030.0 MB against 1224.7 MB by default, and XLA warns that it
    "only reduced to 2.03GiB, down from 1.17GiB originally".
  * `jax/remat_increase.py 28 1024 262144` - the same without running the
    program, so it can be larger than the device. With
    `XLA_FLAGS=--xla_gpu_autotune_level=0` and the default limit it takes
    56336 MiB, and 29712 MiB with
    `--xla_disable_hlo_passes=rematerialization` added. With the autotuner on
    the figures change from one compilation to the next at this size.
  * `jax/schedule.py DUMP.txt` - lists the scheduled program of a dump made
    with `--xla_dump_to=DIR --xla_dump_hlo_as_text
    --xla_dump_hlo_pass_re=remat`, with the memory live at each instruction.
  * `drafts/xla_rematerialization_raises_memory.md` - a report of the first
    finding, not posted.
  * `jax/load.py jax/programs/*.mlir` - compiles the programs of
    `mc_export.exs`. They compute the same and differ by barriers that fix an
    order: 1275.1 MB untied, 889.2 MB with the value tied, 708.8 MB with both
    ties, so the scheduler passes over an order that takes less.
  * `jax/gelu_kept_sums.py 3 1024 32768 1 tuple` - the second finding in
    JAX alone, written after the program of `mc_export.exs`: 822.1 MB, and
    553.6 MB with the value tied. It shows when the gradients of the layers
    are separate outputs or are added, and not when they are stacked.
  * `jax/gelu_order.py`, `jax/gelu_recompute.py` and
    `jax/gelu_checkpoint.py` - three programs written by hand that do not
    show the second finding.

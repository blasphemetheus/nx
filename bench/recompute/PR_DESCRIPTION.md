Prototype, not for upstream as is. It tries the min-cut rematerialization of functorch's AOTAutograd ([post](https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467), [code at the time](https://github.com/pytorch/functorch/blob/48eec0a05bb169cd9e4b699dc191670d47ee61ca/functorch/_src/aot_autograd.py#L178), [code today](https://github.com/pytorch/pytorch/blob/a99b8ea04a22f29c4f7c7aae989a8f5623e4c21c/torch/_functorch/partitioners.py#L2700)) on Nx expressions.

This description gives the state of the branch. The experiments that led to it, with their tables, are in [`bench/recompute/HISTORY.md`](https://github.com/blasphemetheus/nx/blob/exp/min-cut-recompute/bench/recompute/HISTORY.md), which is the earlier description unchanged.

## What it does

`Nx.Defn.Recompute.value_and_grad/3` returns what `Nx.Defn.value_and_grad/2` returns. Between building the gradient and handing the expression to the compiler it:

1. finds the operations that depend on the seed of the backward pass,
2. collects the results those operations read from the rest of the expression,
3. runs a minimum cut to choose which of them to keep: inputs cost nothing, any other result costs its size in bytes, and operations that must not run twice are tied to the source,
4. copies everything else for the backward pass and ties the copies with `metadata barrier: true` nodes, so the compiler computes them again instead of holding the originals.

By default element-wise operations and reductions may be computed again, and `dot`, `conv` and anything with a scope or a side effect may not. There is no compiler or evaluator change.

## Differences from the PyTorch version

* One program instead of a forward and a backward function, so "saved" is enforced with barrier nodes.
* A result that is not an input costs its size once. The goal here is memory held, not memory moved.
* `while`, `cond`, blocks and `fun` are opaque and never computed again.
* The heuristics of the PyTorch partitioner (the bans on what the backward pass materializes and on reductions, recomputing views, the distance weight) were ported, measured and removed. None helped on these models.

## Options

* `:recompute_price` puts a price on computing an operation again in place of forbidding it, so a `dot` can be computed again when that is worth it.
* `:whole_recomputations` keeps an element-wise result only when its operation reads a `dot` or `conv`.
* `:copies` is `:shared` (one copy of a recomputed result), `:per_reader`, or `:auto` (shared for `dot` and `conv`, per reader for the rest).
* `:memory_budget` drops kept results after the cut until an estimate of the peak fits.
* `:tie_value` and `:tie_gradients` add barriers that fix the order the compiler runs the gradient in. With `:mark` in place of `true` they add a mark that the compiler acts on.
* `keep/1` and `recompute/1` mark a result inside `defn` that the cut always or never keeps.

Which combination takes the least memory differs from one function and one compiler to the next, and the planner's estimate does not tell them apart: on dense + GELU on CUDA, eight plans with the same estimate of 541 MB measure from 696 to 1237 MB. So the choice is measured:

* `candidates/3` lists plans worth measuring.
* `search/3` calls a `:measure` function given by the caller on up to eight of them and keeps the best. With EXLA the function compiles the gradient and reads `EXLA.Executable.memory_stats/1`, which does not run it. `Nx.Defn.Recompute` knows nothing of a compiler.
* With a `:memory_budget` the search keeps the candidate that fits and computes the least again. An optional `:time` function is called only on the candidates the memory leaves to choose from.

## Measurements

Gradient of the sum of the output with respect to all weights, f32. Memory is XLA's temporary allocation. Dense models have 8 layers of width 1024, with a batch of 4096 on the host and 32768 on CUDA. The encoder has 4 layers, sequence 128, and width 256 with batch 32 on the host, width 512 with batch 64 on CUDA. CUDA is an RTX 5090 with `XLA_FLAGS=--xla_gpu_autotune_level=0`, for the reason given under "Two findings in XLA".

| | plain | default cut | search, least memory |
| --- | --- | --- | --- |
| CUDA dense + GELU | 2030.0 MB, 75 ms | 1359.0 MB | 696.3 MB, 85 ms |
| CUDA dense + ReLU | 1224.7 MB, 73 ms | 1224.7 MB | 692.1 MB, 78 ms |
| CUDA encoder | 1330.6 MB, 58 ms | 978.3 MB | 306.2 MB, 69 ms |
| host dense + GELU | 432.0 MB | 213.9 MB | 121.6 MB |
| host dense + ReLU | 281.0 MB | 180.4 MB | 92.3 MB |
| host encoder | 641.1 MB | 376.9 MB | 134.4 MB |

* The default cut is within 4 ms of plain on five cases. The host encoder takes 164 ms against 146 ms.
* The search without a budget leaves between 21% and 57% of the plain memory, for 5 to 11 ms more on CUDA. It equals or beats the least memory found by hand on the six cases.
* Under a budget of 60% of plain, the 12 searches of `mc_run66.sh` (six cases, with a time function and without) returned a gradient that fits. Without a time function the gradient found is within 6 ms of the one found with it, and the search takes 0.7 to 5 s on the host where the timed one takes 8 to 22 s. Among the plans that fit it takes the one that computes the least again, then the least memory. It used to take an untied plan before one with less memory, on the ground that tying cost time, which was the defect described under "The ties as an EXLA option"; the change moved one of the six searches, by 3 MB. The next point was measured before that defect was removed.
* The search starts from three cuts: the default, a `:recompute_price` of 0.003, and that price with `:whole_recomputations`. Against the default alone it changes three of twelve searches, all for the better: the host encoder goes from 145.4 MB at 189 ms to 138.6 MB at 161 ms, the CUDA encoder under a budget from 747.6 MB at 71 ms to 725.8 MB at 62 ms, and host dense + ReLU under a budget from 163.6 to 155.2 MB.
* A search costs the compiler's time for each candidate, and the three starts mean 8 to 16 candidates where one start measured 6 to 8. Without a budget it now takes 0.6 to 3.4 s on the host, 9 s on the dense models on CUDA and 28 s on the CUDA encoder.
* Gradients against plain: within 1.5e-7 relative on the host; on CUDA identical on the dense models and 9e-6 relative on the encoder at the default precision.

## Two findings in XLA

The ties, and part of what the search does, work around the order XLA runs instructions in. Both causes reproduce in JAX with no Nx involved and are reported:

* [openxla/xla#56206](https://github.com/openxla/xla/issues/56206): the rematerialization pass of the GPU compiler, which runs when a program is over a memory limit, can leave it using nearly twice the memory. It recomputes small results late and holds their large operands until then. On the plain gradient of dense + ReLU it gives 2030.0 MB where the program had 1224.7 MB, so it does not stand in for this planner.
* [openxla/xla#56210](https://github.com/openxla/xla/issues/56210): the memory scheduler leaves a small product to the end when one of its operands has to be made first, and holds the other operand until then. On the plain gradient of dense + ReLU at a batch of 262144 this happens when the autotuner picks cuBLAS for the weight gradients: about 7220 MiB in three compilations of four against 5180 MiB in the other. `:tie_value` and `:tie_gradients` force the order the scheduler passes over.

The second explains the variation between compilations seen on CUDA through this work. The autotuner picks a matmul kernel by timing, the choice changes which element-wise operations are merged into the product, and that changes what the scheduler has to order. With the autotuner off, two compilations of each case give the same program, which is why the tables use that setting. It is not the program a user gets by default.

XLA's host client schedules breadth-first unless `xla_cpu_scheduler_type` asks for the memory-optimized order. That order helps the plain encoder by 20% and makes the encoder under the search 28% worse.

## The ties as an EXLA option

The ties work around the order of one compiler, so the branch also has them in EXLA, with no knowledge of gradients. `EXLA.jit(fun, release_early: kinds)` runs `EXLA.Defn.ReleaseEarly` on the expression before it is lowered. The pass finds the operations whose result is smaller than something they read, and makes the other readers of that read it through a barrier shared with the small result. There are three kinds:

* `:products` covers `dot` and `conv`, which is the weight gradient of a layer. What a product reads is its operands and the reshapes, transposes, slices and broadcasts between it and them, so an operation that reads the same view waits too. An element-wise reader is left alone, since a barrier would put its operand in memory.
* `:outputs` covers the value of a loss. An output of the program that is smaller than what it is computed from is finished before anything it does not need is started.
* `:reductions` makes the other readers of what a reduction starts from wait for it. It was the first attempt at the value of a loss and does not work as one: in a plan that computes results again the gradient reads copies, so nothing reads what the loss reads.

Building it showed what `:tie_gradients` of the planner did, which was three things:

1. It made a later reader wait for the gradient of the weights. This is the tie.
2. It rewrote the gradients of the weights first. A `dot` computed again is shared between its readers, and the copy is made for the reader rewritten first, behind a barrier with what that reader waits for. Rewritten later, the gradient of the weights reads a copy that already waits for the reader it should run before, and no tie can then put it first.
3. It put a barrier around every operand of the gradient that had nothing to wait for. Such a barrier orders nothing and keeps the compiler from merging the operations on either side.

The third was a defect and is removed. `tie_gradients: true` now does the first two.

### Marks in place of ties

The second point is a decision about where a result is computed again, which is the planner's. The first is a way around one compiler. So the planner can also leave the ties out and say what it knows: `tie_gradients: :mark` and `tie_value: :mark` wrap the gradient of each weight, and the value, in a metadata node that says the result is to be computed as early as its operands allow. The planner still rewrites the gradients of the weights first.

EXLA acts on the marks without an option (`release_early:` defaults to `[:marks]`): a marked product is held to the rule of `:products` and any other marked result to the rule of `:outputs`. An expression without marks is returned after one walk. The evaluator ignores the marks, as it does the barriers.

The plan the search finds, with each way of ordering it, in MB:

| | no ties | planner ties gradients | planner ties both | planner marks both, compiler ignores them | planner marks gradients | planner marks both | no marks, EXLA `:products` and `:outputs` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CUDA dense + GELU | 1275.1 | 696.3 | 696.3 | 1409.3 | 696.3 | 696.3 | 851.4 |
| CUDA dense + ReLU | 755.0 | 692.1 | 692.1 | 755.0 | 692.1 | 692.1 | 717.2 |
| CUDA encoder | 553.6 | 380.6 | 306.2 | 654.3 | 314.6 | 310.4 | 324.0 |
| host dense + GELU | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 |
| host dense + ReLU | 104.9 | 92.3 | 92.3 | 104.9 | 92.3 | 92.3 | 104.9 |
| host encoder | 140.7 | 134.4 | 134.4 | 134.4 | 126.0 | 123.9 | 138.6 |

* With marks and no tie from Nx, four cases equal the planner's two ties, the host encoder takes 8% less, and the CUDA encoder takes 1.4% more (310.4 MB against 306.2 MB). Time is within 4 ms on every case.
* A compiler that reorders and ignores the marks is worse off than with no ties on two cases (1409.3 MB against 1275.1 MB, 654.3 MB against 553.6 MB), because the planner has ordered its rewrite for a tie that does not come.
* Without the planner's order EXLA does not reach it by detection alone (851.4 MB against 696.3 MB on dense + GELU).
* The marks reach the same figures as `tie_gradients: :order` with `release_early: [:products, :outputs]`, which finds the products and the value by itself.
* Without the barriers of the third point, tying the gradients no longer costs time on CUDA (85 ms tied and untied on dense + GELU, where it was 94 ms) and no longer doubles the memory of the dense models on the host (255.9 MB before).
* On the plain gradient `release_early: [:products]` changed little when measured before the views were added: 2030.0 to 2017.5 MB, 1224.7 to 1212.2 MB, and nothing on the encoder.

The table ties one plan in each way. `search/3` takes the ways of tying its candidates as `:ties`, and with marks in place of ties (`TIES=marks` with `mc_run61.sh`) it picks its own plan:

| | search with ties | search with marks |
| --- | --- | --- |
| CUDA dense + GELU | 696.3 MB | 696.3 MB |
| CUDA dense + ReLU | 692.1 MB | 692.1 MB |
| CUDA encoder | 306.2 MB, 64 ms | 297.8 MB, 67 ms |
| host dense + GELU | 121.6 MB | 121.6 MB |
| host dense + ReLU | 92.3 MB | 92.3 MB |
| host encoder | 134.4 MB | 123.9 MB |

The search with marks takes longer on the encoders, 42 s against 28 s on CUDA and 12.6 s against 3.4 s on the host, because the pass in EXLA is slow on a large expression: for each operation it asks whether it is computed from a parameter by walking everything under it.

`mc_ties.exs` and `mc_run65.sh` give the first table, `mc_release_early.exs` and `mc_run63.sh` the plain gradient.

## Two programs in place of one

`mc_split.exs` computes the gradient of the dense models as PyTorch does: a forward program that returns the loss and the result of each `dot`, and a backward program that takes those. It keeps what the default cut keeps, and the order between the two is fixed by running one after the other.

| | plain | default cut | two programs |
| --- | --- | --- | --- |
| CUDA dense + GELU | 2030.0 MB, 73 ms | 1359.0 MB, 77 ms | 1593.8 MB, 76 ms |
| CUDA dense + ReLU | 1224.7 MB, 74 ms | 1224.7 MB, 74 ms | 1459.6 MB, 74 ms |
| host dense + GELU | 432.0 MB, 119 ms | 213.9 MB, 113 ms | 415.2 MB, 126 ms |
| host dense + ReLU | 281.0 MB, 105 ms | 180.4 MB, 101 ms | 297.8 MB, 113 ms |

Two programs take more than one in the four cases. What is kept is an argument of the backward program and is held for the whole of it (1073.7 MB on CUDA), where one program releases each kept result once the gradient is past its layer. It was not built for the encoder.

## Reproducing

[`bench/recompute/`](https://github.com/blasphemetheus/nx/tree/exp/min-cut-recompute/bench/recompute) has the benchmark scripts, the JAX programs behind the two reports, a script that lists the schedule of an XLA dump with the memory live at each instruction, and a README with the figure each one gives.

## Not done

* Without a budget the search follows the start whose lowest estimate measures least, and of each estimate it measures two candidates, both with per-reader copies. A candidate with shared copies, or in a start that measures badly at its lowest estimate, is not reached. Before the barriers were taken out of `:tie_gradients` this missed a plan of 397.7 MB on the CUDA encoder, where the search now finds 306.2 MB; the candidates were not all measured again.
* Following the second best start as well was tried and taken out: it changed no result on the six cases and added three measurements on each dense model and on the CUDA encoder (`mc_run61.sh`).
* The three starts cost more measurements on the dense models for the same result in five of six searches.
* A gradient taken inside another one raises when one of its variables is a tensor that is not an expression. `Nx.Defn.value_and_grad/2` raises there too, on main as well, so the tests of higher-order gradients pass every variable through the outer gradient.
* The search ties by default and marks only when given `:ties`. The planner's ties are still in Nx.
* On one plan of the CUDA encoder the marks take 1.4% more than the ties, and the cause is not known. The planner puts the first operation of the gradient behind the value, and EXLA puts what reads the start of the other work behind it.
* The pass in EXLA walks the expression again for each operation it considers, which shows in the search time on the encoders.
* The order of the rewrite is only right when something then ties, so a compiler that reorders a program and ignores the marks loses memory to them. Whether the planner should ask the compiler (`Nx.Defn.Compiler.current/0` gives it while a function is traced) is open.
* Acting on marks by default costs every EXLA compilation one walk of its expression. The cost was not measured.
* Three models is a small sample, and none has separate weights per layer.
* Under the evaluator the barrier does nothing, so results are both held and computed again.
* The entry point is a separate function. Where it should live (an option of `grad`, a compiler option, inside a checkpoint region) is open, and so is whether the ties belong in Nx once XLA's order is fixed.

## Tests

43 tests in `nx/test/nx/defn/recompute_test.exs`: the minimum cut on small graphs, plans, each option, the tags, the budget, the search, and gradients equal to `Nx.Defn.value_and_grad/2`, including with vectorized variables and inputs, with an `io_call` that has to run once, and for a gradient of the gradient in both directions. 8 tests in `exla/test/exla/defn/recompute_test.exs` on the host and CUDA clients, covering `cond`, `while`, vectorized variables and inputs, an `io_call` and a second derivative. 7 tests in `exla/test/exla/defn/release_early_test.exs` on the same two clients.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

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
* `:tie_value` and `:tie_gradients` add barriers that fix the order the compiler runs the gradient in.
* `keep/1` and `recompute/1` mark a result inside `defn` that the cut always or never keeps.

Which combination takes the least memory differs from one function and one compiler to the next, and the planner's estimate does not tell them apart: on dense + GELU on CUDA, eight plans with the same estimate of 541 MB measure from 696 to 1237 MB. So the choice is measured:

* `candidates/3` lists plans worth measuring.
* `search/3` calls a `:measure` function given by the caller on up to eight of them and keeps the best. With EXLA the function compiles the gradient and reads `EXLA.Executable.memory_stats/1`, which does not run it. `Nx.Defn.Recompute` knows nothing of a compiler.
* With a `:memory_budget` the search keeps the candidate that fits and computes the least again. An optional `:time` function is called only on the candidates the memory leaves to choose from.

## Measurements

Gradient of the sum of the output with respect to all weights, f32. Memory is XLA's temporary allocation. Dense models have 8 layers of width 1024, with a batch of 4096 on the host and 32768 on CUDA. The encoder has 4 layers, sequence 128, and width 256 with batch 32 on the host, width 512 with batch 64 on CUDA. CUDA is an RTX 5090 with `XLA_FLAGS=--xla_gpu_autotune_level=0`, for the reason given under "Two findings in XLA".

| | plain | default cut | search, least memory |
| --- | --- | --- | --- |
| CUDA dense + GELU | 2030.0 MB, 70 ms | 1359.0 MB | 696.3 MB, 88 ms |
| CUDA dense + ReLU | 1224.7 MB, 69 ms | 1224.7 MB | 692.1 MB, 74 ms |
| CUDA encoder | 1330.6 MB, 55 ms | 978.3 MB | 419.4 MB, 67 ms |
| host dense + GELU | 432.0 MB | 213.9 MB | 121.6 MB |
| host dense + ReLU | 281.0 MB | 180.4 MB | 104.9 MB |
| host encoder | 641.1 MB | 376.9 MB | 138.6 MB |

* The default cut is within 4 ms of plain on five cases. The host encoder takes 164 ms against 146 ms.
* The search without a budget leaves between 22% and 56% of the plain memory, for 5 to 18 ms more on CUDA. It equals or beats the least memory found by hand on five of the six cases; the CUDA encoder is the exception, under "Not done".
* Under a budget, 24 of 24 searches returned a gradient that fits. Without a time function the gradient found is within 5 ms of the one found with it.
* The search starts from three cuts: the default, a `:recompute_price` of 0.003, and that price with `:whole_recomputations`. Against the default alone it changes three of twelve searches, all for the better: the host encoder goes from 145.4 MB at 189 ms to 138.6 MB at 161 ms, the CUDA encoder under a budget from 747.6 MB at 71 ms to 725.8 MB at 62 ms, and host dense + ReLU under a budget from 163.6 to 155.2 MB.
* A search costs the compiler's time for each candidate, and the three starts mean 8 to 16 candidates where one start measured 6 to 8: 0.8 to 6 s on the host, 9 to 13 s on the dense models on CUDA, and 36 to 42 s on the CUDA encoder against 23 to 25 s from one start.
* Gradients against plain: within 1.5e-7 relative on the host; on CUDA identical on the dense models and 9e-6 relative on the encoder at the default precision.

## Two findings in XLA

The ties, and part of what the search does, work around the order XLA runs instructions in. Both causes reproduce in JAX with no Nx involved and are reported:

* [openxla/xla#56206](https://github.com/openxla/xla/issues/56206): the rematerialization pass of the GPU compiler, which runs when a program is over a memory limit, can leave it using nearly twice the memory. It recomputes small results late and holds their large operands until then. On the plain gradient of dense + ReLU it gives 2030.0 MB where the program had 1224.7 MB, so it does not stand in for this planner.
* [openxla/xla#56210](https://github.com/openxla/xla/issues/56210): the memory scheduler leaves a small product to the end when one of its operands has to be made first, and holds the other operand until then. On the plain gradient of dense + ReLU at a batch of 262144 this happens when the autotuner picks cuBLAS for the weight gradients: about 7220 MiB in three compilations of four against 5180 MiB in the other. `:tie_value` and `:tie_gradients` force the order the scheduler passes over.

The second explains the variation between compilations seen on CUDA through this work. The autotuner picks a matmul kernel by timing, the choice changes which element-wise operations are merged into the product, and that changes what the scheduler has to order. With the autotuner off, two compilations of each case give the same program, which is why the tables use that setting. It is not the program a user gets by default.

XLA's host client schedules breadth-first unless `xla_cpu_scheduler_type` asks for the memory-optimized order. That order helps the plain encoder by 20% and makes the encoder under the search 28% worse.

## The ties as an EXLA option

The ties work around the order of one compiler, so the branch also has them in EXLA, with no knowledge of gradients. `EXLA.jit(fun, release_early: kinds)` runs `EXLA.Defn.ReleaseEarly` on the expression before it is lowered. The pass finds the operations whose result is smaller than something they read, and makes the other readers of that read it through a barrier shared with the small result. `:products` covers `dot` and `conv`, which is the weight gradient of a layer, and `:reductions` covers the value of a loss. With `:products` an element-wise reader is left alone, and with `:all_products` it waits too.

The plan the search finds, with the ties of the planner taken out and those of EXLA in their place. CUDA, MB:

| | no ties | `:products` | `:all_products` | `:reductions` | both | the planner's ties |
| --- | --- | --- | --- | --- | --- | --- |
| dense + GELU | 1275.1 | 830.5 | 830.5 | 889.2 | 830.5 | 696.3 |
| dense + ReLU | 755.0 | 717.2 | 696.3 | 755.0 | 717.2 | 692.1 |
| encoder | 520.1 | 425.7 | 425.7 | 570.4 | 425.7 | 419.4 |

* `:products` gives what `:tie_gradients` gives alone on dense + GELU (830.5 MB), at 82 ms against 92 ms. `:reductions` gives what `:tie_value` gives alone there (889.2 MB).
* The two together do not reach what the two ties of the planner reach together on dense + GELU. The difference is 134 MB, one activation. Leaving element-wise readers alone was tried as the cause and is not it.
* On the encoder, `:tie_value` from the planner with `:products` from EXLA gives 329.3 MB, under the 419.4 MB of the search and under every plan measured before.
* On the plain gradient it changes little: 2030.0 to 2017.5 MB, 1224.7 to 1212.2 MB, and nothing on the encoder.
* On the host it is of no use. The dense models do not change, `:reductions` takes the plain encoder from 641.1 to 725.5 MB and from 154 to 220 ms, and `:all_products` takes the untied plan of the encoder from 140.7 to 187.1 MB.

The options `:tie_value` and `:tie_gradients` are still in `Nx.Defn.Recompute`. `mc_release_early.exs` and `mc_run63.sh` give these figures.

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

* Without a budget the search follows the start whose lowest estimate measures least, and of each estimate it measures two candidates, both with per-reader copies. On the CUDA encoder it ends at 419.4 MB. Of the 60 candidates of the price start one takes 397.7 MB: shared copies with the value tied, at the second lowest estimate. The search does not reach it, because that start measures third of the three and because the candidate is not one of the two measured. The next best of that start takes 432.2 MB.
* Following the second best start as well was tried and taken out: it changed no result on the six cases and added three measurements on each dense model and on the CUDA encoder (`mc_run61.sh`).
* The three starts cost more measurements on the dense models for the same result in five of six searches.
* A gradient taken inside another one raises when one of its variables is a tensor that is not an expression. `Nx.Defn.value_and_grad/2` raises there too, on main as well, so the tests of higher-order gradients pass every variable through the outer gradient.
* Why `:products` and `:reductions` of EXLA do not add up on dense + GELU, and whether `:tie_value` can leave Nx as `:tie_gradients` can.
* Three models is a small sample, and none has separate weights per layer.
* Under the evaluator the barrier does nothing, so results are both held and computed again.
* The entry point is a separate function. Where it should live (an option of `grad`, a compiler option, inside a checkpoint region) is open, and so is whether the ties belong in Nx once XLA's order is fixed.

## Tests

42 tests in `nx/test/nx/defn/recompute_test.exs`: the minimum cut on small graphs, plans, each option, the tags, the budget, the search, and gradients equal to `Nx.Defn.value_and_grad/2`, including with vectorized variables and inputs, with an `io_call` that has to run once, and for a gradient of the gradient in both directions. 8 tests in `exla/test/exla/defn/recompute_test.exs` on the host and CUDA clients, covering `cond`, `while`, vectorized variables and inputs, an `io_call` and a second derivative. 5 tests in `exla/test/exla/defn/release_early_test.exs` on the same two clients.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

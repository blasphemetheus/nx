Prototype, not for upstream as is. It tries the min-cut rematerialization of functorch's AOTAutograd ([post](https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467), [code at the time](https://github.com/pytorch/functorch/blob/48eec0a05bb169cd9e4b699dc191670d47ee61ca/functorch/_src/aot_autograd.py#L178), [code today](https://github.com/pytorch/pytorch/blob/a99b8ea04a22f29c4f7c7aae989a8f5623e4c21c/torch/_functorch/partitioners.py#L2700)) on Nx expressions.

This description gives the state of the branch. The experiments that led to it, with their tables, are in [`bench/recompute/HISTORY.md`](https://github.com/blasphemetheus/nx/blob/exp/min-cut-recompute/bench/recompute/HISTORY.md), which is the earlier description unchanged.

## What it does

`Nx.Defn.Recompute.value_and_grad/3` returns what `Nx.Defn.value_and_grad/2` returns. Between building the gradient and handing the expression to the compiler it:

1. finds the operations that depend on the seed of the backward pass,
2. collects the results those operations read from the rest of the expression,
3. runs a minimum cut to choose which of them to keep: inputs cost nothing, any other result costs its size in bytes, and operations that must not run twice are tied to the source,
4. copies everything else for the backward pass and ties the copies with `metadata barrier: true` nodes, so the compiler computes them again instead of holding the originals.

By default element-wise operations and reductions may be computed again, and `dot`, `conv` and anything with a scope or a side effect may not.

In PyTorch the same cut saves memory and often time, because it reduces what crosses from the forward function to the backward one. Nx compiles the gradient as one program, so here it is a trade: less memory for the time of computing some results twice.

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
* `:mark_value` and `:mark_gradients` mark the value, and the gradient of each weight, as results to compute early. They default to asking the compiler whether it acts on such marks. See "Marks" below.
* `keep/1` and `recompute/1` mark a result inside `defn` that the cut always or never keeps.

Which combination takes the least memory differs from one function and one compiler to the next, and the planner's estimate does not tell them apart: on dense + GELU on CUDA, eight plans with the same estimate of 541 MB measure from 696 to 1237 MB. So the choice is measured:

* `candidates/3` lists plans worth measuring.
* `search/3` calls a `:measure` function given by the caller on up to eight of them and keeps the best. With EXLA the function compiles the gradient and reads `EXLA.Executable.memory_stats/1`, which does not run it. `Nx.Defn.Recompute` knows nothing of a compiler.
* With a `:memory_budget` the search keeps the candidate that fits and computes the least again. An optional `:time` function is called only on the candidates the memory leaves to choose from.

## Measurements

Gradient of the sum of the output with respect to all weights, f32. Memory is XLA's temporary allocation. Dense models have 8 layers of width 1024, with a batch of 4096 on the host and 32768 on CUDA. The encoder has 4 layers, sequence 128, and width 256 with batch 32 on the host, width 512 with batch 64 on CUDA. CUDA is an RTX 5090 with `XLA_FLAGS=--xla_gpu_autotune_level=0`, for the reason given under "Two findings in XLA".

| | plain | no options | search, least memory | search, budget of 60% of plain |
| --- | --- | --- | --- | --- |
| CUDA dense + GELU | 2030.0 MB, 70 ms | 1212.2 MB, 73 ms | 696.3 MB, 79 ms | 1212.2 MB, 73 ms |
| CUDA dense + ReLU | 1224.7 MB, 68 ms | 1212.2 MB, 70 ms | 692.1 MB, 73 ms | 696.3 MB, 74 ms |
| CUDA encoder | 1330.6 MB, 54 ms | 915.4 MB, 59 ms | 297.8 MB, 65 ms | 674.5 MB, 57 ms |
| host dense + GELU | 432.0 MB, 128 ms | 213.9 MB, 125 ms | 121.6 MB, 121 ms | 213.9 MB, 123 ms |
| host dense + ReLU | 281.0 MB, 110 ms | 180.4 MB, 111 ms | 92.3 MB, 120 ms | 155.2 MB, 105 ms |
| host encoder | 641.1 MB, 153 ms | 373.0 MB, 170 ms | 123.9 MB, 151 ms | 314.0 MB, 154 ms |

Each column's time is against the plain time of its own run, which varies by a few ms between runs. The budget column is the search without a time function.

* The search without a budget leaves between 19% and 57% of the plain memory. On CUDA it costs 5 to 11 ms. On the host it is within 3 ms of plain on the encoder, 8 ms faster on dense + GELU and 10 ms slower on dense + ReLU.
* Without options the planner saves little on dense + ReLU on CUDA (1212.2 MB against 1224.7 MB). The plan that takes 692.1 MB there is one the search finds.
* Under a budget of 60% of plain, the 12 searches of `mc_run66.sh` (six cases, with a time function and without) returned a gradient that fits. Without a time function the gradient found is within 7 ms of the one found with it, and the search takes 0.7 to 4.9 s on the host where the timed one takes 8 to 22 s. Among the plans that fit it takes the one that computes the least again, then the least memory.
* The search starts from three cuts: the default, a `:recompute_price` of 0.003, and that price with `:whole_recomputations`. Against the default alone (`STARTS=one`) it changes 7 of the 18 searches, none for the worse. Without a budget the CUDA encoder goes from 338.7 to 297.8 MB and the host encoder from 137.1 to 123.9 MB. Under a budget with a time function the host encoder goes from 343.4 MB at 155 ms to 190.0 MB at 147 ms.
* A search costs the compiler's time for each candidate, and the three starts mean 8 to 16 candidates where one start measured 6 to 8. Without a budget it takes 0.7 to 3.5 s on the host, 9 s on the dense models on CUDA and 28 s on the CUDA encoder.
* Gradients against plain: within 4e-7 relative on the host; on CUDA identical on the dense models and 9e-6 relative on the encoder at the default precision.

## Two findings in XLA

The marks, and part of what the search does, work around the order XLA runs instructions in. Both causes reproduce in JAX with no Nx involved and are reported:

* [openxla/xla#56206](https://github.com/openxla/xla/issues/56206): the rematerialization pass of the GPU compiler, which runs when a program is over a memory limit, can leave it using nearly twice the memory. It recomputes small results late and holds their large operands until then. On the plain gradient of dense + ReLU it gives 2030.0 MB where the program had 1224.7 MB, so it does not stand in for this planner.
* [openxla/xla#56210](https://github.com/openxla/xla/issues/56210): the memory scheduler leaves a small product to the end when one of its operands has to be made first, and holds the other operand until then. On the plain gradient of dense + ReLU at a batch of 262144 this happens when the autotuner picks cuBLAS for the weight gradients: about 7220 MiB in three compilations of four against 5180 MiB in the other. The marks have EXLA force the order the scheduler passes over.

The second explains the variation between compilations seen on CUDA through this work. The autotuner picks a matmul kernel by timing, the choice changes which element-wise operations are merged into the product, and that changes what the scheduler has to order. With the autotuner off, two compilations of each case give the same program, which is why the tables use that setting. It is not the program a user gets by default.

XLA's host client schedules breadth-first unless `xla_cpu_scheduler_type` asks for the memory-optimized order. That order helps the plain encoder by 20% and makes the encoder under the search 28% worse.

## Marks

A compiler that orders a program itself can leave a small result for last and hold what it reads until then. Two results of a gradient are of that kind: the value of the function, and the gradient of the weights of a layer, which is a product of two activations each many times its size. The planner knows which they are. Making the compiler run them first is a way around one compiler. So the two are split.

**Nx** marks a result by wrapping it in `Nx.Defn.Expr.metadata/2` with `early: true`. The planner marks the value and the gradient of each weight. It also rewrites the gradients of the weights before the other readers of what they read, so that a result computed again and shared with a later reader is made for the gradient of the weights. This order is only right when something then makes the later reader wait.

**The compiler** says whether it acts on marks. `Nx.Defn.Compiler` has an optional callback `__early__/1`, which is given the compiler's options, and `early?/0`, which asks the compiler a function is being traced for. The planner marks when the answer is yes, which is what `mark_value: :auto` and `mark_gradients: :auto`, the defaults, mean.

**EXLA** answers yes and runs `EXLA.Defn.ReleaseEarly` on the expression before it is lowered. For a marked `dot` or `conv`, every other reader of what it reads, or of a reshape, transpose, slice or broadcast between the two, reads it through a barrier shared with the product. An element-wise reader is left alone, since a barrier would put its operand in memory. For any other marked result, what the result does not need waits for it. The pass has no knowledge of gradients. `release_early: false` turns it off, and the planner then does not mark. An expression without marks is returned after one walk, which takes 0.17 ms for the 697 operations of the plain encoder gradient.

The evaluator runs a program in the order it is written and has no such callback.

The plan the search finds, with each choice of marks, in MB:

| | no marks | value marked | gradients marked | both marked | both marked, EXLA not acting | default, EXLA not acting | no marks, EXLA finds products and outputs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CUDA dense + GELU | 1275.1 | 889.2 | 696.3 | 696.3 | 1409.3 | 1275.1 | 851.4 |
| CUDA dense + ReLU | 755.0 | 755.0 | 692.1 | 692.1 | 755.0 | 755.0 | 717.2 |
| CUDA encoder | 553.6 | 536.9 | 308.3 | 297.8 | 654.3 | 553.6 | 333.4 |
| host dense + GELU | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 |
| host dense + ReLU | 104.9 | 104.9 | 92.3 | 92.3 | 104.9 | 104.9 | 104.9 |
| host encoder | 140.7 | 138.6 | 126.0 | 123.9 | 134.4 | 140.7 | 138.6 |

* The marks are worth 8% to 46% of the memory of the plan on five cases and nothing on host dense + GELU. Time is within 8 ms of the unmarked plan on every case.
* A compiler that orders a program itself and does not act on the marks is worse off with them on two cases (1409.3 MB against 1275.1 MB, 654.3 MB against 553.6 MB), because the planner has ordered its rewrite for a wait that does not come. This is what asking the compiler avoids: with the default and EXLA not acting, the plan takes what it takes with no marks.
* EXLA can also look for small products and small outputs by itself (`release_early: [:products, :outputs]`). Without the planner's marks and its order it does not reach the same figures (851.4 MB against 696.3 MB on dense + GELU).
* On the plain gradient, which has no marks, the default changes nothing. Looking for products by itself changes little (2030.0 to 2017.5 MB and 1224.7 to 1212.2 MB on the dense models on CUDA, nothing on the other four), and looking for outputs raises the memory on five of the six cases (2030.0 to 2281.7 MB on CUDA dense + GELU), so neither is on by default.

The planner used to order the gradient itself, with barriers. How that was moved to EXLA, and what was tried on the way, is in `HISTORY.md` under "From ties in the planner to marks".

`mc_ties.exs` and `mc_run65.sh` give the table, `mc_release_early.exs` and `mc_run63.sh` the plain gradient.

## As a compiler option

`Nx.Defn.Recompute.value_and_grad/3` has to be called in place of `Nx.Defn.value_and_grad/2`, which code that takes gradients for its caller does not do. So the plan is also a compiler option: with `recompute: true`, or `recompute: options`, every gradient of the function being compiled goes through the planner.

    step = fn params, batch ->
      {loss, grads} = Nx.Defn.value_and_grad(params, &loss(&1, batch))
      {loss, update(params, grads)}
    end

    EXLA.jit(step, recompute: true)

    found = EXLA.Defn.Recompute.search(step, [params, batch])
    EXLA.jit(step, recompute: found.options)

* `Nx.Defn.Compiler` keeps the options of the compilation next to the compiler while a function is traced, and `Nx.Defn.Grad` reads `:recompute` from them. It works with any compiler, gradients inside gradients and gradients with a transform included. EXLA only adds the option to the keys of its caches.
* `EXLA.Defn.Recompute.search/3` traces the function once to list the candidates, compiles each to measure it, and keeps what it found for the next call with the same function, shapes and options. This is where the search of `Nx.Defn.Recompute` gets its `:measure` function: the loop and the candidates stay in Nx.

A step of gradient descent written with `Nx.Defn.value_and_grad/2` (`mc_step.exs`):

| | plain | `recompute: true` | `search/3` | search takes |
| --- | --- | --- | --- | --- |
| CUDA dense + GELU | 2030.0 MB, 64 ms | 1212.2 MB, 65 ms | 696.3 MB, 72 ms | 9.0 s |
| CUDA encoder | 1330.6 MB, 44 ms | 915.4 MB, 46 ms | 297.8 MB, 55 ms | 27.3 s |
| host dense + GELU | 432.0 MB, 119 ms | 213.9 MB, 113 ms | 121.6 MB, 109 ms | 0.7 s |
| host encoder | 641.1 MB, 148 ms | 373.0 MB, 163 ms | 123.9 MB, 148 ms | 2.6 s |

The memory is what the separate function gives. A second search of the same step returns at once.

Not done for it: the candidates are listed for one gradient of the function, the last one traced, and the options found are applied to all of them. The search passes its traced gradients through the process dictionary. `EXLA.jit(step, recompute: :search)` would need the arguments before it compiles, which `jit` has only when the function is called.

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

* Without a budget the search follows the start whose lowest estimate measures least, and of each estimate it measures two candidates, both with per-reader copies. A candidate with shared copies, or in a start that measures badly at its lowest estimate, is not reached.
* Following the second best start as well was tried and taken out: it changed no result on the six cases and added three measurements on each dense model and on the CUDA encoder (`mc_run61.sh`).
* The three starts cost more measurements on the dense models for the same result in five of six searches.
* A gradient taken inside another one raises when one of its variables is a tensor that is not an expression. `Nx.Defn.value_and_grad/2` raises there too, on main as well, so the tests of higher-order gradients pass every variable through the outer gradient. A fix for main is proposed separately.
* No case here runs out of memory without the planner and fits with it, which is the use it is for.
* Three models is a small sample, and none has separate weights per layer.
* Under the evaluator the barrier does nothing, so results are both held and computed again.
* There are two entry points, a separate function and a compiler option. Which to keep is open.

## Tests

44 tests in `nx/test/nx/defn/recompute_test.exs`: the minimum cut on small graphs, plans, each option, the tags, the budget, the search, and gradients equal to `Nx.Defn.value_and_grad/2`, including with vectorized variables and inputs, with an `io_call` that has to run once, the marks with a compiler that acts on them and one that does not, and for a gradient of the gradient in both directions. 12 tests in `exla/test/exla/defn/recompute_test.exs` on the host and CUDA clients, covering `cond`, `while`, vectorized variables and inputs, an `io_call`, a second derivative, the answer EXLA gives the planner, and the compiler option with its search. 6 tests in `exla/test/exla/defn/release_early_test.exs` on the same two clients.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

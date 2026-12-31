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
* `while`, blocks and `fun` are opaque and never computed again. What a clause of a `cond` computes is always computed again, in the clause of the gradient that reads it (see "`cond` and `while`").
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
* `search/3` calls a `:measure` function given by the caller on four to six of them and keeps the best. With EXLA the function compiles the gradient and reads `EXLA.Executable.memory_stats/1`, which does not run it. `Nx.Defn.Recompute` knows nothing of a compiler.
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
* Under a budget of 60% of plain, the 12 searches of `mc_run66.sh` (six cases, with a time function and without) returned a gradient that fits. Without a time function the gradient found is within 10 ms of the one found with it, and the search measures 2 to 4 candidates (0.2 to 1.8 s on the host, 1.6 to 9.7 s on CUDA) where the timed one measures 10 to 15 (8 to 22 s on the host, 16 to 73 s on CUDA). Among the plans that fit it takes the one that computes the least again, then the least memory.
* The search starts from three cuts: the default, a `:recompute_price` of 0.003, and that price with `:whole_recomputations`. Against the default alone (`STARTS=one`) it changes 7 of the 18 searches, none for the worse. Without a budget the CUDA encoder goes from 338.7 to 297.8 MB and the host encoder from 137.1 to 123.9 MB. Under a budget with a time function the host encoder goes from 343.4 MB at 155 ms to 190.0 MB at 147 ms.
* A search costs the compiler's time for each candidate. Without a budget it measures 4 to 6 and takes 0.3 to 2.3 s on the host, 3.5 s on the dense models on CUDA and 14 s on the CUDA encoder.
* What the search measures comes from measuring everything once: every candidate of the three starts on the six cases, 850 compilations (`ALL=500` in `mc_search.exs`). The candidate with the default copies and marks took the least of its estimate in all 18 lists, and the lowest estimate was the least measured in 15, the other three being the CUDA encoder, one to four estimates up. What is measured is the estimate plus a number of bytes that is nearly fixed for one model and client (46 MB on host dense + GELU, 13 MB on host dense + ReLU, 105 to 109 MB on CUDA dense, 54 to 88 MB on the host encoder). So the search measures one candidate for each estimate, stops after two that take no less, corrects the estimate under a budget by bytes, and measures the other copies and marks only when it has a time to choose by. It finds what the earlier search found on 14 of the 18 searches of `mc_run61.sh` and `mc_run66.sh`, the six without a budget among them, with a third to a half of the compilations. The four that differ are under a budget on CUDA, and all fit it: the encoder at 725.8 MB where it was 674.5 MB without a time and 721.4 MB where it was 746.6 MB with one, dense + GELU at 1216.3 MB where it was 1212.2 MB without a time, dense + ReLU at 696.3 MB where it was 692.1 MB with one.
* The bytes the estimate leaves out are multiples of the sizes of the weights (33.5 MB for all of them, 4.2 MB for one layer): the gradients of the layers and the padding that places each among the weights of all. How much of that a compiler puts in memory is its choice, and it is the same for every candidate of a model.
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

`Nx.Defn.Recompute.value_and_grad/3` has to be called in place of `Nx.Defn.value_and_grad/2`, which code that takes gradients for its caller does not do. So the plan is also a compiler option: every gradient of the function being compiled goes through the planner.

    step = fn params, batch ->
      {loss, grads} = Nx.Defn.value_and_grad(params, &loss(&1, batch))
      {loss, update(params, grads)}
    end

    # EXLA searches for the plan when it compiles the step.
    EXLA.jit(step, recompute: true)
    EXLA.jit(step, recompute: {:search, memory_budget: 500_000_000})

    # One plan, compiled as it is.
    EXLA.jit(step, recompute: [memory_budget: 500_000_000])

* `Nx.Defn.Compiler` keeps the options of the compilation next to the compiler while a function is traced, and `Nx.Defn.Grad` reads `:recompute` from them. It works with any compiler, gradients inside gradients and gradients with a transform included. With a compiler that does not search, `true` is the default plan.
* EXLA compiles a function when it is first called, which is when it knows the shapes. With `recompute: true` it traces the function once to list the candidates, compiles each to measure it, and compiles the function with what took the least. It keeps what it found for the next compilation of the same function, shapes and options. The loop and the candidates stay in Nx, which is given a `:measure` function.
* The plain gradient is measured as well, and a gradient whose best plan takes no less is left plain. So `recompute: true` never takes more than plain by the measure of the search.
* `EXLA.Defn.Recompute.search/3` returns what the search found in place of the compiled function.

A step of gradient descent written with `Nx.Defn.value_and_grad/2` (`mc_step.exs`), with the default plan (`recompute: []`) and with the search (`recompute: true`):

| | plain | default plan | search | search takes |
| --- | --- | --- | --- | --- |
| CUDA dense + GELU | 2030.0 MB, 64 ms | 1212.2 MB, 65 ms | 696.3 MB, 72 ms | 3.5 s |
| CUDA encoder | 1330.6 MB, 44 ms | 915.4 MB, 46 ms | 297.8 MB, 55 ms | 13.6 s |
| host dense + GELU | 432.0 MB, 121 ms | 213.9 MB, 116 ms | 121.6 MB, 119 ms | 0.3 s |
| host encoder | 641.1 MB, 149 ms | 373.0 MB, 164 ms | 123.9 MB, 147 ms | 1.6 s |

The memory is what the separate function gives. A second search of the same step returns at once.

A function that takes several gradients is searched one gradient after the other, in the order they start, each with the options found for those before it. The result is `recompute: {:each, options}` with one entry for each gradient, a list of options or `false` for a gradient left plain.

Not done for it: the gradients traced for the search, and the options each candidate is traced with, go from EXLA to `Nx.Defn.Grad` through the process dictionary. A function found in the cache on disk is still searched for first.

## `cond` and `while`

`mc_scoped.exs` puts the eight dense + GELU layers in each of the two clauses of a `cond`, and in the body of a `while` that runs eight times.

| | plain | default plan | `recompute: [memory_budget: 0]` |
| --- | --- | --- | --- |
| CUDA, no `cond` | 2030.0 MB, 63 ms | 1212.2 MB, 65 ms | 696.3 MB, 72 ms |
| CUDA, in a `cond` | 8871.0 MB, 79 ms | 2046.8 MB, 74 ms | 1216.3 MB, 77 ms |
| CUDA, in a `while` | 591.4 MB, 308 ms | 591.4 MB, 309 ms | 591.4 MB, 308 ms |
| host, no `cond` | 432.0 MB, 122 ms | 213.9 MB, 114 ms | 121.6 MB, 117 ms |
| host, in a `cond` | 1132.5 MB, 200 ms | 402.7 MB, 144 ms | 142.6 MB, 135 ms |
| host, in a `while` | 138.4 MB, 542 ms | 121.6 MB, 550 ms | 121.6 MB, 551 ms |

* The plain gradient of a `cond` reads, in each clause of its own `cond`, what the matching clause of the function computed. EXLA computes a result that two `cond`s read before both, so the layers of both clauses run whichever is taken, and their results are held: 16 of the 46 products of the program are outside of an `if`, and it takes 4.4 times the memory of the same layers without a `cond`.
* The planner already saw into the clauses, and it made this worse in time (147 ms where plain takes 79 ms on CUDA): the copy of the condition waited for the clauses of the gradient, which then ran outside of the `if` as well, and the marks made EXLA tie results of a clause to results outside of it. Two rules fix it. The planner computes again whatever a clause computes, and makes no copy of a condition wait for the clauses. EXLA makes a reader wait only for a result of its own clause.
* With them every product is inside an `if`, only the clause taken runs, and the gradient takes less memory and less time than plain on both clients.
* A `while` has nothing to gain in memory. Its gradient already computes each state again from the first one, which is why it takes five times as long as the same layers without a loop. Keeping some of the states to save that time is a different change, in the rule of the gradient of `while`, and is not tried here.

## Wider tests

All through the compiler option, on a training step that calls `Nx.Defn.value_and_grad/2`. Memory and time are plain against the plan of `EXLA.Defn.Recompute.search/3`.

Other shapes of model (`mc_run67.sh`): one tensor of weights for each layer in place of one for all, and eight 3x3 convolutions.

| | plain | default plan | search | search takes |
| --- | --- | --- | --- | --- |
| CUDA dense + GELU, weights per layer | 2030.0 MB, 64 ms | 1224.7 MB, 66 ms | 822.1 MB, 71 ms | 1.3 s |
| CUDA dense + ReLU, weights per layer | 1208.0 MB, 62 ms | 1208.0 MB, 63 ms | 671.1 MB, 67 ms | 1.1 s |
| CUDA encoder, weights per layer | 1342.2 MB, 45 ms | 906.0 MB, 46 ms | 335.5 MB, 55 ms | 7.9 s |
| CUDA convolutions | 1213.9 MB, 11.5 ms | 879.2 MB, 11.8 ms | 543.8 MB, 14.6 ms | 0.4 s |
| host dense + GELU, weights per layer | 419.4 MB, 110 ms | 201.3 MB, 112 ms | 134.2 MB, 115 ms | 0.2 s |
| host dense + ReLU, weights per layer | 268.4 MB, 90 ms | 167.8 MB, 97 ms | 100.7 MB, 103 ms | 0.2 s |
| host encoder, weights per layer | 641.7 MB, 150 ms | 369.1 MB, 162 ms | 130.1 MB, 151 ms | 1.3 s |
| host convolutions | 302.2 MB, 91 ms | 176.4 MB, 70 ms | 100.9 MB, 79 ms | 0.2 s |

Models built with Axon 0.9.0 and trained with `Axon.Loop.train_step/3` (`mc_axon.exs`): eight dense layers of 1024 with a bias and GELU, and eight convolutions with batch normalization and ReLU. `Axon.Loop.run/4` passes `recompute:` on to the compiler and ends at the same loss with it.

| | plain | default plan | search | search takes |
| --- | --- | --- | --- | --- |
| CUDA Axon dense | 2147.5 MB, 64 ms | 1224.7 MB, 65 ms | 687.9 MB, 74 ms | 2.9 s |
| CUDA Axon convolutions | 1146.9 MB, 12.7 ms | 811.2 MB, 13.7 ms | 475.8 MB, 19.6 ms | 3.0 s |
| host Axon dense | 419.4 MB, 111 ms | 167.8 MB, 113 ms | 83.9 MB, 120 ms | 0.4 s |
| host Axon convolutions | 436.2 MB, 142 ms | 218.1 MB, 149 ms | 134.2 MB, 170 ms | 1.5 s |

* Axon's activations are `Nx.block`s. A block is one operation to the plan, which can keep its result and cannot compute it again, so the first run of these models kept the result of each activation as well as the `dot` before it: 2281.7 MB on the CUDA dense model with the default plan, more than plain, and 1342.2 MB with the search. The bias of a layer makes no difference (`mc_axon_why.exs`). A block is now replaced by its body before the gradient is taken, unless the compiler may run it with an implementation of its own. A compiler says which blocks those are through an optional callback, `__runs_block__/1`, and `Nx.Defn.Compiler.block?/1` asks the compiler a function is being traced for. EXLA names the ones it lowers itself, such as `take` and the FFTs. With a compiler that does not say, only a block whose body has element-wise operations, reductions and views alone is replaced. The table is with that change.

A batch that does not fit (`mc_oom.exs`), on a device whose allocator is limited to 27.0 GB:

| | plain | default plan | search |
| --- | --- | --- | --- |
| dense + GELU, batch 851,968 | out of memory (27.9 GB) | out of memory (31.4 GB) | runs, 20.9 GB, 3.6 s a step |
| encoder, batch 2,400 | out of memory (32.7 GB) | out of memory (34.0 GB) | runs, 12.6 GB, 1.5 s a step |
| dense + GELU, batch 720,896 | runs, 23.6 GB, 3.4 s a step | out of memory (26.6 GB) | runs, 17.7 GB, 3.0 s a step |
| encoder, batch 1,600 | runs, 23.1 GB, 0.73 s a step | runs, 22.7 GB, 0.81 s a step | runs, 8.4 GB, 0.92 s a step |

* The plain figures are after XLA's own rematerialization, which runs when a program does not fit: at a batch of 720,896 it brings the dense model from 47.3 GB to 26.6 GB, which is why plain still runs there. It cannot compute again through a barrier, so the plan without the search, which keeps most results, runs out of memory at a batch where plain does not. The plan of the search ran at every batch tried.

With the autotuner of the GPU compiler on, which is how a program is compiled unless it is turned off (three compilations of each, `mc_step.exs`): the memory changes by at most 5 MB from one compilation to the next. On the dense models and the encoder it is that of the tables above, and those programs are three to five times as fast, the plan included. On the convolutions it is lower for all three (1208.3, 805.5 and 470.1 MB) at about the same time, and dense + ReLU with weights per layer takes 687.9 MB with the search where it took 671.1 MB. The time the plan adds is about the same number of milliseconds and so a larger share: dense + GELU 20.7 ms plain, 21.8 ms with the default plan, 27.7 ms with the search; encoder 9.5, 10.5 and 13.2 ms; convolutions 10.2, 10.7 and 13.3 ms; dense + ReLU with weights per layer 19.2, 19.5 and 22.2 ms.

Training (`mc_train.exs`): 300 steps of gradient descent from the same weights, plain and with the plan of the search. The loss differs by at most 1.2e-7 relative at any step on the host, by nothing on the dense model on CUDA, and by 6.4e-7 on the encoder on CUDA.

Random programs (`mc_fuzz.exs`): 1,150 programs of 4 to 13 operations (products, element-wise operations, a row computed from a weight, a product of two activations), each with seven lists of options under the evaluator, under EXLA, and under EXLA looking for products and outputs by itself; 1,000 on the host client and 150 on CUDA. Of the 24,150 gradients none differs from the plain one by more than 2.6e-6 relative. The plans with a budget of zero have 3,527 barriers between them. The programs have no `cond`, `while` or vectorized tensor, which the test files cover.

## Two other ways to hold less

Both are bench scripts with gradients written by hand, and neither changes the planner. The tables are in `HISTORY.md`.

**A schedule for the gradient of `while`** (`mc_while.exs`). The rule in `Nx.Defn.Grad` keeps one state and computes the others again from the first, so its time grows with the square of the number of steps: 64 dense + GELU steps on CUDA take 18.1 s where the unrolled layers take 0.51 s. Written by hand with nested loops:

| 64 steps, CUDA | memory | time |
| --- | --- | --- |
| unrolled | 16928.2 MB | 514 ms |
| the rule | 826.3 MB | 18134 ms |
| the rule's schedule, as nested loops | 541.1 MB | 3108 ms |
| one state in 8 kept, the rest computed again | 1497.4 MB | 880 ms |
| one state in 8 kept, a buffer for each segment | 2571.1 MB | 687 ms |
| every state kept | 9013.6 MB | 614 ms |

Keeping one state in K and computing the rest again works without knowing the number of steps before the loop runs. It would be a change to the gradient of `while` on its own.

**Reversible layers** (`mc_reversible.exs`). With layers whose input can be computed from their output, the gradient holds nothing of the forward pass: 420.5 MB at 16 and at 32 layers on CUDA where plain takes 4228.9 and 8523.9 MB and the search 2215.6 and 4363.1 MB, for 30% more time than plain, and with no barrier. The error of computing an input back grows with each layer: with the weights of the benchmark the gradient of 32 layers is wrong on CUDA, and with weights a third the size it is exact to 7e-6. It is a way to build a model, not something a plan can do to code written otherwise.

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

* Without a budget the search follows the start whose lowest estimate measures least, and of each estimate it measures one candidate, with the default copies and marks. A candidate with shared copies or without marks, or in a start that measures badly at its lowest estimate, is not reached. None of those took the least on the three models here.
* Following the second best start as well was tried and taken out: it changed no result on the six cases and added three measurements on each dense model and on the CUDA encoder (`mc_run61.sh`).
* A gradient taken inside another one raises when one of its variables is a tensor that is not an expression. `Nx.Defn.value_and_grad/2` raises there too, on main as well, so the tests of higher-order gradients pass every variable through the outer gradient. A fix for main is proposed separately.
* A plan that is not searched for, such as `recompute: []`, can take more than plain on CUDA, and near the limit of the device it stops XLA's own rematerialization.
* Under the evaluator the barrier does nothing, so results are both held and computed again.
* There are two entry points, a separate function and a compiler option. Which to keep is open.

## Tests

46 tests in `nx/test/nx/defn/recompute_test.exs`: the minimum cut on small graphs, plans, each option, the tags, the budget, the search, and gradients equal to `Nx.Defn.value_and_grad/2`, including with vectorized variables and inputs, with a `cond`, with a block, with an `io_call` that has to run once, the marks with a compiler that acts on them and one that does not, and for a gradient of the gradient in both directions. 13 tests in `exla/test/exla/defn/recompute_test.exs` on the host and CUDA clients, covering `cond`, `while`, vectorized variables and inputs, an `io_call`, a second derivative, the answer EXLA gives the planner, and the compiler option with its search. 7 tests in `exla/test/exla/defn/release_early_test.exs` on the same two clients, one of which checks that no product of a planned `cond` is compiled outside of its `if`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Prototype, not for upstream as is. It tries the min-cut rematerialization of functorch's AOTAutograd ([post](https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467), [code at the time](https://github.com/pytorch/functorch/blob/48eec0a05bb169cd9e4b699dc191670d47ee61ca/functorch/_src/aot_autograd.py#L178), [code today](https://github.com/pytorch/pytorch/blob/a99b8ea04a22f29c4f7c7aae989a8f5623e4c21c/torch/_functorch/partitioners.py#L2700)) on Nx expressions.

## What it does

`Nx.Defn.Recompute.value_and_grad/3` returns what `Nx.Defn.value_and_grad/2` returns. Between building the gradient and handing the expression to the compiler it:

1. finds the operations that depend on the seed of the backward pass (`Nx.Defn.Grad.transform/4` lets the caller mark the seed),
2. collects the results those operations read from the rest of the expression,
3. runs a minimum cut to choose which of them to keep: inputs cost nothing, any other result costs its size in bytes, and operations that must not run twice are tied to the source,
4. copies everything else for the backward pass and ties the copies with `metadata barrier: true` nodes, so the compiler computes them again instead of holding the originals.

`mode: :conservative` (default) computes again element-wise operations and reductions. `mode: :aggressive` computes again everything but `dot`, `conv` and operations with a scope or a side effect.

No compiler or evaluator change. The maximum flow is shortest augmenting paths over maps, about 70 lines.

## Differences from the PyTorch version

* One program instead of a forward and a backward function, so "saved" is enforced with barrier nodes.
* A result that is not an input costs its size once. The goal here is memory held, not memory moved.
* Each recomputed result is copied once and tied to the first backward operation that reads it.
* `while`, `cond`, blocks and `fun` are opaque and never computed again.
* Constants do not go through the barrier, and operations only the gradient uses are not copied. A value that goes through a barrier has to be in memory, which a constant or a result merged into its reader otherwise never is.

## Measurements

Gradient of the sum of the output with respect to all weights, f32. Memory is XLA's temporary allocation.

On CUDA, XLA's autotuner picks an implementation for each matrix multiply by timing them at compile time, so the compiled program and its memory change from one compilation to the next. Six compilations of the dense + ReLU case gave 1228.9 to 1241.5 MB for the plain gradient, and between 0 and 117 MB more for the conservative mode. The CUDA numbers below were taken with `XLA_FLAGS=--xla_gpu_autotune_level=0`, where two compilations of each case produced identical programs. That is not the program a user gets by default, and it runs about twice as slow, so the times only compare the columns with each other.

EXLA host (the encoder compiled twice with identical results), median of 5 runs:

| model | plain | conservative | aggressive |
| --- | --- | --- | --- |
| dense + GELU, 8 layers, width 1024, batch 4096 | 432.0 MB, 116 ms | 213.9 MB, 112 ms | 209.7 MB, 118 ms |
| dense + ReLU, 8 layers, width 1024, batch 4096 | 281.0 MB, 106 ms | 180.4 MB, 102 ms | 180.4 MB, 99 ms |
| transformer encoder, 4 layers, width 256, sequence 128, batch 32 | 641.1 MB, 146 ms | 376.9 MB, 164 ms | 373.3 MB, 158 ms |

EXLA CUDA (RTX 5090), autotuner off, median of 15 runs:

| model | plain | conservative | aggressive |
| --- | --- | --- | --- |
| dense + GELU, 8 layers, width 1024, batch 32768 | 2030.0 MB, 68.6 ms | 1359.0 MB, 72.1 ms | 1384.1 MB, 72.4 ms |
| dense + ReLU, 8 layers, width 1024, batch 32768 | 1224.7 MB, 68.2 ms | 1224.7 MB, 68.1 ms | 1249.9 MB, 68.7 ms |
| transformer encoder, 4 layers, width 512, sequence 128, batch 64 | 1330.6 MB, 55.5 ms | 978.3 MB, 55.0 ms | 1002.4 MB, 55.7 ms |

Dense + ReLU on CUDA gains nothing: XLA already merges the ReLU into the matrix multiply that produces it, so the plain gradient holds one buffer per layer. On the host it does not, and the pass saves a third. The number of `dot` operations is the same in every column.

Gradients against plain: within 1.5e-7 relative on the host. On CUDA, identical on the dense models, and 9e-6 relative on the encoder at the default precision, 1.2e-7 with `precision: :highest`.

Planning takes under 10 ms on these graphs.

## Heuristics from the PyTorch version

Four of them are implemented as options, off by default, to see whether they carry over. CUDA, autotuner off, added to the conservative mode one at a time:

| option | dense + GELU | dense + ReLU | encoder |
| --- | --- | --- | --- |
| none | 1359.0 MB | 1224.7 MB | 978.3 MB |
| `ban_materialized_backward: true` | 2030.0 MB | 1224.7 MB | 1381.0 MB |
| `ban_reductions: true` | 1359.0 MB | 1224.7 MB | 996.4 MB |
| `recompute_views: true` | 1384.1 MB | 1249.9 MB | 1002.4 MB |
| `distance_weight: 1.1` | 1359.0 MB | 1224.7 MB | 995.1 MB |

* Keeping every result a backward `dot` reads (`ban_materialized_backward`) removes the whole gain, since in these models that is every activation.
* The others change little and never for the better here.
* The distance weight only breaks ties in this formulation. In the planner, any factor from 1.01 to 4.0 selects the same results on these three models, and the total size kept is the same as without it.

None of the four has earned a place yet. Three models is a small sample.

## A price on recomputation

`recompute_price: number` replaces the two modes. Keeping a result costs its size, computing an operation again costs the price times its work in bytes moved (for a `dot`, the size of the result times the contracted dimension). The cut minimises the sum, so a `dot` is expensive to compute again instead of forbidden. Only operations with a scope or a side effect are never computed again.

Same setup as above (CUDA with the autotuner off):

| price | encoder, host | encoder, CUDA | dense + GELU, host | dense + GELU, CUDA |
| --- | --- | --- | --- | --- |
| plain gradient | 641.1 MB, 155 ms | 1330.6 MB, 57.3 ms | 432.0 MB, 134 ms | 2030.0 MB, 71.6 ms |
| conservative mode | 376.9 MB, 168 ms | 978.3 MB, 58.9 ms | 213.9 MB, 125 ms | 1359.0 MB, 75.7 ms |
| 1.0 | 636.9 MB, 152 ms | 1330.6 MB, 60.0 ms | 432.0 MB, 129 ms | 2030.0 MB, 71.4 ms |
| 0.3 | 541.0 MB, 224 ms | 1147.4 MB, 60.3 ms | 432.0 MB, 140 ms | 2030.0 MB, 76.0 ms |
| 0.1 | 436.8 MB, 202 ms | 987.0 MB, 60.6 ms | 213.9 MB, 123 ms | 1359.0 MB, 76.2 ms |
| 0.03 | 436.8 MB, 202 ms | 987.0 MB, 57.6 ms | 209.7 MB, 122 ms | 1384.1 MB, 76.3 ms |
| 0.01 | 404.8 MB, 208 ms | 853.8 MB, 59.9 ms | 209.7 MB, 117 ms | 1384.1 MB, 75.3 ms |
| 0.003 | 226.8 MB, 152 ms | 801.4 MB, 59.6 ms | 209.7 MB, 118 ms | 1384.1 MB, 76.3 ms |
| 0.001 | 205.2 MB, 149 ms | 504.4 MB, 69.1 ms | 209.7 MB, 119 ms | 1384.1 MB, 75.2 ms |
| 0 | 635.8 MB, 173 ms | 1334.8 MB, 72.4 ms | 385.9 MB, 162 ms | 2059.4 MB, 81.1 ms |

* A price of 1.0 computes nothing again and matches the plain gradient.
* At 0.001 the encoder computes 28 of its 31 `dot` results again and uses 62% less memory on CUDA for 21% more time, and 68% less on the host at the same time. Neither mode can reach that.
* Memory does not fall steadily with the price. A price of 0 keeps only the inputs and uses as much memory as the plain gradient, since the chain computed again has to be held during the backward pass. On the host encoder the prices from 0.01 to 0.3 are slower and larger than the conservative mode (price 0.3: 541 MB and 212 ms against 377 MB and 163 ms). At those prices the cut keeps element-wise results (the centred input of a normalisation, the residual sum, the exponential and the sum of a softmax) where the modes keep the `dot` results they come from.
* What is known about that slowdown: CPU time per run is the same (about 2.5 s over all cores for the conservative mode and for price 0.3), so the slow programs do no more work. A `perf` profile shows 8 points of CPU time moving from the vectorised element-wise kernels of the library XLA uses on the host (21.3% to 13.9%) to the loops XLA compiles itself (27.7% to 35.0%). The plain and conservative programs have 13 `dot`s fused with the arithmetic after them, the slow ones none. `merged_keep_cost: :infinity`, which never keeps an element-wise result, undoes all of it: price 0.3 gives 377 MB and 161 ms, price 0.1 gives 373 MB and 149 ms.
* What is not known: why keeping those results has that effect. Two explanations were tested and failed. Letting kept element-wise results bypass the barrier changes neither memory nor time, so the barrier on them is not the cause. The number of barriers does not track the time either (15 barriers at both 225 ms and 149 ms).
* `merged_keep_cost` is not a default. With any value above 1 the plans at low prices, which keep one residual sum per layer, are lost (host 205 MB becomes 634 MB, CUDA 504 MB becomes 949 MB), and on CUDA no value helps.
* The cut counts the bytes kept, not the peak. Its own estimate for the encoder at price 0 is 0 MB.

So the price is one dial that covers everything from the plain gradient to full recomputation, but the right value has to be found by measuring, per model and per backend.

A rule to skip the pass when the plan gains little cannot use the plan's own numbers. The share of bytes it expects to keep is 51% for dense + ReLU and 51% for the encoder, and on CUDA the first gains nothing and the second 26%.

## Ties

Each barrier already carries exactly one operand of the gradient (9 of the 25 values that go through the 9 barriers of the conservative encoder), so there are no ties to remove short of removing all of them. Without any tie, CUDA dense + GELU improves (1359.0 to 1224.7 MB) and everything else gets worse: host dense + GELU 213.9 to 415.2 MB, host encoder 376.9 to 596.0 MB, CUDA encoder 978.3 to 1107.3 MB, and the CUDA encoder at price 0.001 504.4 to 1070.8 MB. Sending one kept result per barrier through it, instead of all, changes nothing except that last plan (561.0 MB). These variants are not in the branch.

## One copy per reader or one shared

`copies: :per_reader` gives every operation of the gradient its own copy of what it needs, where the default makes one copy that the first reader computes and the others find held.

| | host encoder | CUDA encoder | host dense + GELU | CUDA dense + GELU |
| --- | --- | --- | --- | --- |
| conservative, shared | 376.9 MB, 165 ms | 978.3 MB, 58.5 ms | 213.9 MB, 115 ms | 1359.0 MB, 73.3 ms |
| conservative, per reader | 343.4 MB, 157 ms | 944.8 MB, 60.2 ms | 213.9 MB, 113 ms | 1375.7 MB, 75.2 ms |
| price 0.1, shared | 436.8 MB, 199 ms | 987.0 MB, 59.2 ms | | |
| price 0.1, per reader | 433.8 MB, 158 ms | 932.0 MB, 65.9 ms | | |
| price 0.001, shared | 205.2 MB, 164 ms | 504.4 MB, 68.5 ms | | |
| price 0.001, per reader | 184.8 MB, 297 ms | 503.4 MB, 122.9 ms | | |
| price 0, shared | 635.8 MB, 185 ms | 1334.8 MB, 72.9 ms | 385.9 MB, 151 ms | 2059.4 MB, 81.8 ms |
| price 0, per reader | 234.3 MB, 1004 ms | 570.4 MB, 568 ms | 117.4 MB, 397 ms | 859.8 MB, 198 ms |

* While no `dot` is computed again, a copy per reader saves a little more memory at the same time, and on the host it removes the slowdown at the middle prices.
* Once `dot`s are computed again the work multiplies with the number of readers: at price 0.001 the host encoder goes from 121 to 341 `dot`s for 20 MB.
* A price of 0 with a copy per reader is the only setting where keeping nothing uses little memory. It is what `recompute_checkpoint/2` does, with the same quadratic cost.

## Whole recomputations and a copy policy per result

Two options that came out of the findings above, and that work together.

* `whole_recomputations: true` keeps an element-wise result only when its operation reads a `dot` or `conv` (through views). A recomputation then covers the whole chain after a result the compiler has in memory. Unlike `merged_keep_cost: :infinity` it still allows one residual sum per layer.
* `copies: :auto` shares the copies of `dot` and `conv` and gives every reader its own copy of everything else.

Encoder, price on recomputation with `whole_recomputations: true`:

| price | host, shared | host, auto | CUDA, shared | CUDA, auto |
| --- | --- | --- | --- | --- |
| plain gradient | 641.1 MB, 152 ms | | 1330.6 MB, 54.8 ms | |
| conservative mode | 376.9 MB, 164 ms | 343.4 MB, 157 ms | 978.3 MB, 57.4 ms | 944.8 MB, 57.0 ms |
| 0.3 | 372.2 MB, 217 ms | 322.9 MB, 142 ms | 979.4 MB, 56.6 ms | 929.0 MB, 57.4 ms |
| 0.1 | 337.2 MB, 188 ms | 316.2 MB, 144 ms | 986.7 MB, 57.4 ms | 931.7 MB, 58.9 ms |
| 0.01 | 303.6 MB, 202 ms | 299.5 MB, 155 ms | 852.5 MB, 56.6 ms | 797.4 MB, 59.4 ms |
| 0.003 | 205.2 MB, 148 ms | 140.7 MB, 154 ms | 784.3 MB, 59.1 ms | 721.4 MB, 59.8 ms |
| 0.001 | 205.2 MB, 148 ms | 140.7 MB, 154 ms | 504.4 MB, 67.0 ms | 536.9 MB, 68.8 ms |

* With both, memory falls as the price falls, on both clients, and the host stays at the time of the plain gradient. At 0.003 the host uses 78% less memory than the plain gradient at the same time, and CUDA 46% less for 9% more time.
* The rule alone gives the lowest memory of the shared variants at every price but leaves the host near 200 ms for prices from 0.01 to 0.3. A copy per reader alone (`copies: :per_reader`) triples the `dot`s at low prices (121 to 341 on the host).
* Dense models, same two options: host dense + GELU at price 0.03 goes from 209.7 to 188.7 MB and dense + ReLU from 180.4 to 155.2 MB at the same time. CUDA dense + GELU is 17 MB worse than shared (1375.7 against 1359.0 MB), and CUDA dense + ReLU still gains nothing over the plain gradient.
* Measured on three models. The rule is written from what XLA's host client merges, and was not checked against another compiler.

## Dense + ReLU on CUDA, and keeping one layer in N

Dense + ReLU on CUDA gains nothing from any setting above. XLA fuses the ReLU into the `dot`, so the plain program already holds one buffer per layer (7 of 134 MB at the peak, 1224.7 MB with the two being worked on) and has nothing else to give up. Keeping the `dot` and computing the ReLU again holds the same buffer. Going lower means holding fewer layers, and a price cannot do that: the layers are alike, so it keeps all the `dot`s or none.

Forbidding the cut to keep the `dot` of some layers does (a scratch option, not in the branch: only every second or every fourth layer may be kept, price 0.01):

| | CUDA dense + ReLU | CUDA dense + GELU | host dense + ReLU |
| --- | --- | --- | --- |
| plain gradient | 1224.7 MB, 69.2 ms, 23 dots | 2030.0 MB, 69.5 ms | 281.0 MB, 110 ms |
| conservative mode | 1224.7 MB, 70.0 ms | 1359.0 MB, 73.5 ms | 180.4 MB, 101 ms |
| every second layer, shared copies | 868.2 MB, 73.2 ms, 27 dots | 981.5 MB, 76.3 ms | 146.8 MB, 110 ms |
| every second layer, `copies: :auto` | 838.9 MB, 73.3 ms, 27 dots | 1090.5 MB, 79.0 ms | 104.9 MB, 114 ms |
| every fourth layer, `copies: :auto` | 822.1 MB, 75.6 ms, 29 dots | 1090.5 MB, 81.5 ms | 104.9 MB, 120 ms |
| price 0, `copies: :per_reader` | 587.2 MB, 137.6 ms, 87 dots | 859.8 MB, 196.6 ms | 117.4 MB, 283 ms |

Every second layer with `copies: :auto` takes 32% off dense + ReLU on CUDA for 6% more time, the first setting to gain anything there. This is the shape of `grad_checkpoint/2`, and what a memory budget or tags from the user would have to produce.

### Tags

`Nx.Defn.Recompute.recompute/1` marks a result the cut never keeps and `Nx.Defn.Recompute.keep/1` one it never computes again, whatever the mode or the price. They are metadata nodes, callable inside `defn`, and do nothing outside of `value_and_grad/3`.

```elixir
Enum.reduce(0..7, x, fn i, x ->
  h = Nx.dot(x, w[i])
  h = if rem(i, 2) == 1, do: h, else: Nx.Defn.Recompute.recompute(h)
  Nx.max(h, 0)
end)
```

Marking the `dot` of every second layer this way, in the conservative mode, gives the figures of the scratch option above:

| | CUDA dense + ReLU | CUDA dense + GELU | host dense + ReLU | host dense + GELU |
| --- | --- | --- | --- | --- |
| plain gradient | 1224.7 MB | 2030.0 MB | 281.0 MB | 432.0 MB |
| conservative mode | 1224.7 MB | 1359.0 MB | 180.4 MB | 213.9 MB |
| marked, shared copies | 851.4 MB | 981.5 MB | 146.8 MB | 188.7 MB |
| marked, `copies: :auto` | 851.4 MB | 1090.5 MB | 134.2 MB | 151.0 MB |
| marked, price 0.01, `copies: :auto` | 838.9 MB | 1090.5 MB | 104.9 MB | 125.8 MB |

All with 27 `dot`s in place of 23 and gradients equal to the plain ones (1.5e-7 relative on host dense + GELU). The machine was busy during this run, so its times are not reported; the scratch option above ran the same plans at 73 to 79 ms on CUDA against 69 ms plain.

A mark forbids keeping that one result. The cut may keep a result computed from it in its place, so skipping a layer for certain means marking what could stand in for it too.

## XLA's own rematerialization

XLA's GPU pipeline has a rematerialization pass that acts when the scheduled program is over a memory limit taken from the device. `--xla_gpu_memory_limit_slop_factor` scales that limit (default 95), so a low value makes the pass act on the plain gradient:

| slop factor | dense + ReLU | dense + GELU | encoder |
| --- | --- | --- | --- |
| 95 (default) | 1224.7 MB, 23 dots, 68.6 ms | 2030.0 MB, 23 dots, 70.2 ms | 1330.6 MB, 77 dots, 55.2 ms |
| 5 | 1224.7 MB, 23 dots | 1912.6 MB, 30 dots, 78.0 ms | 1280.3 MB, 79 dots, 57.7 ms |
| 3 | 2030.0 MB, 27 dots, 73.5 ms | 1912.6 MB, 30 dots | 1115.7 MB, 91 dots, 59.8 ms |
| 1 | 2030.0 MB, 26 dots, 72.4 ms | 1912.6 MB, 30 dots | 1151.3 MB, 93 dots, 62.3 ms |

It computes `dot`s again and gains little: 6% on dense + GELU, 16% on the encoder, and dense + ReLU gets 66% larger. The best settings here give 981.5 MB, 721.4 MB and 838.9 MB on the same three. The pass does not run on the host client.

## A memory budget

`memory_budget: bytes` runs after the cut. It estimates the most memory the results of the function take while the gradient runs, then drops kept results one at a time, each time the one that lowers the estimate most, until the estimate fits or no single drop lowers it. `plan/3` returns the estimate as `:estimated_peak`.

The estimate takes the gradient to read the function from its last operation to its first. A kept result counts until the last read that needs it. The result of a `dot` computed again counts from the first read that needs it to the last. Element-wise results computed again and the gradient's own results are not counted, so the program takes more than the budget: 250 to 300 MB more on the dense models on CUDA.

On the layers of a dense model it drops the first ones, which the gradient needs last, and stops at about half: 8 kept `dot`s (1103 MB estimated), then 7, 5 and 4 (537 MB) as the budget falls, and no further. Planning takes under 10 ms on the dense models and 35 to 315 ms on the encoder.

Conservative mode with `copies: :auto`, CUDA with the autotuner off. Budgets are in MB and sized to each model:

| | no budget | largest | | | smallest |
| --- | --- | --- | --- | --- | --- |
| CUDA dense + ReLU (1000, 800, 600, 400) | 1224.7 MB | 1090.5 | 843.1 | 755.0 | 755.0 |
| CUDA encoder (700, 500, 300, 150) | 944.8 MB | 768.6 | 642.8 | 536.9 | 570.4 |
| CUDA dense + GELU (1000, 800, 600, 400) | 1375.7 MB | 1241.5 | 1275.1 | 1392.5 | 1392.5 |
| host dense + ReLU (120, 100, 75, 50) | 180.4 MB | 130.0 | 113.2 | 104.9 | 104.9 |
| host dense + GELU (120, 100, 75, 50) | 213.9 MB | 163.6 | 146.8 | 134.2 | 134.2 |
| host encoder (175, 125, 75, 40) | 343.4 MB | 293.0 | 251.1 | 184.0 | 157.8 |

* On five of the six, memory falls with the budget and nothing has to be tuned. Dense + ReLU on CUDA reaches 755.0 MB against 1224.7 MB for the plain gradient with 27 `dot`s in place of 23, lower than the tags above. The encoder on CUDA reaches 536.9 MB against 1330.6 MB plain with 101 `dot`s in place of 77.
* Dense + GELU on CUDA goes the wrong way: a smaller budget gives more memory, and the smallest is above no budget at all. Rebuilding the first layers in a row is worse there than keeping every second layer, which gives 981.5 MB with shared copies. The estimate does not see the difference.
* With shared copies the budget works on dense + ReLU (1090.5, 843.1, 755.0 MB on CUDA) and on the CUDA encoder (865.1, 722.5, 550.5 MB) and fails on dense + GELU on both clients. Counting the element-wise results of a shared copy in the estimate was tried and made the search stop after one or two drops everywhere, so it is not in the branch.
* At the tightest budget, shared copies go wrong on the encoder too: 1058.0 MB on CUDA against 550.5 MB one budget looser, 553.8 MB on host against 226.2 MB. The budget is meant for `copies: :auto`.

Times on a quiet machine, `copies: :auto`, the budget with the least memory against the plain gradient measured in the same run:

| | plain | with budget | `dot`s |
| --- | --- | --- | --- |
| CUDA dense + ReLU | 1224.7 MB, 70 ms | 755.0 MB, 74 ms | 23 to 27 |
| CUDA dense + GELU | 2030.0 MB, 72 ms | 1241.5 MB, 77 ms | 23 to 24 |
| CUDA encoder | 1330.6 MB, 57 ms | 536.9 MB, 67 ms | 77 to 101 |
| host dense + ReLU | 281.0 MB, 112 ms | 104.9 MB, 119 ms | 23 to 27 |
| host dense + GELU | 432.0 MB, 130 ms | 134.2 MB, 128 ms | 23 to 27 |
| host encoder | 641.1 MB, 154 ms | 157.8 MB, 155 ms | 93 to 115 |

### Why dense + GELU on CUDA goes the wrong way

At the peak of the program for the smallest budget, ten buffers of 134 MB are alive where the estimate has four: five `dot`s of the layers computed again and of the gradient, two working results, and three results of the forward pass that are still held because the compiler scheduled a reader of each at the end of the program. Without a budget the three cost nothing, since the peak is at the start of the gradient when everything is alive. With one, the peak moves to where the first layers are computed again and they sit on top of it, so each further layer dropped in a row adds a buffer. The same program for dense + ReLU has six alive: four `dot`s and two working results.

### The order of the drops

`budget_order: :spread` drops, among the results that lower the estimate, the one that leaves the least computed again at any one point of the gradient. On a stack of layers that is every second one (layers 2, 4, 6, 8 kept of eight) where the default order drops the first ones in a row (5 to 8 kept). `copies: :auto`, same budgets as above:

| | default order | `:spread` |
| --- | --- | --- |
| CUDA dense + GELU | 1241.5, 1275.1, 1392.5, 1392.5 MB | 1375.7, 1241.5, 1090.5, 1023.4 MB |
| CUDA dense + ReLU | 1090.5, 843.1, 755.0, 755.0 MB | 1090.5, 822.1, 838.9, 838.9 MB |
| CUDA encoder | 768.6, 642.8, 536.9, 570.4 MB | 838.9, 645.9, 578.8, 570.4 MB |
| host dense + GELU | 163.6, 146.8, 134.2, 134.2 MB | 172.0, 138.4, 125.8, 121.6 MB |
| host dense + ReLU | 130.0, 113.2, 104.9, 104.9 MB | 138.4, 104.9, 104.9, 104.9 MB |
| host encoder | 293.0, 251.1, 184.0, 157.8 MB | 286.5, 219.4, 169.0, 154.9 MB |

It fixes the direction on dense + GELU on CUDA (1023.4 MB at 81 ms against 2030.0 MB at 69 ms plain) and is a little better on host. It is worse on dense + ReLU and the encoder on CUDA, where computing a run of layers again costs less than the estimate of either order knows. Neither order is right for every model, which is why it is an option.

### The gradient's own results, and drops that leave the estimate as it is

Two later changes, measured together with the figures above as the baseline:

* The estimate now follows the order of the gradient, in operations from the seed, in place of the depth of the function, and counts the `dot`s and `conv`s of the gradient next to the kept and recomputed results. Operations a compiler merges into their reader are placed just before it. Counting every unmerged operation of the gradient was tried first and stopped the budget from doing anything on the dense models on host: the padding that places the gradient of one layer among the weights of all of them is 32 MB a layer there, against 17 MB for an activation, and a compiler merges it.
* `budget_flat_drops: n` lets the search make up to `n` drops in a row that leave the estimate as it is, and undoes them when no later drop lowers it.

`copies: :auto`, default order, four budgets, in MB:

| | before | with the gradient's `dot`s counted |
| --- | --- | --- |
| CUDA dense + ReLU | 1090.5, 843.1, 755.0, 755.0 | the same |
| CUDA dense + GELU | 1241.5, 1275.1, 1392.5, 1392.5 | 1241.5, 1275.1, 1275.1, 1275.1 |
| CUDA encoder | 768.6, 642.8, 536.9, 570.4 | 751.8, 600.8, 520.1, 570.4 |
| host dense + ReLU | 130.0, 113.2, 104.9, 104.9 | 130.0, 109.1, 104.9, 104.9 |
| host dense + GELU | 163.6, 146.8, 134.2, 134.2 | 163.6, 142.6, 121.6, 121.6 |
| host encoder | 293.0, 251.1, 184.0, 157.8 | 276.3, 225.9, 162.0, 162.0 |

With `:spread` the new estimate stops earlier on dense + GELU on CUDA and gives 1275.1 MB at the two tightest budgets where it gave 1090.5 and 1023.4 MB. `budget_flat_drops: 2` brings back 1023.4 MB (29 `dot`s, 81 ms), and changes no other memory figure of the dense models: 755.0 MB on dense + ReLU on CUDA, 104.9 and 121.6 MB on host, each with two more `dot`s than without it. It does not change the plans of the encoder.

The estimate is still far from the program on dense + GELU on CUDA: 541 MB estimated at the tightest budget against 1275.1 MB measured. The difference is the compiler's schedule and what it merges, which the planner does not see.

### An overhead for computing again

`recompute_overhead: n` adds `n` times the largest result computed again to the estimate at each point of the gradient at which one is held, for what the compiler holds next to it. It makes the search stop earlier. Tightest budget, default order, `copies: :auto`, in MB for an overhead of 0, 1, 2, 3 and 4:

| | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| CUDA dense + GELU | 1275.1 | 1275.1 | 1157.6 | 1157.6 | 1241.5 |
| CUDA dense + ReLU | 755.0 | 755.0 | 822.1 | 822.1 | 956.3 |
| CUDA encoder | 570.4 | 570.4 | 570.4 | 553.6 | 553.6 |
| host dense + ReLU | 104.9 | 104.9 | 117.4 | 113.2 | 134.2 |
| host dense + GELU | 121.6 | 134.2 | 151.0 | 146.8 | 167.8 |
| host encoder | 162.0 | 178.7 | 186.1 | 198.7 | 223.8 |

No one value serves every model. An overhead of 2 or 3 helps dense + GELU on CUDA, less than the spread order with flat drops does (1023.4 MB), and costs every other case but the CUDA encoder. The overhead on dense + GELU is not a constant next to whatever is computed again: it is there when the first layers are computed again in a row at the end of the gradient and not when every second layer is.

### The budget with shared copies

With `copies: :shared` the budget goes wrong at the tightest budget on the encoder, because the estimate takes an element-wise result computed again to be merged into its reader and a shared copy of one is held. Two fixes were tried. Shared copies, default order, four budgets, in MB:

| | estimate as it is | shared copies counted |
| --- | --- | --- |
| CUDA dense + ReLU | 1090.5, 843.1, 755.0, 763.4 | 956.3, 864.0, 864.0, 864.0 |
| CUDA dense + GELU | 1224.7, 1023.4, 1023.4, 1031.8 | 1249.9 at every budget |
| CUDA encoder | 831.5, 655.4, 578.8, 1049.6 | 680.5, 789.6, 789.6, 789.6 |
| host dense + ReLU | 142.6 at every budget | the same |
| host dense + GELU | 192.9 at every budget | 197.1 at every budget |
| host encoder | 314.3, 268.2, 451.5, 451.5 | 221.7, 317.5, 317.5, 317.5 |

* Counting a shared copy that readers at different steps use, whatever its operation, takes away the two failures (1049.6 and 451.5 MB) and most of the gains with them: the search stops after one or two drops. It is not in the branch.
* The branch makes `copies: :auto` the default when a `:memory_budget` is given, which is the copy policy the estimate describes. `:shared` can still be asked for, and on dense + GELU on CUDA it is the better of the two with the default order (1023.4 MB against 1275.1 MB).

## Ties that give the compiler an order

In the program for dense + GELU on CUDA at the tightest budget, three results of 134 MB are made by the twentieth of 93 instructions and held to the end. The compiler computes the value of the function last, which holds the `dot` of the last layer, and the gradient of the weights of the last layer second to last, which holds the `dot` of the layer before it and the first result of the gradient. Nothing either reads is late, and no barrier is left in the compiled program: the order is the compiler's. With `copies: :auto` on dense + GELU the value is computed last in every program, budget or not. With shared copies, and on dense + ReLU, it is computed right after the function.

A barrier can make an order necessary. Two options, both off by default:

* `tie_value: true` puts the first operations of the gradient behind a barrier with the value, so the value is computed before the gradient goes on.
* `tie_gradients: true` makes an operation of the gradient read its operand through a barrier with the result of each `dot` that reads the same operand and gives a smaller result, such as the gradient of the weights of a layer.

`copies: :auto`, in MB: no ties, the value tied, the gradients tied, both.

| | no ties | value | gradients | both |
| --- | --- | --- | --- | --- |
| CUDA dense + GELU, tightest budget | 1275.1 | 889.2 | 830.5 | 696.3 |
| CUDA dense + GELU, spread and flat drops | 1023.4 | 889.2 | 830.5 | 805.3 |
| CUDA dense + GELU, no budget | 1375.7 | 1241.5 | 1212.2 | 1212.2 |
| CUDA dense + ReLU, tightest budget | 755.0 | 755.0 | 780.1 | 692.1 |
| CUDA encoder, tightest budget | 520.1 | 419.4 | 444.6 | 444.6 |
| CUDA encoder, no budget | 944.8 | 915.4 | 1003.5 | 986.7 |
| host dense + GELU, tightest budget | 121.6 | 121.6 | 255.9 | 255.9 |
| host dense + ReLU, tightest budget | 104.9 | 104.9 | 255.9 | 255.9 |
| host encoder, tightest budget | 162.0 | 149.6 | 157.7 | 145.4 |

* Dense + GELU on CUDA goes from 1275.1 MB to 696.3 MB with both, against 2030.0 MB for the plain gradient, and below the 755.0 MB of dense + ReLU without ties. It takes 88 ms against 70 ms plain: tying the gradients costs about 10 ms there, tying the value nothing.
* Tying the value never costs memory in these runs but for dense + ReLU on CUDA with the spread order (755.0 to 822.1 MB), and costs no time. The encoder on CUDA reaches 419.4 MB against 1330.6 MB plain, at 66 ms against 55 ms.
* Tying the gradients doubles the memory of the dense models on host (255.9 MB) and adds 25 to 35 ms there. It is a setting for CUDA.

## Measuring in place of estimating

Which order of drops, which copies and which ties take the least memory differs from one function and one compiler to the next, and the estimate does not tell them apart: on dense + GELU on CUDA eight plans with the same estimate of 541 MB measure from 696 to 1237 MB. `search/3` asks the compiler.

* `candidates/3` lists options worth measuring: the plans a budget of zero goes through on its way down, for each order of drops, with each choice of copies and of ties, lowest estimate first. Two orders that keep the same results are listed once.
* `search/3` calls a `:measure` function given by the caller with the options of the first eight and keeps the best. `Nx.Defn.Recompute` knows nothing of a compiler. With EXLA the function compiles the gradient and reads `EXLA.Executable.memory_stats/1`, which does not run it.
* `:measure` may return `{bytes, time}`. With a `:memory_budget` the fastest candidate that fits is kept; without one, the fastest of those within `:memory_slack` (0.05) of the least memory. With no time, the fastest is taken to be the one that computes the least again, which does not see what ties cost.

One setting, eight candidates, no time. "By hand" is the least memory of every run above.

| | plain | search | by hand | time of the search |
| --- | --- | --- | --- | --- |
| CUDA dense + GELU | 2030.0 MB | 696.3 MB | 696.3 MB | 5.9 s |
| CUDA dense + ReLU | 1224.7 MB | 692.1 MB | 692.1 MB | 5.8 s |
| CUDA encoder | 1330.6 MB | 427.8 MB | 419.4 MB | 19.7 s |
| host dense + GELU | 432.0 MB | 121.6 MB | 121.6 MB | 0.7 s |
| host dense + ReLU | 281.0 MB | 104.9 MB | 104.9 MB | 0.6 s |
| host encoder | 641.1 MB | 150.4 MB | 145.4 MB | 4.1 s |

* The search ties the gradients on CUDA and not on the host dense models, where doing so measures 255.9 MB against 121.6 MB.
* The time of the search is the compiler's. Compiling the plain gradient of the encoder on CUDA takes 2.3 s, and listing the candidates 0.3 s.
* With a time, the search takes 7 to 46 s, since each candidate is run. On the host encoder it keeps 149.6 MB at 153 ms where the search without a time keeps 150.4 MB at 180 ms. Plain is 151 ms.

### With a budget

With a `:memory_budget` the search starts at the highest estimate under the budget, which computes the least again, and goes down until a candidate is measured to fit. Two candidates of each group of one estimate are measured first (per-reader copies with the value tied, with and without the gradients tied). When one fits, the rest of the group is measured for the fastest. When neither does, what they take over their estimate says which groups to pass over.

Eight candidates at most. Memory and time of the gradient found, without and with a time from `:measure`:

| | budget | without a time | with a time | plain |
| --- | --- | --- | --- | --- |
| CUDA dense + GELU | 1400 MB | 1212.2 MB, 85 ms | 1359.0 MB, 74 ms | 2030.0 MB, 70 ms |
| | 900 MB | 826.3 MB, 87 ms | 889.2 MB, 78 ms | |
| CUDA dense + ReLU | 1000 MB | 943.7 MB, 72 ms | 956.3 MB, 73 ms | 1224.7 MB, 69 ms |
| | 800 MB | 692.1 MB, 74 ms | 755.0 MB, 75 ms | |
| CUDA encoder | 1000 MB | 915.4 MB, 59 ms | 978.3 MB, 55 ms | 1330.6 MB, 56 ms |
| | 600 MB | 579.9 MB, 65 ms | 579.9 MB, 62 ms | |
| host dense + GELU | 300 MB | 213.9 MB, 123 ms | 213.9 MB, 117 ms | 432.0 MB, 130 ms |
| | 170 MB | 163.6 MB, 121 ms | 163.6 MB, 118 ms | |
| host dense + ReLU | 200 MB | 180.4 MB, 106 ms | 180.4 MB, 102 ms | 281.0 MB, 111 ms |
| | 130 MB | 113.2 MB, 114 ms | 113.2 MB, 113 ms | |
| host encoder | 450 MB | 322.3 MB, 178 ms | 326.6 MB, 156 ms | 641.1 MB, 151 ms |
| | 220 MB | 213.3 MB, 176 ms | 218.8 MB, 157 ms | |

* All 24 fit. With a time the gradient is up to 22 ms faster (host encoder) and 11 ms faster on dense + GELU on CUDA, mostly by leaving the gradients untied where the budget does not need them. Without a time the search cannot see what the ties cost.
* The search without a time takes 0.4 to 20 s, and 5 to 46 s with one.

### Options removed

`:budget_order` (`:spread`), `:budget_flat_drops` and `:recompute_overhead`, described in the sections above, are removed. Each adjusted the estimate for something measuring now finds. With two candidates per group measured first, 17 of 18 searches return the same plan with and without the spread order, and the other differs by 8 MB and 2 ms; no search chose a plan of the flat drops; the overhead was never among the candidates.

### The options that shape the cut

The search starts from a cut, and the options that shape the cut were each tried as its start: the search for the least memory and under a budget of 60% of plain, on the six cases, without a time.

On the four dense cases the search ends at the same plan whatever the cut (696.3, 692.1, 121.6 and 104.9 MB). The encoder tells them apart. Least memory and the time of the gradient found:

| start | CUDA encoder | host encoder |
| --- | --- | --- |
| default | 427.8 MB, 70 ms | 150.4 MB, 181 ms |
| `recompute_price: 0.003` | 397.7 MB, 65 ms | 173.3 MB, 158 ms |
| price and `whole_recomputations` | 427.8 MB, 68 ms | 138.6 MB, 154 ms |
| `mode: :aggressive`, or `recompute_views` | 427.8 MB, 69 ms | 150.6 MB, 181 ms |
| `ban_materialized_backward` | 427.8 MB, 69 ms | 150.4 MB, 182 ms |
| `ban_reductions` | 492.1 MB, 67 ms | 168.3 MB, 165 ms |
| `distance_weight: 1.1` | 491.8 MB, 66 ms | 146.2 MB, 143 ms |
| price and `merged_keep_cost: :infinity` | 427.8 MB, 71 ms | 247.6 MB, 195 ms |
| plain | 1330.6 MB, 55 ms | 641.1 MB, 154 ms |

* A price is the one start that beats the default on both, and under the budget it is faster as well: 58 ms against 64 ms on CUDA, 153 ms against 180 ms on host. The times of the default are in part the search tying the gradients, which it cannot see the cost of without a time.
* `:mode`, `:recompute_views`, `:ban_materialized_backward`, `:ban_reductions`, `:merged_keep_cost` and `:distance_weight` are removed. The aggressive mode and the views give the same plans as each other and no better than the default. The ban on what the gradient materializes makes the cut alone worse than plain on three cases. The ban on reductions and the distance weight change nothing once there is a price, and a merged result that is never kept makes a price worse. The distance weight alone gives the fastest gradient on the host encoder, at 15% more memory on CUDA.
* `:recompute_price` and `:whole_recomputations` are left. Neither start is the best everywhere: a price alone on the CUDA encoder, a price with whole recomputations on the host one, and any of them on the dense models. The search does not try them itself yet.

### Timing

`:measure` returns bytes only. A `:time` function, when given, is called for the candidates the memory leaves to choose from: those that fit the budget, or those within `:memory_slack` of the least memory. With a tight budget that is one or two of eight, and the search takes 23 s against 46 s on the CUDA encoder and 2 s against 7 s on dense + GELU on host. Without `:time`, of the candidates that fit a budget and compute the same again, the one with the gradients left untied is kept. The gradient found under a budget is then within 5 ms of the one found with a time on all twelve cases, where it was up to 22 ms slower. Without a budget and without a time the least memory measured is kept, with no slack.

The search without a budget now finds 696.3, 692.1 and 419.4 MB on CUDA and 121.6, 104.9 and 145.4 MB on host, the least of every run above on all six.

## What XLA does by itself

The ties work around the order XLA runs instructions in, so two settings of XLA were tried on the plain gradient. Read from the XLA source: the GPU compiler schedules with the lowest of three orders by simulated peak, and runs its rematerialization pass after scheduling when the program is over a limit that defaults to 80% of the memory of the device; the CPU compiler schedules breadth-first unless `xla_cpu_scheduler_type` asks for the memory-optimized order.

On CUDA, with the limit brought down by `--xla_gpu_memory_limit_slop_factor` to about 1350, 810, 540 and 270 MB:

| | plain | limit 1350 MB | 810 MB | 540 MB | 270 MB | search |
| --- | --- | --- | --- | --- | --- | --- |
| dense + GELU | 2030.0 MB, 70 ms | 1912.6 MB, 77 ms | 1912.6 MB, 78 ms | 1912.6 MB, 78 ms | 1912.6 MB, 78 ms | 696.3 MB, 88 ms |
| dense + ReLU | 1224.7 MB, 69 ms | 1224.7 MB, 69 ms | 2030.0 MB, 73 ms | 2030.0 MB, 72 ms | 2030.0 MB, 72 ms | 692.1 MB, 74 ms |
| encoder | 1330.6 MB, 55 ms | 1280.3 MB, 58 ms | 1115.7 MB, 61 ms | 1120.9 MB, 62 ms | 1151.3 MB, 63 ms | 419.4 MB, 67 ms |

XLA's own rematerialization takes 6% off dense + GELU and 16% off the encoder, reaches none of the limits, and on dense + ReLU the program takes 66% more once the pass runs. The search finds the same plans under every limit.

On host, with the memory-optimized scheduler:

| | plain | plain, memory-optimized | search | search, memory-optimized |
| --- | --- | --- | --- | --- |
| dense + GELU | 432.0 MB | 419.4 MB | 121.6 MB | 104.9 MB |
| dense + ReLU | 281.0 MB | 297.8 MB | 104.9 MB, 113 ms | 92.3 MB, 131 ms |
| encoder | 641.1 MB | 511.7 MB | 145.4 MB | 186.5 MB |

It helps the encoder alone by 20% and the dense models under the search by 12 to 14%, and makes the encoder under the search 28% worse. Neither setting stands in for choosing what to keep, nor for the ties.

## From ties in the planner to marks

Written after the rest of this file. The planner had two options, `:tie_value` and `:tie_gradients`, that added barriers to fix the order the compiler runs the gradient in. Both worked around the order of one compiler, so they were built again in EXLA with no knowledge of gradients (`release_early:`), and then taken out of the planner.

Building them in EXLA showed that `:tie_gradients` did three things:

1. It made a later reader wait for the gradient of the weights. This is the tie.
2. It rewrote the gradients of the weights first. A `dot` computed again is shared between its readers, and the copy is made for the reader rewritten first, behind a barrier with what that reader waits for. Rewritten later, the gradient of the weights reads a copy that already waits for the reader it should run before, and no tie can then put it first.
3. It put a barrier around every operand of the gradient that had nothing to wait for. Such a barrier orders nothing and keeps the compiler from merging the operations on either side.

The third was a defect. Removing it took the CUDA encoder from 419.4 to 306.2 MB and host dense + ReLU from 104.9 to 92.3 MB, and tying the gradients stopped costing time on CUDA (85 ms tied and untied on dense + GELU, where it was 94 ms).

The second is a decision about where a result is computed again, which is the planner's, and it stayed. The first went to EXLA: the planner marks the gradient of each weight, and the value, with `early: true` metadata, and EXLA makes the other readers wait. The plan the search found at the time, ordered each way, in MB:

| | no ties | planner ties gradients | planner ties both | planner marks both, compiler ignores them | planner marks gradients | planner marks both | no marks, EXLA `:products` and `:outputs` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CUDA dense + GELU | 1275.1 | 696.3 | 696.3 | 1409.3 | 696.3 | 696.3 | 851.4 |
| CUDA dense + ReLU | 755.0 | 692.1 | 692.1 | 755.0 | 692.1 | 692.1 | 717.2 |
| CUDA encoder | 553.6 | 380.6 | 306.2 | 654.3 | 314.6 | 310.4 | 324.0 |
| host dense + GELU | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 | 121.6 |
| host dense + ReLU | 104.9 | 92.3 | 92.3 | 104.9 | 92.3 | 92.3 | 104.9 |
| host encoder | 140.7 | 134.4 | 134.4 | 134.4 | 126.0 | 123.9 | 138.6 |

With the search choosing its own plan, marks gave the same memory as ties on the four dense cases and less on the encoders (297.8 against 306.2 MB on CUDA, 123.9 against 134.4 MB on the host).

Three things were tried in EXLA on the way and dropped:

* A `:reductions` kind, which made the other readers of what a reduction starts from wait for it. It was the first attempt at the value of a loss and does not work as one: in a plan that computes results again the gradient reads copies, so nothing reads what the loss reads. `:outputs` replaced it.
* An `:all_products` kind that made element-wise readers wait as well. A barrier puts what goes through it in memory, and an element-wise reader is otherwise merged with what it reads.
* Making a reader wait through another operand when the one it shares with a product is a constant. On one plan of the CUDA encoder the marks take 310.4 MB where the planner's ties took 306.2 MB. XLA's list of what is live at the peak showed a broadcast of a constant, 16.8 MB, that a barrier had put in memory from the start of the program. Waiting through another operand removed it and lowered what is live at the peak from 474.0 to 457.2 MB, under the 465.6 MB of the planner's ties, but XLA's allocation stayed at 310.4 MB on that plan and on the six searches. The difference left is how XLA packs the buffers into one allocation.

## Measuring every candidate

`ALL=500` in `mc_search.exs` measures every candidate of a start. Run for the three starts on the six cases it is 850 compilations, and it answers what the search should measure.

* The candidate with the default copies and marks took the least memory of its estimate in all 18 lists. One with shared copies or without marks never did.
* Among those, the lowest estimate was the least measured in 15 lists. The other three are the CUDA encoder, where the least is one to four estimates up (297.8 MB against 309.3 MB for the lowest estimate of the start that has it).
* What is measured is the estimate plus a number of bytes that is nearly fixed for one model and client: 46.1 MB on host dense + GELU from the second estimate up, 12.6 MB on host dense + ReLU, 104.9 and 109.0 MB on CUDA, 54 to 88 MB on the host encoder. On the dense models these are multiples of the size of the weights, which is the gradient being put together.

The search before this measured two candidates of each estimate and, under a budget, a whole group of six once one fit, and it corrected the estimate by a ratio. It now measures one of each estimate, stops after two that take no less, measures the rest of a group only with a time function, and corrects by bytes. Without a budget it measures 4 to 6 candidates where it measured 8 to 12.

## `cond` and `while`

The planner had always treated the clauses of a `cond` as ordinary operations, and the first measurement of a model inside one (`mc_scoped.exs`) showed what that did: 1208.0 MB against 8871.0 MB for plain on CUDA, at 147 ms against 79 ms.

* Plain is that large because EXLA computes a result that two `cond`s read before both. The gradient reads the results of the function's clauses, so both clauses of the function run and are held.
* The plan was that slow because every product had moved out of the `if`s, the gradient of both clauses included. The copy of the condition was made to wait for the operands of the `cond` that depend on the seed, which are its clauses. And with the marks on, EXLA tied readers outside of a clause to products inside of it.
* Three changes: results computed in a clause are never kept, a copy read by a `cond` waits for nothing, and EXLA ties a reader only to a result of the same clause. All 62 products are then inside an `if`: 1216.3 MB at 77 ms.

A `while` gains nothing: 591.4 MB plain and planned, at 308 ms against 63 ms for the same layers without a loop. The gradient of `while` computes every state again from the first.

## Blocks

The first run of models built with Axon gained less than the ones written by hand, and `recompute: true` took more than plain on CUDA (2281.7 against 2147.5 MB on eight dense layers with GELU). The bias of each layer was suspected. `mc_axon_why.exs` compiles the model with and without a bias, and with the activation as Axon has it or written out, and prints what the plan keeps:

| activation | bias | plain | `recompute: true` | kept |
| --- | --- | --- | --- | --- |
| Axon's GELU | yes | 2147.5 MB | 2281.7 MB | 8 blocks and 9 `dot`s |
| Axon's GELU | no | 2147.5 MB | 2281.7 MB | 8 blocks and 9 `dot`s |
| GELU written out | yes | 2147.5 MB | 1224.7 MB | 9 `dot`s |
| GELU written out | no | 2147.5 MB | 1224.7 MB | 9 `dot`s |

Axon's activations are `Nx.block`s, and the planner lists a block with the operations it never computes again. The next layer's gradient reads the block's result, so it was kept next to the `dot` the block read. The gradient of a block already goes through its body, applied to the block's arguments. The planner now does the same before the gradient is taken, for a block whose body has only element-wise operations, reductions and views. With it the first two rows take 1224.7 MB, and the search goes from 1342.2 to 687.9 MB on the CUDA dense model and from 677.2 to 475.8 MB on the convolutions.

## Searching when the function is compiled

`recompute: true` was the default plan, which on CUDA can take more than plain, and `EXLA.Defn.Recompute.search/3` had to be called first for anything better. EXLA compiles a function when it is first called, with the shapes in hand, so the search moved there: `recompute: true` and `recompute: {:search, options}` search, and a list of options is one plan. The search measures the plain gradient too and leaves a gradient plain when no plan takes less. `search/3` is the same search with its result returned.

The first search traced the function with another compiler to list the candidates. It now traces it for EXLA, which matters since a compiler says which blocks it runs itself (`__runs_block__/1`): the planner replaces every other block by its body, not only those of element-wise operations.

## Schedules for the gradient of `while`

The gradient of `while` keeps one state and computes each of the others again from the first, in one loop that selects at each turn between a step of the function and a step of the gradient. `mc_while.exs` writes the backward loop by hand for dense + GELU layers, with nested loops and other choices of what is kept. CUDA, batch 32,768, one state 134.2 MB:

| steps | unrolled | the rule | keep all | one in K, a buffer per segment | one in K, computed again | one, computed again |
| --- | --- | --- | --- | --- | --- | --- |
| 8 (K 4) | 2030.0 MB, 61 ms | 591.4 MB, 301 ms | 1480.6 MB, 75 ms | 1212.2 MB, 83 ms | 679.5 MB, 88 ms | 541.1 MB, 108 ms |
| 16 (K 4) | 4177.5 MB, 125 ms | 625.0 MB, 1128 ms | 2554.3 MB, 151 ms | 1480.6 MB, 167 ms | 947.9 MB, 178 ms | 541.1 MB, 295 ms |
| 32 (K 8) | 8338.3 MB, 255 ms | 692.1 MB, 4445 ms | 4701.8 MB, 304 ms | 2017.5 MB, 340 ms | 947.9 MB, 437 ms | 541.1 MB, 909 ms |
| 64 (K 8) | 16928.2 MB, 514 ms | 826.3 MB, 18134 ms | 9013.6 MB, 614 ms | 2571.1 MB, 687 ms | 1497.4 MB, 880 ms | 541.1 MB, 3108 ms |

Host, batch 4096, one state 16.8 MB:

| steps | unrolled | the rule | keep all | one in K, a buffer per segment | one in K, computed again | one, computed again |
| --- | --- | --- | --- | --- | --- | --- |
| 8 (K 4) | 432.0 MB, 118 ms | 138.4 MB, 556 ms | 201.3 MB, 142 ms | 167.8 MB, 163 ms | 92.3 MB, 160 ms | 75.5 MB, 212 ms |
| 16 (K 4) | 868.2 MB, 241 ms | 205.5 MB, 2402 ms | 335.5 MB, 276 ms | 201.3 MB, 313 ms | 125.8 MB, 316 ms | 75.5 MB, 625 ms |
| 32 (K 8) | 1740.6 MB, 486 ms | 339.7 MB, 12585 ms | 604.0 MB, 537 ms | 268.4 MB, 621 ms | 125.8 MB, 824 ms | 75.5 MB, 2086 ms |
| 64 (K 8) | 3485.5 MB, 999 ms | not run | 1140.9 MB, 1065 ms | 335.5 MB, 1227 ms | 192.9 MB, 1647 ms | not run |

* The last column keeps what the rule keeps and is 3 to 6 times as fast, in less memory. So most of the rule's time is not the schedule: its one loop computes a step of the function and a step of the gradient at every turn and selects one.
* XLA updates a buffer carried by a loop in place. Keeping every state takes 20% more time than the unrolled program and half its memory, and less than half on the host.
* One state in K with a buffer per segment is within 35% of the unrolled time at 15% of its memory at 64 steps. One in K computed again needs no second buffer and works when the number of steps is not known before the loop runs, at 70% more time than unrolled.
* The gradients written by hand differ from the unrolled one by up to 6.5e-5 of the largest entry at 64 steps on CUDA at the default precision, and by 2e-7 on the host.

None of this is in the gradient rule. It would be a change to `Nx.Defn.Grad` on its own.

## Reversible layers

`mc_reversible.exs` has layers whose input can be computed from their output (`y1 = x1 + F(x2)`, `y2 = x2 + G(y1)`, with `F` and `G` dense + GELU), and a gradient written by hand that starts from the last output and computes each input back. CUDA, batch 32,768, activations of one layer 134.2 MB:

| layers | plain | search | reversible | gradient differs by | input computed back is off by |
| --- | --- | --- | --- | --- | --- |
| 8 | 2098.2 MB, 59 ms | 1158.7 MB, 66 ms | 436.2 MB, 78 ms | 4.2e-6 | 0.004 |
| 16 | 4228.9 MB, 120 ms | 2215.6 MB, 135 ms | 420.5 MB, 157 ms | 3.5e-5 | 0.10 |
| 32 | 8523.9 MB, 244 ms | 4363.1 MB, 291 ms | 420.5 MB, 318 ms | 0.72 | 230 |
| 32, `precision: :highest` | 8523.9 MB, 398 ms | 4363.1 MB, 462 ms | 420.5 MB, 557 ms | 6.9e-4 | 0.70 |
| 32, weights a third the size | 8523.9 MB, 242 ms | 4363.1 MB, 291 ms | 420.5 MB, 318 ms | 7.3e-6 | 6.9e-4 |

Host, batch 4096: 8 layers 410.0 MB and 99 ms plain, 152.0 MB and 101 ms with the search, 75.5 MB and 88 ms reversible; 32 layers 1668.3 MB and 392 ms, 554.7 MB and 512 ms, 125.8 MB and 355 ms, with a gradient off by 1.6e-3 (2.3e-7 with the smaller weights).

* The memory does not grow with the number of layers, and it takes 30% more time than plain on CUDA and less than plain on the host.
* No barrier is needed. The input computed back is another expression than the input the forward pass had, so the compiler has nothing to merge. With a barrier around each layer it takes 150 MB more.
* The error of computing an input back grows with every layer, by a factor that depends on the weights. With these weights 32 layers on CUDA give a wrong gradient, at the default precision of products on the GPU and less so at the highest. With weights a third the size the same depth is exact to 7e-6. A model has to be built for this, and it is a choice of the model, not something a plan can make for code that was not written this way.
* The search gains less on this model than on a plain stack of layers (it leaves half), since each layer's sum is read by the next two.

## Not done

* No EXLA test in the suite. EXLA is covered only by the gradient comparison in the benchmark.
* Vectorized inputs, `while`, `cond`, hooks, higher-order gradients and `stop_grad`/`custom_grad` inside the function have no tests.
* With the autotuner on, the conservative mode compiled to more memory than plain on dense + ReLU in four of six compilations, by 17 to 117 MB. Whether the barriers make that more likely is not known.
* XLA's GPU backend has its own rematerialization pass, which acts only when a program would not fit in device memory. How the two interact has not been tested.
* Under the evaluator the barrier does nothing, so results are both held and computed again.
* The entry point is a separate function. Where it should live (an option of `grad`, a compiler option, inside a checkpoint region) is open.

## Tests

9 new tests in `nx/test/nx/defn/recompute_test.exs`: the minimum cut on small graphs, the plan for small functions, and gradients equal to `Nx.Defn.value_and_grad/2` in both modes. Nx suite: 1278 doctests, 2663 tests, 0 failures (run before the options were added; the 9 tests were rerun after each change).

🤖 Generated with [Claude Code](https://claude.com/claude-code)


Draft comment for openxla/xla#56210. Not posted.

The larger schedule is the one `DFSMemoryScheduler` produces, and the order of its walk explains the deferred products.

### Which scheduler produced each schedule

Both compilations of `4 1024 262144` were replayed from their kept autotune caches with `--xla_dump_hlo_pass_re=.*`, which gives the module just before scheduling and the module as scheduled. `DFSMemoryScheduler::Run` was then reimplemented outside XLA and run on the first of those.

| Compilation | Order of the reimplemented depth-first walk | Peak of that order | Peak of the order XLA chose |
| --- | --- | --- | --- |
| 7220 MiB | the same as XLA's, instruction for instruction | 7284 MiB | 7284 MiB |
| 5180 MiB | differs from XLA's at the second instruction | 8256 MiB | 5212 MiB |

So `DefaultMemoryScheduler` kept the depth-first order in the first compilation and one of the other two in the second. The peaks are before rematerialization, as in the listing above.

### Why the walk defers the products

The root adds the four weight gradients. The walk visits the root's operands in decreasing order of the accumulated `extra_users` counter, then of `total_sizes`:

| Root operand | `extra_users` | `total_sizes` |
| --- | --- | --- |
| `custom-call.2` | 21 | 12016680960 |
| `custom-call.7` | 21 | 12012486656 |
| `custom-call.0` | 18 | 10909384704 |
| `custom-call.1` | 13 | 9789505536 |

The operand with the most history is the weight gradient that needs the whole backward chain. Visiting it first computes every layer's gradient before any other weight gradient runs, so each of those gradients and the activation it is paired with stay alive until the walk returns to the root for the next operand.

With the comparison reversed, so that the operand with the least history is visited first, the same graph gives 6260 MiB for the first compilation and 5204 MiB for the second.

The comment by `dimvar` in `DFSMemoryScheduler::Run` already questions accumulating sizes over an instruction's history. On a larger program (the gradient of 32 layers with recomputed blocks, about 4000 instructions) `extra_users` is at its cap of `total_hlos` for every operand of the root, so `total_sizes` alone decides the order. For the deepest instructions that counter is capped too, at `cumulative_total_size`, which depends on where the instruction sits in `MakeInstructionPostOrder`. Two inputs that state the same dependencies then get very different depth-first orders: 318 MiB for one and 580 MiB for the other by the scheduler's own estimate.

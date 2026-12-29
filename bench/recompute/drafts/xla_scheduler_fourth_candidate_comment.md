Draft comment for openxla/xla#56210. Not posted. Replaces xla_scheduler_defers_weight_gradients_followup.md.

Open before posting: the tool has to be reachable. LINK below is a placeholder for wherever `sched_probe.cc` and its `BUILD` file are published.

---

The larger schedule is the order `DFSMemoryScheduler` produces. One more candidate in `DefaultMemoryScheduler` brings the cuBLAS compilation most of the way to the Triton one, and a local search on top of it closes the rest.

### How this was measured

The modules dumped just before scheduling were scored outside the compiler. A standalone binary (LINK, one file built against 8dcd1021c7, no change to XLA) parses a module, runs a scheduler on it through `ComputationSchedulerAlgorithm::Run` and prints the peak that `HeapSimulator` reports. The four modules are the two compilations each of `4 1024 262144` and `8 1024 262144`, replayed from their kept autotune caches.

| Module | list | dfs | post-order | New candidate | New candidate, then local search |
| --- | --- | --- | --- | --- | --- |
| 4 layers, cuBLAS | 8268 | 8260 | 9232 | 7236 | 6212 |
| 4 layers, Triton | 6220 | 9232 | 9232 | 6212 | 6212 |
| 8 layers, cuBLAS | 16492 | 16468 | 17440 | 11348 | 10324 |
| 8 layers, Triton | 10344 | 17440 | 17440 | 10324 | 10324 |

Peaks are in MiB. The binary uses a default `AliasInfo`, and in all four modules the cheapest of the first three columns is 1040 to 1056 MiB above the temp size JAX reported for that compilation (7220, 5180, 15412 and 9288 MiB). These are simulator figures. None of the new orders has been run on a GPU.

### The candidate

It reuses the list scheduler's order and changes only when each instruction runs:

1. Run `ListMemoryScheduler`.
2. Walk the computation depth-first from the root, visiting the operands of each instruction in the order the list scheduler placed them. Every instruction is then delayed until something reads it.
3. Go through that order once more and run an instruction as soon as its operands exist when it frees more bytes than it defines.

Choosing this order took about twice as long as the list scheduler at every size tried: 3.0 ms against 1.3 ms on a module of 4,497 instructions, and 152 ms against 72 ms on a synthetic one of 72,003.

### The local search

It starts from the cheapest of the four orders. For each instruction that defines bytes it tries two moves, to just after its last operand and to just before its first reader, and keeps a move when the simulated peak drops. It makes at most three passes and tries at most 400 instructions in each.

Every try is one run of the heap simulator, so the cost is of a different order: 0.5 to 4 ms on the modules above, 0.2 to 1.0 s on modules of 2,600 to 4,500 instructions, and 6 s at 18,000. It would need a budget or a flag.

### Other programs

On ten ordinary JAX gradients (dense stacks with ReLU, GELU and tanh, residual blocks, layer normalization, convolutions, attention and an autoencoder) the candidate gives the same peak as the list scheduler to within 1 KiB, and the list scheduler is already the cheapest of the three there.

On 360 small synthetic graphs (random graphs, trees, branches from one source, forward and backward chains) the candidate on its own is worse than the cheapest of the existing three on 167 and better on 30. It is only useful as one more candidate for the simulator to choose from, not in place of any of them. The local search lowered the chosen peak on 68 of these graphs and cannot raise it.

### Question

Is a PR that adds the candidate to `DefaultMemoryScheduler` of interest, and would the local search be wanted with it?

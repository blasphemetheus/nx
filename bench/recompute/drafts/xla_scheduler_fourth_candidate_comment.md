Draft comment for openxla/xla#56210. Not posted.

The tool is published on the branch `tools/sched-probe` of blasphemetheus/og_xla (commit 775b1aa5, one commit on top of upstream 8dcd1021c7). The link below is a permalink to that commit.

Left out on purpose:

- List-lazy-eager, the candidate an earlier version of this draft proposed. It reaches 7236 and 11348 MiB on the cuBLAS modules where the backward order reaches 6212 and 10324, and costs about the same. It gains on 14 synthetic graphs the backward order does not, so it could be offered later as a fifth.
- Peak repair and local search. They are never worse than their start but cost 20 or more simulations each (results/xla_sched_probe_local_budget.txt).
- The checkpointed Nx programs, where the backward order gives 79.75 MiB against 298 to 560. They need their own explanation and are not what the issue is about.

Figures come from results/xla_sched_probe_simulation_timings.tsv (peaks and times on the real programs and the large graphs) and results/xla_sched_probe_synthetic_peaks.tsv (the 360 synthetic graphs).

---

The larger schedule is the order `DFSMemoryScheduler` produces. One more candidate in `DefaultMemoryScheduler` brings the cuBLAS compilation down to the Triton one at both sizes.

### How this was measured

The modules dumped just before scheduling were scored outside the compiler. A standalone binary ([`sched_probe`](https://github.com/blasphemetheus/og_xla/tree/775b1aa5409e0a12f6ca92645f8a76ed824e4a63/xla/tools/sched_probe), one file built against 8dcd1021c7, no change to XLA) parses a module, runs a scheduler on it through `ComputationSchedulerAlgorithm::Run` and prints the peak that `HeapSimulator` reports. The four modules are the two compilations each of `4 1024 262144` and `8 1024 262144`, replayed from their kept autotune caches.

| Module | list | dfs | post-order | New candidate |
| --- | --- | --- | --- | --- |
| 4 layers, cuBLAS | 8268 | 8260 | 9232 | 6212 |
| 4 layers, Triton | 6220 | 9232 | 9232 | 6212 |
| 8 layers, cuBLAS | 16492 | 16468 | 17440 | 10324 |
| 8 layers, Triton | 10344 | 17440 | 17440 | 10324 |

Peaks are in MiB. The binary uses a default `AliasInfo`, and in all four modules the cheapest of the first three columns is 1040 to 1056 MiB above the temp size JAX reported for that compilation (7220, 5180, 15412 and 9288 MiB). These are simulator figures. The new order has not been run on a GPU.

### The candidate

It is the list scheduler's rule applied from the root backwards:

1. Start with the root. An instruction can be placed once every instruction that reads it, or has to run after it, is placed.
2. Of the instructions that can be placed, take the one that adds the fewest bytes to what is live. Its cost is the bytes of the values it reads that nothing placed so far reads, minus the bytes it defines.
3. Reverse the result.
4. Go through that order once and run an instruction as soon as its operands exist when it frees more bytes than it defines.

In the cuBLAS modules each weight gradient reads a 1 GiB product that nothing else reads. Going forwards, computing that product only adds memory, so it is put off and the activations it would release stay live. Going backwards, the weight gradient is placed first and its product is placed right before it.

### Cost

The ready instructions sit in a priority queue, and an instruction is scored again only when a value it reads or defines becomes live or stops being live. Times are in milliseconds, the best of three runs.

| Instructions | list, choosing the order | New candidate, choosing the order | One heap simulation | The three existing candidates, in total | New candidate, in total |
| --- | --- | --- | --- | --- | --- |
| 97 (8 layers, cuBLAS) | 0.03 | 0.06 | 0.05 | 0.21 | 0.11 |
| 4,497 | 1.1 | 2.5 | 1.3 | 5.8 | 3.8 |
| 18,056 (synthetic) | 8.1 | 12.9 | 15.0 | 55.7 | 27.8 |
| 72,003 (synthetic) | 69.8 | 103.5 | 126.2 | 464.8 | 229.7 |

A total is the time to choose the order plus one simulation of it. Across 28 modules the new candidate added between 42% and 81% to the time the three existing candidates take together.

### Other programs

On ten ordinary JAX gradients (dense stacks with ReLU, GELU and tanh, residual blocks, layer normalization, convolutions, attention and an autoencoder) the list scheduler is the cheapest of the three. The candidate gives the same peak on nine of them and a higher one on the layer normalization program, 290.0 MiB against 274.3.

On 360 small synthetic graphs (random graphs, trees, branches from one source, forward and backward chains) the candidate on its own is better than the cheapest of the existing three on 56 and worse on 71, by up to 2.55 times. On four larger random graphs it is worse on all of them, by up to 48 times at 72,003 instructions. It is only useful as one more candidate for the simulator to choose from, not in place of any of them.

### Question

Is a PR that adds this candidate to `DefaultMemoryScheduler` of interest?

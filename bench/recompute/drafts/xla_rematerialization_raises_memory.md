Title: [XLA:GPU] HloRematerialization can nearly double peak memory when it cannot reach the limit

I was making a feature that did rematerialization in an elixir context and I saw that XLA has a rematerialization pass. It only runs in my understanding when there is memory pressure. But the existing remat pass can malfunction, or result in using more memory than before the pass. Specifically when a program is over the GPU memory limit and remat can't bring it under, there are some circumstances in which the pass will increase the peak memory use. This is visible with the following message:

```
Can't reduce memory use below 28.79GiB (30912335052 bytes) by rematerialization; only reduced to 56.11GiB (60246982656 bytes), down from 29.12GiB (31272730624 bytes) originally
```

The stack that I noticed this behavior on was EXLA which uses XLA. I am presenting code snippets in python as the JAX ecosystem is assumed to be more familiar to the maintainers of XLA.

I ran into this while building a prototype of activation checkpointing for the elixir ecosystem. There's different conceptions of how to write checkpointing, I mean for a block of code, be able to specify that a specific collection of tensors be recomputed at each use (theres another conception of it that means tensors are computed in the forward pass and held to the backward pass). For my purposes both are different shapes that a program can be written (really arranged as a math problem) in. I was looking into making a system that tries to optimize the shape to save on peak memory used in a similar amount of time to default behavior. The idea is stolen from pytorch, their min-cut optimization that happens automatically based on heuristics. In this work I turned off the autotuner to reduce noise in my measurements so I can better have an idea of what reduces peak memory and time and what is run-to-run variance. Without the autotuner there is no run to run variance, with it there is a bunch because different shapes are found.

I myself use claude a bunch for this work, which produces tiresome to read public facing text. I've done my best to present what I think is an unintended behavior as a problem that exists in XLA. All of this work and these software products that I am attempting to contribute to are somewhat new to me, so forgive me if I have been led astray by clanker text (to believe something that isn't a problem is worth flagging). I believe it is worth flagging. I have run the reproductions myself and can vouch for the table of behavior on my system.

### Reproduction

The gradient of a stack of dense ReLU layers, compiled but not run:

```python
import sys

import jax
import jax.numpy as jnp

layers, width, batch = map(int, sys.argv[1:4])


def loss(w, x):
    for i in range(layers):
        x = jnp.maximum(x @ w[i], 0)
    return jnp.sum(x)


w = jax.ShapeDtypeStruct((layers, width, width), jnp.float32)
x = jax.ShapeDtypeStruct((batch, width), jnp.float32)
compiled = jax.jit(jax.grad(loss)).lower(w, x).compile()
print(f"jax {jax.__version__}: {compiled.memory_analysis().temp_size_in_bytes / 2**20:.1f} MiB")
```

This was run on an RTX 5090 (32607 MiB) with jax and jaxlib 0.12.3.dev20261224 from the nightly index and the CUDA 13 plugin. `--xla_gpu_autotune_level=0` is set in every run so that each compilation gives the same program.

| Arguments | Other flags | Limit | Temp memory |
| --- | --- | --- | --- |
| `28 1024 262144` | `--xla_disable_hlo_passes=rematerialization` | | 29712 MiB |
| `28 1024 262144` | none | 28.79 GiB | 56336 MiB |
| `8 1024 32768` | none | not reached | 1168 MiB |
| `8 1024 32768` | `--xla_gpu_memory_limit_slop_factor=3` | 991 MiB | 1936 MiB |
| `4 1024 32768` | none | not reached | 656 MiB |
| `4 1024 32768` | `--xla_gpu_memory_limit_slop_factor=2` | 656 MiB | 912 MiB |

The first pair uses the default limit. The other two lower the limit with the slop factor so that the same thing shows on a small program; the factor needed depends on the memory of the device.

### What the pass does

(This reading of the schedule is AI assisted. Suffice it to say that things go in a different order, entailing different amounts of memory are held at different times. Small results are recomputed late and hold their operands until then. This results in using more peak memory, which I take it is probably unintended. The code snippet included is one such condition but there are presumably more).

The schedule of the four layer program before the pass, from `--xla_dump_hlo_pass_re=remat`, with the memory live at each instruction. Results under 10 MiB are left out. `gemm_fusion_dot_general.11` to `.14` are the layer outputs, the `loop_*_fusion` results are the gradients flowing back, and `gemm_fusion_dot.4` to `.7` are the weight gradients of each layer.

```
 128 MiB  gemm_fusion_dot_general.11  (128 MiB)
 256 MiB  gemm_fusion_dot_general.12  (128 MiB)
 384 MiB  gemm_fusion_dot_general.13  (128 MiB)
 512 MiB  gemm_fusion_dot_general.14  (128 MiB)
 640 MiB  loop_select_fusion          (128 MiB)
 528 MiB  gemm_fusion_dot.4           (16 MiB)  <- loop_select_fusion, gemm_fusion_dot_general.13
 656 MiB  gemm_fusion_dot_general.16  (128 MiB)
 656 MiB  loop_multiply_fusion.2      (128 MiB)
 416 MiB  gemm_fusion_dot.5           (16 MiB)  <- loop_multiply_fusion.2, gemm_fusion_dot_general.12
 544 MiB  gemm_fusion_dot_general.18  (128 MiB)
 544 MiB  loop_multiply_fusion.1      (128 MiB)
 304 MiB  gemm_fusion_dot.6           (16 MiB)  <- loop_multiply_fusion.1, gemm_fusion_dot_general.11
 432 MiB  gemm_fusion_dot_general.20  (128 MiB)
 432 MiB  loop_multiply_fusion        (128 MiB)
 192 MiB  gemm_fusion_dot.7           (16 MiB)  <- loop_multiply_fusion
```

Each weight gradient is computed as soon as its two operands exist, and both operands are freed after it. After the pass:

```
 128 MiB  gemm_fusion_dot_general.11        (128 MiB)
 256 MiB  gemm_fusion_dot_general.12        (128 MiB)
 256 MiB  gemm_fusion_dot_general.13        (128 MiB)
 384 MiB  gemm_fusion_dot_general.14        (128 MiB)
 512 MiB  loop_select_fusion                (128 MiB)
 512 MiB  gemm_fusion_dot_general.16        (128 MiB)
 640 MiB  loop_multiply_fusion.2            (128 MiB)
 512 MiB  gemm_fusion_dot_general.18.remat  (128 MiB)
 640 MiB  loop_multiply_fusion.1            (128 MiB)
 640 MiB  gemm_fusion_dot_general.13.remat3 (128 MiB)
 768 MiB  gemm_fusion_dot_general.11.remat5 (128 MiB)
 896 MiB  gemm_fusion_dot_general.20.remat2 (128 MiB)
1024 MiB  loop_multiply_fusion              (128 MiB)
 912 MiB  gemm_fusion_dot.7                 (16 MiB)  <- loop_multiply_fusion
 800 MiB  gemm_fusion_dot.4.remat           (16 MiB)  <- loop_select_fusion, gemm_fusion_dot_general.13.remat3
 560 MiB  gemm_fusion_dot.5.remat           (16 MiB)  <- loop_multiply_fusion.2, gemm_fusion_dot_general.12
 320 MiB  gemm_fusion_dot.6.remat           (16 MiB)  <- loop_multiply_fusion.1, gemm_fusion_dot_general.11.remat5
```

Three of the four weight gradients were rematerialized and now sit at the end, next to the instruction that reads them. Each is 16 MiB and has two 128 MiB operands, so `loop_select_fusion`, `loop_multiply_fusion.2` and `loop_multiply_fusion.1` stay live to the end of the backward pass where they used to be freed within the next layer.

Two layer outputs were also rematerialized, and one of the copies, `gemm_fusion_dot_general.13.remat3`, is computed five large instructions before anything reads it.

The peak goes from 656 MiB to 1024 MiB, which with the 16 MiB output matches the 672.00MiB and 1.02GiB in the warning for this program. The larger programs show the same pattern: at eight layers seven of the eight weight gradients end up at the end.

The dumps contain no `.remat_compressed` instructions, so compression is not involved.

### Expected

A program that the pass cannot bring under the limit should come out no larger than it went in, for example by keeping the schedule the pass started from when its result has a higher peak.

(A remat pass is meant to reduce peak memory I assume, not increase it. The fact that it can be increased probably points to something that could be changed to eliminate this behavior.)

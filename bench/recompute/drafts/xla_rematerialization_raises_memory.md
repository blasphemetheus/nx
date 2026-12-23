Draft for openxla/xla. Not posted.

Title: [XLA:GPU] HloRematerialization can nearly double peak memory when it cannot reach the limit

When a program is over the GPU memory limit and rematerialization cannot bring
it under, the pass can leave the program using much more memory than it
started with. The pass reports the increase itself:

```
Can't reduce memory use below 28.79GiB (30912335052 bytes) by rematerialization; only reduced to 56.11GiB (60246982656 bytes), down from 29.12GiB (31272730624 bytes) originally
```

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

On an RTX 5090 (32607 MiB) with jax and jaxlib 0.12.3.dev20261223 from the
nightly index and the CUDA 13 plugin. `--xla_gpu_autotune_level=0` is set in
every run so that each compilation gives the same program.

| Arguments | Other flags | Limit | Temp memory |
| --- | --- | --- | --- |
| `28 1024 262144` | `--xla_disable_hlo_passes=rematerialization` | | 29712 MiB |
| `28 1024 262144` | none | 28.79 GiB | 56336 MiB |
| `8 1024 32768` | none | not reached | 1168 MiB |
| `8 1024 32768` | `--xla_gpu_memory_limit_slop_factor=3` | 991 MiB | 1936 MiB |
| `4 1024 32768` | none | not reached | 656 MiB |
| `4 1024 32768` | `--xla_gpu_memory_limit_slop_factor=2` | 656 MiB | 912 MiB |

The first pair uses the default limit. The other two lower the limit with the
slop factor so that the same thing shows on a small program; the factor needed
depends on the memory of the device.

### What the pass does

The schedule of the four layer program before the pass, from
`--xla_dump_hlo_pass_re=remat`, with the memory live at each instruction.
Results under 10 MiB are left out. `gemm_fusion_dot_general.11` to `.14` are
the layer outputs, the `loop_*_fusion` results are the gradients flowing back,
and `gemm_fusion_dot.4` to `.7` are the weight gradients of each layer.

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

Each weight gradient is computed as soon as its two operands exist, and both
operands are freed after it. After the pass:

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

Three of the four weight gradients were rematerialized and now sit at the end,
next to the instruction that reads them. Each is 16 MiB and has two 128 MiB
operands, so `loop_select_fusion`, `loop_multiply_fusion.2` and
`loop_multiply_fusion.1` stay live to the end of the backward pass where they
used to be freed within the next layer. Two layer outputs were also
rematerialized, and one of the copies, `gemm_fusion_dot_general.13.remat3`, is
computed five large instructions before anything reads it.

The peak goes from 656 MiB to 1024 MiB, which with the 16 MiB output matches
the 672.00MiB and 1.02GiB in the warning for this program. The larger
programs show the same pattern: at eight layers seven of the eight weight
gradients end up at the end.

The dumps contain no `.remat_compressed` instructions, so compression is not
involved.

### Expected

A program that the pass cannot bring under the limit should come out no larger
than it went in, for example by keeping the schedule the pass started from
when its result has a higher peak.

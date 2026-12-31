Draft for openxla/xla. Not posted.

Title: [XLA:GPU] Memory scheduler leaves small matmuls to the end and nearly doubles peak memory

The gradient of a stack of dense ReLU layers compiles to one of two schedules with default flags, depending on which matmul backend the autotuner picks. One of them needs up to 1.9 times the memory of the other. The larger one is not forced by the backend choice: moving a few instructions of that same schedule earlier brings its peak back down.


(This is opened from the same session as #56206. it's christmas eve, I'm saying open the issue now without rephrasing it in my own words)

### Reproduction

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

On an RTX 5090 (32607 MiB) with jax and jaxlib 0.12.3.dev20261224 from the nightly index and the CUDA 13 plugin, with no `XLA_FLAGS` other than the dump and cache directories. Each program was compiled four times, each time with an empty autotune cache:

| Arguments | Temp memory of the four compilations |
| --- | --- |
| `4 1024 262144` | 7216, 7220, 5180, 7220 MiB |
| `8 1024 262144` | 15408, 15412, 9288, 15412 MiB |
| `26 1024 262144` | 52276, 28840, 52276, 27796 MiB |

The last program fits the card in one compilation and is 19 GiB over it in the next.

A compilation can be repeated exactly by keeping its cache: `--xla_autotune_cache_dir=DIR` on the first run, and the same directory with `--xla_autotune_cache_mode=AUTOTUNE_CACHE_MODE_READ` afterwards. Replayed three times each, the 7220 MiB cache gave 7220 MiB every time and the 5180 MiB cache gave 5180 MiB.

With a batch of 32768 or 131072, ten compilations of the eight layer program all gave the smaller schedule.

### What differs

In the smaller schedule the weight gradient of each layer is one Triton GEMM fusion that takes the ReLU with it. In the larger one the autotuner picked cuBLAS for those products, so each needs the ReLU of a layer output as a separate 1 GiB result first.

The schedule of the 7220 MiB compilation of the four layer program before rematerialization, from `--xla_dump_hlo_pass_re=remat`, with the memory live at each instruction. Results under 10 MiB are left out. `gemm_fusion_dot_general.12` to `.14` and `custom-call.3` are the layer outputs, the `loop_*_fusion` results are the gradients flowing back, `fusion.37` to `.39` are the separate ReLU results, and `custom-call.0`, `.1`, `.2` and `.7` are the weight gradients.

```
1060 MiB  custom-call.3               (1056 MiB)
2080 MiB  gemm_fusion_dot_general.12  (1024 MiB)
3104 MiB  gemm_fusion_dot_general.13  (1024 MiB)
4128 MiB  gemm_fusion_dot_general.14  (1024 MiB)
5152 MiB  loop_select_fusion          (1024 MiB)
5188 MiB  custom-call.4               (1056 MiB)
6208 MiB  loop_multiply_fusion.2      (1024 MiB)
6212 MiB  custom-call.5               (1056 MiB)
7232 MiB  loop_multiply_fusion.1      (1024 MiB)
7200 MiB  fusion.39                   (1024 MiB)  <- custom-call.3
7248 MiB  custom-call.2               (48 MiB)    <- fusion.39, loop_multiply_fusion.1
7284 MiB  custom-call.6               (1056 MiB)
7280 MiB  loop_multiply_fusion        (1024 MiB)
5216 MiB  custom-call.7               (48 MiB)    <- loop_multiply_fusion
5216 MiB  fusion.38                   (1024 MiB)  <- gemm_fusion_dot_general.12
4240 MiB  custom-call.0               (48 MiB)    <- fusion.38, loop_multiply_fusion.2
3216 MiB  fusion.37                   (1024 MiB)  <- gemm_fusion_dot_general.13
2240 MiB  custom-call.1               (48 MiB)    <- fusion.37, loop_select_fusion
```

`custom-call.1` could run as soon as `loop_select_fusion` exists and is the last instruction instead, so `loop_select_fusion` is held through the whole backward pass. `custom-call.0` holds `loop_multiply_fusion.2` the same way.

Moving `custom-call.1` and `custom-call.0`, each with its ReLU result, to just after their operands gives this order of the same instructions:

```
1060 MiB  custom-call.3               (1056 MiB)
2080 MiB  gemm_fusion_dot_general.12  (1024 MiB)
3104 MiB  gemm_fusion_dot_general.13  (1024 MiB)
4128 MiB  gemm_fusion_dot_general.14  (1024 MiB)
5152 MiB  loop_select_fusion          (1024 MiB)
5152 MiB  fusion.37                   (1024 MiB)  <- gemm_fusion_dot_general.13
5200 MiB  custom-call.1               (48 MiB)    <- fusion.37, loop_select_fusion
5236 MiB  custom-call.4               (1056 MiB)
5232 MiB  loop_multiply_fusion.2      (1024 MiB)
4176 MiB  fusion.38                   (1024 MiB)  <- gemm_fusion_dot_general.12
4224 MiB  custom-call.0               (48 MiB)    <- fusion.38, loop_multiply_fusion.2
4260 MiB  custom-call.5               (1056 MiB)
4256 MiB  loop_multiply_fusion.1      (1024 MiB)
3200 MiB  fusion.39                   (1024 MiB)  <- custom-call.3
3248 MiB  custom-call.2               (48 MiB)    <- fusion.39, loop_multiply_fusion.1
3284 MiB  custom-call.6               (1056 MiB)
3280 MiB  loop_multiply_fusion        (1024 MiB)
1216 MiB  custom-call.7               (48 MiB)    <- loop_multiply_fusion
```

The second listing was computed from the dump by a script, not compiled. The same script gives 7284 MiB for the schedule XLA produced, against the 7220 MiB XLA reports for it. For the larger programs every cuBLAS call was moved, with the results only it reads, to just after its other operands:

| Program | Peak of XLA's schedule | Peak with the calls moved |
| --- | --- | --- |
| 4 layers | 7284 MiB | 5236 MiB |
| 8 layers | 15476 MiB | 9332 MiB |
| 26 layers | 52340 MiB | 27764 MiB |

Each weight gradient takes two steps: a 1 GiB result is made, and the product that reads it then frees it together with a 1 GiB gradient. The first step on its own only adds memory, which may be why it is left for later.

At 26 layers the schedule is over the memory limit, so rematerialization runs on it. In one of the three such compilations it brought the program back to 28840 MiB; in the other two it changed nothing.

### Expected

The four layer program should need about 5.1 GiB whichever backend the autotuner picks. The cuBLAS compilation has an order of its instructions that peaks at 5236 MiB, close to the 5212 MiB of the Triton one, and the scheduler picks an order that peaks at 7284 MiB instead.
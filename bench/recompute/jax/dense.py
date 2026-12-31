# The plain gradient of the dense benchmark models, compiled by JAX.
# Usage: python dense.py relu|gelu LAYERS WIDTH BATCH
# Prints the temporary memory XLA reports for the compiled program and the
# median time of a run. XLA_FLAGS is read from the environment.
import sys
import time

import jax
import jax.numpy as jnp

model, layers, width, batch = sys.argv[1], *map(int, sys.argv[2:5])


def activation(h):
    if model == "relu":
        return jnp.maximum(h, 0)
    return h * (0.5 * (1.0 + jax.scipy.special.erf(h / 1.4142135)))


def loss(w, x):
    for i in range(layers):
        x = activation(x @ w[i])
    return jnp.sum(x)


w = 0.03 * jax.random.normal(jax.random.key(1), (layers, width, width), jnp.float32)
x = jax.random.normal(jax.random.key(2), (batch, width), jnp.float32)

gradient = jax.jit(jax.value_and_grad(loss))
compiled = gradient.lower(w, x).compile()
memory = compiled.memory_analysis().temp_size_in_bytes

jax.block_until_ready(compiled(w, x))
times = []
for _ in range(15):
    start = time.perf_counter()
    jax.block_until_ready(compiled(w, x))
    times.append(time.perf_counter() - start)

print(f"jax {jax.__version__} {jax.devices()[0]} {model}: {memory / 1e6:.1f} MB, {sorted(times)[7] * 1000:.1f} ms")

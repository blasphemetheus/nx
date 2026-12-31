# A hand-written gradient of the dense GELU model that keeps the results of
# the dots and computes each layer's activation again where the backward pass
# reads it. The copy is tied to the gradient that reaches the layer with an
# optimization barrier, so that it is not merged with the forward one.
# With "value tied" the loss value and the first gradient operation are behind
# one barrier as well, so that the value is computed before the backward pass.
# Usage: python gelu_recompute.py LAYERS WIDTH BATCH
import sys
import time

import jax
import jax.numpy as jnp

layers, width, batch = map(int, sys.argv[1:4])


def gelu(h):
    return h * (0.5 * (1.0 + jax.scipy.special.erf(h / 1.4142135)))


def gelu_slope(h):
    return 0.5 * (1.0 + jax.scipy.special.erf(h / 1.4142135)) + h * jnp.exp(-0.5 * h * h) * 0.3989423


def loss(w, x):
    for i in range(layers):
        x = gelu(x @ w[i])
    return jnp.sum(x)


def recomputing(tie):
    def gradient(w, x):
        first, sums = x, []
        for i in range(layers):
            sums.append(x @ w[i])
            x = gelu(sums[-1])
        value = jnp.sum(x)
        delta = gelu_slope(sums[-1])
        if tie:
            value, delta = jax.lax.optimization_barrier((value, delta))
        grads = [None] * layers
        for i in reversed(range(layers)):
            if i > 0:
                kept, delta = jax.lax.optimization_barrier((sums[i - 1], delta))
                grads[i] = gelu(kept).T @ delta
                delta = (delta @ w[i].T) * gelu_slope(sums[i - 1])
            else:
                grads[i] = first.T @ delta
        return value, jnp.stack(grads)

    return gradient


w = 0.03 * jax.random.normal(jax.random.key(1), (layers, width, width), jnp.float32)
x = jax.random.normal(jax.random.key(2), (batch, width), jnp.float32)

reference = None
for name, function in [
    ("value_and_grad", jax.value_and_grad(loss)),
    ("recomputing", recomputing(False)),
    ("recomputing, value tied", recomputing(True)),
]:
    compiled = jax.jit(function).lower(w, x).compile()
    memory = compiled.memory_analysis().temp_size_in_bytes
    value, grads = jax.block_until_ready(compiled(w, x))
    reference = grads if reference is None else reference
    times = []
    for _ in range(15):
        start = time.perf_counter()
        jax.block_until_ready(compiled(w, x))
        times.append(time.perf_counter() - start)
    difference = float(jnp.max(jnp.abs(grads - reference)) / jnp.max(jnp.abs(reference)))
    print(f"{name}: {memory / 1e6:.1f} MB, {sorted(times)[7] * 1000:.1f} ms, gradient difference {difference:.1e}")

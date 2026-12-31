# A hand-written gradient of the dense GELU model that keeps nothing from the
# forward pass: for each layer the backward pass computes that layer's input
# again from the input of the model. Each recomputation starts behind an
# optimization barrier with the gradient that reaches the layer, so that it is
# not merged with the forward pass.
#
# The three versions compute the same. "value tied" puts the loss value behind
# one more barrier with the first gradient, and "value and last tied" the
# gradient of the last weights as well, so that both are computed before the
# rest of the backward pass.
# Usage: python gelu_checkpoint.py LAYERS WIDTH BATCH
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


def checkpointed(tie):
    def gradient(w, x):
        layer_input = x
        for i in range(layers - 1):
            layer_input = gelu(layer_input @ w[i])
        last_sum = layer_input @ w[layers - 1]
        value = jnp.sum(gelu(last_sum))
        delta = gelu_slope(last_sum)

        grads = [None] * layers
        if tie == "value":
            value, delta = jax.lax.optimization_barrier((value, delta))
        grads[layers - 1] = layer_input.T @ delta
        if tie == "value and last":
            value, grads[layers - 1], delta = jax.lax.optimization_barrier((value, grads[layers - 1], delta))

        for i in reversed(range(layers - 1)):
            layer_input, delta = jax.lax.optimization_barrier((x, delta))
            for j in range(i):
                layer_input = gelu(layer_input @ w[j])
            delta = (delta @ w[i + 1].T) * gelu_slope(layer_input @ w[i])
            grads[i] = layer_input.T @ delta
        return value, jnp.stack(grads)

    return gradient


w = 0.03 * jax.random.normal(jax.random.key(1), (layers, width, width), jnp.float32)
x = jax.random.normal(jax.random.key(2), (batch, width), jnp.float32)

reference = None
for name, function in [
    ("value_and_grad", jax.value_and_grad(loss)),
    ("checkpointed", checkpointed(None)),
    ("checkpointed, value tied", checkpointed("value")),
    ("checkpointed, value and last tied", checkpointed("value and last")),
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

# A hand-written gradient of the dense GELU model, after the program
# Nx.Defn.Recompute gives for it. It keeps the result of each matrix product
# and computes everything element-wise again in the backward pass. Each such
# copy reads the kept result through an optimization barrier with the gradient
# it is multiplied by, so that it is not merged with the forward pass.
#
# The tied versions compute the same. "value tied" puts the loss value behind
# one more barrier with the first two gradient operations, so that the value is
# computed before the backward pass.
#
# The order XLA runs it in depends on how the gradients of the layers are put
# together at the end. With "tuple", each its own output, or "slices", each
# written into an array of zeros and the arrays added, XLA leaves the product
# that gives the last layer's gradient to the end, and its two operands stay
# allocated through the backward pass. With "stack" it does not, and the tie
# changes nothing.
#
# With XLA_FLAGS=--xla_gpu_autotune_level=0 on jax 0.12.3.dev20261223:
#   3 1024 32768 1 tuple: 822.1 MB, value tied 553.6 MB
#   8 1024 32768 3 tuple: 1224.7 MB, value tied 822.1 MB
#   8 1024 32768 3 slices: 1275.1 MB, value tied 889.2 MB
#   8 1024 32768 3 stack: 889.2 MB, value tied 889.2 MB
# Usage: python gelu_kept_sums.py LAYERS WIDTH BATCH [DROPPED [stack|slices|tuple]]
# DROPPED is the number of first sums that are not kept and are computed again.
import sys
import time

import jax
import jax.numpy as jnp

layers, width, batch = map(int, sys.argv[1:4])
dropped = int(sys.argv[4]) if len(sys.argv) > 4 else 1
assemble = sys.argv[5] if len(sys.argv) > 5 else "stack"
barrier = jax.lax.optimization_barrier


def gelu(h):
    return h * (0.5 * (1.0 + jax.scipy.special.erf(h / 1.4142135)))


def loss(w, x):
    for i in range(layers):
        x = gelu(x @ w[i])
    return jnp.sum(x)


def kept_sums(tie):
    def gradient(w, x):
        sums = []
        layer_input = x
        for i in range(layers):
            sums.append(layer_input @ w[i])
            layer_input = gelu(sums[-1])
        value = jnp.sum(layer_input)

        grads = [None] * layers
        reaching = jnp.ones_like(sums[-1])
        for i in reversed(range(layers)):
            kept = sums[i]
            # The gradient of gelu in two terms, each from its own copy.
            if i == layers - 1:
                first = (1.0 + jax.scipy.special.erf(barrier(kept) / 1.4142135)) * reaching
                second = kept * reaching
                if tie:
                    value, first = barrier((value, first))
                    value, second = barrier((value, second))
            else:
                copy, tied = barrier((kept, reaching))
                first = (1.0 + jax.scipy.special.erf(copy / 1.4142135)) * tied
                second = kept * reaching
            copy, second = barrier((kept, second))
            scaled = copy / 1.4142135
            second = 1.1283792 * (0.5 * (jnp.exp(-(scaled * scaled)) * second)) / 1.4142135
            delta = 0.5 * first + second

            if i > 0:
                weights, tied = barrier((w, delta))
                reaching = tied @ weights[i].T
                if i == dropped:
                    # The first sums are not kept: they are computed again
                    # once the gradient reaches them.
                    layer_input, weights, reaching = barrier((x, w, reaching))
                    for j in range(dropped):
                        sums[j] = layer_input @ weights[j]
                        layer_input = gelu(sums[j])
                copy, tied = barrier((sums[i - 1], delta))
                grads[i] = gelu(copy).T @ tied
            else:
                grads[i] = x.T @ delta

        if assemble == "stack":
            return value, jnp.stack(grads)
        if assemble == "tuple":
            return value, tuple(grads)
        # Each gradient written into its own array of zeros, and the arrays
        # added, as the gradient of indexing the weights comes out of Nx.
        zeros = jnp.zeros_like(w)
        total = None
        for i in range(layers):
            placed = jax.lax.dynamic_update_slice(zeros, grads[i][None], (i, 0, 0))
            total = placed if total is None else placed + total
        return value, total

    return gradient


w = 0.03 * jax.random.normal(jax.random.key(1), (layers, width, width), jnp.float32)
x = jax.random.normal(jax.random.key(2), (batch, width), jnp.float32)

reference = None
for name, function in [
    ("value_and_grad", jax.value_and_grad(loss)),
    ("kept sums", kept_sums(False)),
    ("kept sums, value tied", kept_sums(True)),
]:
    compiled = jax.jit(function).lower(w, x).compile()
    memory = compiled.memory_analysis().temp_size_in_bytes
    value, grads = jax.block_until_ready(compiled(w, x))
    grads = jnp.stack(grads) if isinstance(grads, tuple) else grads
    reference = grads if reference is None else reference
    times = []
    for _ in range(15):
        start = time.perf_counter()
        jax.block_until_ready(compiled(w, x))
        times.append(time.perf_counter() - start)
    difference = float(jnp.max(jnp.abs(grads - reference)) / jnp.max(jnp.abs(reference)))
    print(f"{name}: {memory / 1e6:.1f} MB, {sorted(times)[7] * 1000:.1f} ms, gradient difference {difference:.1e}")

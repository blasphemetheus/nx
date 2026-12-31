# The gradient of a stack of dense ReLU layers, compiled but not run.
# Usage: python remat_increase.py LAYERS WIDTH BATCH
# Prints the temporary memory XLA reports for the compiled program.
# XLA_FLAGS is read from the environment.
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

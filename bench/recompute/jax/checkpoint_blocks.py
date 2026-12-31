# The gradient of a chain of blocks, each two dense ReLU layers, compiled but
# not run. With "checkpoint" each block is wrapped in jax.checkpoint, so the
# backward pass computes the inside of a block again behind an optimization
# barrier and the forward pass keeps only the input of each block.
# Usage: python checkpoint_blocks.py plain|checkpoint BLOCKS WIDTH BATCH
# Prints the temporary memory XLA reports and how many of the products in the
# optimized program are cuBLAS calls. XLA_FLAGS is read from the environment.
import sys

import jax
import jax.numpy as jnp

kind = sys.argv[1]
blocks, width, batch = map(int, sys.argv[2:5])


def block(x, first, second):
    return jnp.maximum(jnp.maximum(x @ first, 0) @ second, 0)


if kind == "checkpoint":
    block = jax.checkpoint(block)


def loss(w, x):
    for i in range(blocks):
        x = block(x, w[2 * i], w[2 * i + 1])
    return jnp.sum(x)


w = jax.ShapeDtypeStruct((2 * blocks, width, width), jnp.float32)
x = jax.ShapeDtypeStruct((batch, width), jnp.float32)
compiled = jax.jit(jax.grad(loss)).lower(w, x).compile()
optimized = compiled.runtime_executable().hlo_modules()[0].to_string()
print(
    f"jax {jax.__version__} {kind} {blocks} blocks: "
    f"{compiled.memory_analysis().temp_size_in_bytes / 2**20:.1f} MiB, "
    f"{optimized.count('__cublas$')} cuBLAS calls, "
    f"{optimized.count('opt-barrier(')} barriers left"
)

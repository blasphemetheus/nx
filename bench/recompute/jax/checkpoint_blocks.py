# The gradient of a chain of blocks, each two dense ReLU layers, compiled but
# not run.
#
#   plain       jax.grad of the chain.
#   checkpoint  each block wrapped in jax.checkpoint: the forward pass keeps
#               the input of every block and the backward pass computes the
#               inside of a block again.
#   recompute   a hand-written gradient that keeps nothing: for each block the
#               backward pass computes the block's input again from the input
#               of the chain. Each recomputation starts behind an optimization
#               barrier with the gradient that reaches the block, so that it
#               is not merged with the others and cannot start before that
#               gradient exists.
#   untied      the same gradient, with each barrier holding the input of the
#               chain and the block's first weight in place of the gradient:
#               the recomputations are kept apart and nothing says when they
#               run.
#   untied-first  the untied gradient with every recomputation written before
#               the backward pass. The same graph in another order.
#
# Usage: python checkpoint_blocks.py KIND BLOCKS WIDTH BATCH
# Prints the temporary memory XLA reports and how many of the products in the
# optimized program are cuBLAS calls. XLA_FLAGS is read from the environment.
import sys

import jax
import jax.numpy as jnp

kind = sys.argv[1]
blocks, width, batch = map(int, sys.argv[2:5])


def block(x, first, second):
    return jnp.maximum(jnp.maximum(x @ first, 0) @ second, 0)


def loss(w, x):
    step = jax.checkpoint(block) if kind == "checkpoint" else block
    for i in range(blocks):
        x = step(x, w[2 * i], w[2 * i + 1])
    return jnp.sum(x)


def untied_input(w, x, i):
    block_input, first = jax.lax.optimization_barrier((x, w[2 * i]))
    for j in range(i):
        block_input = block(block_input, w[2 * j], w[2 * j + 1])
    return block_input, first


def recompute(w, x):
    delta = jnp.ones((batch, width), jnp.float32)
    grads = [None] * (2 * blocks)
    if kind == "untied-first":
        ready = [untied_input(w, x, i) for i in range(blocks)]
    for i in reversed(range(blocks)):
        first = w[2 * i]
        if kind == "recompute":
            block_input, delta = jax.lax.optimization_barrier((x, delta))
            for j in range(i):
                block_input = block(block_input, w[2 * j], w[2 * j + 1])
        elif kind == "untied":
            block_input, first = untied_input(w, x, i)
        else:
            block_input, first = ready[i]
        _, pull = jax.vjp(block, block_input, first, w[2 * i + 1])
        delta, grads[2 * i], grads[2 * i + 1] = pull(delta)
    return jnp.stack(grads)


w = jax.ShapeDtypeStruct((2 * blocks, width, width), jnp.float32)
x = jax.ShapeDtypeStruct((batch, width), jnp.float32)
gradient = jax.grad(loss) if kind in ("plain", "checkpoint") else recompute
compiled = jax.jit(gradient).lower(w, x).compile()
optimized = compiled.runtime_executable().hlo_modules()[0].to_string()
print(
    f"jax {jax.__version__} {kind} {blocks} blocks: "
    f"{compiled.memory_analysis().temp_size_in_bytes / 2**20:.1f} MiB, "
    f"{optimized.count('__cublas$')} cuBLAS calls"
)

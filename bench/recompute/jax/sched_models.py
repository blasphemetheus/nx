# Usage: python sched_models.py NAME
#
# Compiles the gradient of one small model with separate weight arrays and
# prints the temporary memory XLA plans for it. Run with --xla_dump_to and
# --xla_dump_hlo_pass_re=.* to keep the module before and after scheduling.
import sys

import jax
import jax.numpy as jnp

BATCH, WIDTH = 16384, 256


def spec(*shape):
    return jax.ShapeDtypeStruct(shape, jnp.float32)


def mlp(activation, layers):
    def loss(ws, x):
        for w in ws:
            x = activation(x @ w)
        return jnp.sum(x)

    return loss, ([spec(WIDTH, WIDTH)] * layers, spec(BATCH, WIDTH))


def residual(layers):
    def loss(ws, x):
        for w1, w2 in ws:
            x = x + jnp.tanh(jnp.tanh(x @ w1) @ w2)
        return jnp.sum(x)

    return loss, ([(spec(WIDTH, WIDTH), spec(WIDTH, WIDTH))] * layers, spec(BATCH, WIDTH))


def normed(layers):
    # Dense layers with a bias and a layer normalization after each.
    def loss(params, x):
        for w, b, scale in params:
            x = x @ w + b
            mean = jnp.mean(x, axis=-1, keepdims=True)
            var = jnp.var(x, axis=-1, keepdims=True)
            x = jax.nn.relu((x - mean) / jnp.sqrt(var + 1e-5) * scale)
        return jnp.sum(x)

    return loss, ([(spec(WIDTH, WIDTH), spec(WIDTH), spec(WIDTH))] * layers, spec(BATCH, WIDTH))


def conv(layers):
    def loss(kernels, x):
        for kernel in kernels:
            x = jax.lax.conv_general_dilated(x, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))
            x = jax.nn.relu(x)
        return jnp.sum(x)

    return loss, ([spec(3, 3, 32, 32)] * layers, spec(64, 64, 64, 32))


def attention(layers):
    # Single-head self-attention followed by a two-layer feed-forward part,
    # both with a skip connection.
    tokens, width = 128, 128

    def loss(params, x):
        for wq, wk, wv, w1, w2 in params:
            scores = (x @ wq) @ jnp.swapaxes(x @ wk, -1, -2) / jnp.sqrt(width)
            x = x + jax.nn.softmax(scores, axis=-1) @ (x @ wv)
            x = x + jax.nn.gelu(x @ w1) @ w2
        return jnp.sum(x)

    block = (spec(width, width),) * 3 + (spec(width, 4 * width), spec(4 * width, width))
    return loss, ([block] * layers, spec(256, tokens, width))


def autoencoder():
    # Layer widths shrink and grow again, so activations differ in size.
    widths = [1024, 512, 256, 64, 256, 512, 1024]

    def loss(ws, x):
        for w in ws:
            x = jnp.tanh(x @ w)
        return jnp.sum(x)

    return loss, ([spec(a, b) for a, b in zip(widths, widths[1:])], spec(BATCH, widths[0]))


MODELS = {
    "relu8": lambda: mlp(jax.nn.relu, 8),
    "relu32": lambda: mlp(jax.nn.relu, 32),
    "gelu8": lambda: mlp(jax.nn.gelu, 8),
    "gelu32": lambda: mlp(jax.nn.gelu, 32),
    "tanh16": lambda: mlp(jnp.tanh, 16),
    "residual8": lambda: residual(8),
    "normed8": lambda: normed(8),
    "conv8": lambda: conv(8),
    "attention4": lambda: attention(4),
    "autoencoder": autoencoder,
}

if __name__ == "__main__":
    name = sys.argv[1]
    loss, shapes = MODELS[name]()
    compiled = jax.jit(jax.grad(loss)).lower(*shapes).compile()
    print(f"{name}: {compiled.memory_analysis().temp_size_in_bytes / 2**20:.1f} MiB", flush=True)

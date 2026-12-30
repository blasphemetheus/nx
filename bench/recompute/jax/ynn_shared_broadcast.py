# Variants of the sum of GELU, compiled by JAX for the CPU, to find when XLA
# broadcasts GELU's scalar constants into full-size buffers.
# Usage: JAX_PLATFORMS=cpu python ynn_shared_broadcast.py
# With XLA_FLAGS='--xla_dump_to=DIR --xla_dump_hlo_as_text' the optimized
# modules show the `wrapped_broadcast` fusions.
#
# jax 0.12.3.dev20261224:
#   a (nothing shares the constants)           0.0 MiB temporary
#   b (another GELU shares the constants)     48.0 MiB temporary
#   c (as b, and the matrix product is read)  48.0 MiB temporary
# In b and c the fusion that computes the sum reads three f32[4096,1024]
# buffers, one for each of 0.5, 1 and 0.70710677.
import jax
import jax.numpy as jnp


def gelu(h):
    return h * (0.5 * (1.0 + jax.scipy.special.erf(h / 1.4142135)))


def a(w, x):
    h = x @ w
    return jnp.sum(gelu(h)), h


def b(w, x):
    return jnp.sum(gelu(x @ w)), gelu(x)


def c(w, x):
    h = x @ w
    return jnp.sum(gelu(h)), h, gelu(x)


w = jnp.ones((1024, 1024), jnp.float32)
x = jnp.ones((4096, 1024), jnp.float32)

for f in (a, b, c):
    compiled = jax.jit(f).lower(w, x).compile()
    temporary = compiled.memory_analysis().temp_size_in_bytes
    print(f"jax {jax.__version__} {f.__name__}: {temporary / 2**20:.1f} MiB temporary")

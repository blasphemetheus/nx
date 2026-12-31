# Compiles programs written as StableHLO text with the XLA of the installed
# JAX and prints the temporary memory XLA reports for each.
# Usage: python load.py FILE.mlir...
import sys

import jax
from jax._src import compiler

backend = jax.devices()[0].client
devices = jax.devices()[:1]

for path in sys.argv[1:]:
    with open(path, "rb") as file:
        text = file.read()
    options = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    executable = backend.compile_and_load(text, backend.devices()[:1], options)
    stats = executable.get_compiled_memory_stats()
    print(f"{path.split('/')[-1]}: {stats.temp_size_in_bytes / 1e6:.1f} MB with jax {jax.__version__}")

Posted 2026-12-28 as https://github.com/openxla/xla/issues/56378.

Title: [XLA] HloCSE aborts when one of two equal constants has a control dependency

Compiling a module on CPU aborts the process when a call is the target of a `control_dep` custom call and its callee holds a constant equal to one in the caller. `HloCSE` tries to remove a constant that has a control predecessor, and the removal is wrapped in `CHECK_OK`.

### Reproduction

```python
import sys

import jax
import jaxlib
from jax._src import xla_bridge
from jax._src.lib import xla_client

MODULE = """
module @repro {
  func.func public @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = stablehlo.exponential %x : tensor<4xf32>
    %c = stablehlo.constant dense<2.0> : tensor<4xf32>
    %b = stablehlo.multiply %a, %c : tensor<4xf32>
    %p = func.call @double(%x) : (tensor<4xf32>) -> tensor<4xf32>
    "stablehlo.custom_call"(%a, %p) {call_target_name = "control_dep", has_side_effect = true} : (tensor<4xf32>, tensor<4xf32>) -> ()
    %r = stablehlo.add %p, %b : tensor<4xf32>
    return %r : tensor<4xf32>
  }

  func.func private @double(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.constant dense<2.0> : tensor<4xf32>
    %y = stablehlo.multiply %x, %c : tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"""

if sys.argv[1:] == ["plain"]:
    MODULE = "\n".join(line for line in MODULE.splitlines() if "control_dep" not in line)

print("jax", jax.__version__, "jaxlib", jaxlib.__version__, flush=True)
backend = xla_bridge.get_backend("cpu")
devices = xla_client.DeviceList(tuple(backend.local_devices()))
backend.compile_and_load(MODULE, devices, xla_client.CompileOptions())
print("compiled", flush=True)
```

With jax and jaxlib 0.12.3.dev20261224 from the nightly index and `JAX_PLATFORMS=cpu`:

```
$ python repro.py plain
jax 0.12.3.dev20261224 jaxlib 0.12.3.dev20261224
compiled

$ python repro.py
jax 0.12.3.dev20261224 jaxlib 0.12.3.dev20261224
E1228 16:35:02.539314 2492032 status_macros.cc:57] INTERNAL: RET_CHECK failure (external/xla+/xla/hlo/ir/hlo_computation.cc:871) ignore_safety_check || IsSafelyRemovable(instruction) cannot remove instruction: %constant.0 = f32[] constant(2), control-predecessors={%exponential.1}
F1228 16:35:02.539336 2492032 hlo_cse.cc:92] Check failed: computation->RemoveInstruction(instruction) is OK (INTERNAL: RET_CHECK failure (external/xla+/xla/hlo/ir/hlo_computation.cc:871) ignore_safety_check || IsSafelyRemovable(instruction) cannot remove instruction: %constant.0 = f32[] constant(2), control-predecessors={%exponential.1}
Aborted (core dumped)
```

The same module without the `control_dep` custom call compiles.

### Cause

Links are to 8dcd1021c7afc0e00687a09ebbd8a00c13805bff.

1. `ControlDepRewriter` turns the custom call into a control dependency from `exponential` to the call.
2. `CallInliner` gives every instruction it inlines the control predecessors of the call, the constant included: [call_inliner.cc#L112-L117](https://github.com/openxla/xla/blob/8dcd1021c7afc0e00687a09ebbd8a00c13805bff/xla/hlo/transforms/call_inliner.cc#L112-L117).
3. `CombineConstants` in `HloCSE` finds the two equal constants and removes one of them with `CHECK_OK(computation->RemoveInstruction(instruction))`, without looking at control dependencies: [hlo_cse.cc#L91-L92](https://github.com/openxla/xla/blob/8dcd1021c7afc0e00687a09ebbd8a00c13805bff/xla/hlo/transforms/simplifiers/hlo_cse.cc#L91-L92). `RemoveInstruction` refuses an instruction that has control dependencies, so the check fails.

The main loop of the same pass skips such instructions through `IsSafelyRemovable` before it replaces anything: [hlo_cse.cc#L377-L382](https://github.com/openxla/xla/blob/8dcd1021c7afc0e00687a09ebbd8a00c13805bff/xla/hlo/transforms/simplifiers/hlo_cse.cc#L377-L382). `CombineConstants` has no such test.

### Possible fix

Have `CombineConstants` leave a constant with control dependencies alone, as the main loop does, unless the pass was built with `ignore_control_dependencies`. Such a constant should probably not become the representative that other constants are merged into either, since their users would then wait for its control predecessors. This has not been built or tested.

### Scope

The reproduction is CPU only because `ControlDepRewriter` is only added to the CPU pipeline. The abort does not depend on that pass. A module whose `HloModuleProto` carries `control_predecessor_ids` on a call aborts at the same check on both the CPU and the GPU compiler of the XLA snapshot behind xla_extension 0.12.0.

# GPU batch simulation

`rrtl-gpu-sim` can run many independent lanes of one design using a fixed
`wgpu` compute kernel. `InterpProgram::encode_design` converts a packed program
to instruction and effect records. `InterpRunner` runs those records on the
CPU. `InterpGpuSimulator` uploads them to a device. For the other engines see
[simulation.md](simulation.md).

## Checking the same design on CPU and GPU

Given a compiled `Counter` with a one-bit enable `en` and a 32-bit output
`count`, get each signal's **word offset** from the packed layout.

```rust
use rrtl_gpu_sim::interp::{InterpGpuSimulator, InterpProgram, InterpRunner};
use rrtl_sim_ir::lower_to_packed_program;

let program = lower_to_packed_program(&compiled, "Counter").unwrap();
let offset = |s| program.signals[program.signal_index(s).unwrap()].layout.offset;
let encoded = InterpProgram::encode_design(&program).unwrap();
let gpu = InterpGpuSimulator::new(&encoded, 2).unwrap();
let mut cpu = InterpRunner::new(encoded, 2);
cpu.set_signal(offset(en), &[1, 0]);
gpu.set_signal(offset(en), &[1, 0]);
cpu.tick_many(4);
gpu.tick_many(4);
assert_eq!(cpu.get_signal(offset(count)), gpu.get_signal(offset(count)));
```

The constructors initialize each lane and evaluate combinational outputs.
`gpu.reset()` restores the design's initial values. `set_signal` writes one
32-bit limb for each provided lane in order. A shorter slice changes just
the first lanes. A slice longer than the lane count is rejected before any
write. Use `cpu.eval_combinational()` or `gpu.tick_many(0)` to settle a
drive without advancing a clock. Split long device runs into smaller calls
and synchronize between them to avoid the GPU watchdog.

Run CPU checks without an adapter using the following commands.

```sh
cargo test --locked -p rrtl-gpu-sim --lib interp::tests
cargo test --locked -p rrtl-gpu-sim --test sv_bringup
```

With an adapter, run `cargo run --release -p rrtl-gpu-sim --example gpu_interp_check`.
Confirm that the example selected a device. Some tests return early when
no adapter is available.

## Per-design WGSL

`GpuBatchSimulator` generates WGSL for a specific design. The shader can
grow rapidly with signal count. Check that the design fits before using
this path for larger runs.

```rust
use rrtl_gpu_sim::GpuBatchSimulator;

let mut gpu = GpuBatchSimulator::new(&design, "Counter", 1024).unwrap();
gpu.set_input(en, &vec![1; 1024]).unwrap();
gpu.tick().unwrap();
let counts = gpu.get_signal(count).unwrap();
```

Signals wider than 32 bits use explicit limb APIs:

```rust
gpu.set_input_limbs(wide_in, &vec![vec![0xffff_fffe, 0xff]; 1024]).unwrap();
let wide_values = gpu.get_signal_limbs(wide_out).unwrap();
```

The current experimental GPU path supports flattened non-external hierarchy,
signed and unsigned scalar values represented as little-endian `u32` limbs,
concat/slice/cast/extension expressions, registers with sync or async resets,
and per-lane memories with combinational reads and synchronous writes. It still
rejects external modules, inout ports, assertions, and cover points for GPU
execution with explicit diagnostics. Bundle and interface signals work through
their flattened scalar leaves.

The packed IR also has a CPU-side `PackedSimulator` for differential testing
and backend development. It lowers expressions into a lower-level
`PackedMachineProgram` with reusable SSA-like values and packeted effects
before interpretation or GPU shader emission. A lightweight benchmark example
compares scalar CPU lanes, packed interpretation, and GPU batch execution:

```sh
cargo run -p rrtl-gpu-sim --example batch_bench --release
```

The same benchmark can sweep scheduler and shader layout knobs, rank each
configuration, and export the best recommendation for each benchmark
`(case, lanes, steps)` tuple:

```sh
cargo run -p rrtl-gpu-sim --example batch_bench --release -- \
  --quick \
  --autotune \
  --autotune-metric gpu_tick_many \
  --format human

cargo run -p rrtl-gpu-sim --example batch_bench --release -- \
  --quick \
  --autotune \
  --recommend-config \
  --output /tmp/rrtl-gpu-recommend.json
```

On machines without a usable GPU adapter, GPU timing fields are unavailable and
autotune ranking falls back to packed CPU timing. The recommendation JSON still
captures the selected scheduling cap, memory read cap, liveness priority,
temporary reuse, memory layout, workgroup size, and timing fields.

Runtime code can load the recommendation file and construct a simulator with
the matching options:

```rust
use std::fs::File;

use rrtl_gpu_sim::{
    load_gpu_autotune_recommendations_report, GpuBatchSimulator,
};

let recommendations =
    load_gpu_autotune_recommendations_report(File::open("/tmp/rrtl-gpu-recommend.json").unwrap())
        .unwrap();
let mut gpu = GpuBatchSimulator::new_with_autotune_recommendations(
    &design,
    "CounterBench",
    "counter",
    64,
    16,
    &recommendations,
)
.unwrap();
```

Recommendation lookup is exact on `(case, lanes, steps)`. JSON parse failures
use `E_GPU_AUTOTUNE_JSON`, missing exact matches use
`E_GPU_AUTOTUNE_RECOMMENDATION`, and invalid memory layout values use
`E_GPU_AUTOTUNE_LAYOUT`.

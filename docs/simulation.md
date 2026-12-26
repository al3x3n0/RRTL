# Simulation Engines

RRTL runs a single design or batches of independent instances. Tests compare
supported designs against the scalar simulator and use explicit expected
values for arithmetic, state initialization and edge selection. The
[research notes](rrtl-optimizations.md) describe the benchmark workloads.

## The backend ladder

| Backend | Crate / feature | Regime | Role |
| --- | --- | --- | --- |
| Scalar cycle simulator | `rrtl-core` | single instance | deterministic reference for other engines |
| Packed SIMD CPU batch | `rrtl-sim-ir` | batch (lanes) | interpreted multi-lane execution over packed SSA IR |
| Cranelift JIT | `rrtl-sim-ir` (`jit`) | single + batch | native straight-line code, no external toolchain |
| AOT C backend | `rrtl-sim-ir` (`aot`) | single + batch | compiles C with `clang -O3` and loads the resulting library |
| Bit-parallel gate-level | `rrtl-sim-ir` | gate-level batch | 1 bit/lane packed 64 lanes/word, bitwise-only |
| Bit-slice multi-bit | `rrtl-sim-ir` (`aot`) | multi-bit batch | W bit planes per signal, up to 128 bits, no memory or multiply |
| GPU batch | `rrtl-gpu-sim` (`wgpu`) + CUDA/OpenCL codegen | huge batch | thousands of lanes on the GPU |

The packed simulation IR (`rrtl-sim-ir`) is the shared substrate: it flattens
hierarchy, lays scalar state out as `u32` limbs, and schedules combinational and
tick work into packet streams that every accelerated backend consumes.

## Optimization policy

`rrtl_sim_ir::optimize_with_request` returns an optimized machine program and
a pass report. Tabulation installs generated ROM images in the program, so
the simulator constructors load them automatically. For a separate, manually
allocated JIT buffer, `apply_memory_initializers_to_jit_state_words` restores
those generated images. Copy `state_words()` from a newly initialized instance
to obtain its complete state.

Slot allocation is opt-in. It lowers peak temporary storage. The GPU interpreter
skips operation fusion on blocks that reuse temporary slots, because different
values can occupy the same slot during one pass. Before emitting C, OpenCL or
CUDA, the code generators give each definition a unique local name and
resolve reads to the most recent definition.

## Cycle semantics and regression checks

A drive changes a value without advancing the clock. The scalar, packed CPU,
single-lane JIT and single-lane AOT APIs expose settled combinational results
at power-on and after a drive. A tick captures register inputs before committing
updates. Explicit initial values are applied to each instance and lane. A
reset value takes effect when the reset is asserted. An asynchronous reset
can take effect between two ticks.

- `tick()` advances all clocks. On engines with `tick_clocked`, pass the clocks
  with active edges on that step. Edges propagate through connected child input
  ports. The simulator does not infer derived clock waveforms. The native
  scalar clock mask supports up to 64 distinct clocks. Packed memory writes
  must share one clock per memory.
- Use the Rust `jit` module for native simulation. Generic trace replay accepts
  `scalar`, `packed-cpu` and `simd-cpu`. The old `jit-cpu` selector never
  instantiated a native engine and has been removed.
- The scalar JIT trace uses only top-level ports, in the order reported by
  `input_ports()` and `output_ports()`. Each trace field is a `u64`. For wider
  ports use `set_signal_u128` and `get_signal_u128`.
- For independent native runs, `JitSimulator::batch_ticker()` borrows the
  compiled code and checks the length of each state slice. Each worker needs
  its own copy of `state_words()`. The lower-level `tick_many_fn_ptr()` and
  `tick_db_fn_ptr()` return unsafe functions. The caller must keep both the
  code and correctly sized state buffers alive for each call.
- The importer uses two-state values. Tests for the supported subset cover
  context-dependent arithmetic, mixed signs, assignments, and selected
  constant expressions. Matching another RRTL engine alone cannot catch
  mistakes shared by the importer and all backends.
- Within a process a blocking assignment immediately updates the value seen
  by subsequent statements. Nonblocking assignments capture the right-hand
  side and commit on the clock edge. Memory writes must be nonblocking.
  Asynchronous resets require a matching top-level condition and constant
  reset values for the registers they control.
- Combinational processes must assign each bit they write on every path.
  An earlier default or a later unconditional assignment can provide coverage.
  Incomplete assignments report `E_SV_LATCH`. For a `case` without a default,
  the importer checks constant labels and wildcard patterns for selectors
  up to 16 bits. `(* full_case *)` promises that an unlisted selector never
  occurs. Prefer a real default when that promise cannot be made.
- Variable divisors in `/` and `%` expressions are unsupported. The frontend
  coverage probe reports those import errors separately from disagreements
  with the scalar simulator.

Run these from the repository root. The AOT tests need `clang` or a compatible
compiler selected with `CC`.

```sh
cargo test --locked -p rrtl-core --test expression_width
cargo test --locked -p rrtl-sv-frontend --test expression_sizing --test procedural
cargo test --locked -p rrtl-sim-ir --features "jit aot" \
  --test cycle_semantics --test packed_state --test native_state
cargo test --locked -p rrtl-gpu-sim --test sv_bringup
cargo run --locked --release -p rrtl-sim-ir --features jit --example picorv32_exec
```

To compare all 18 sizing outputs over 256 input pairs with an independent
simulator, install Verilator, make and a C++ compiler, then run
`cargo test --locked -p rrtl-sv-frontend --test verilator_sizing -- --ignored`.
The same command checks the CRC32 benchmark at reset and after each of 256
bytes. Both reference models build in temporary directories.

For a live PicoRV32 comparison use
`cargo test --locked -p rrtl-sim-ir --features "jit aot" --test verilator_picorv32 -- --ignored`.
The test replays the Verilator model's inputs for 1,000 cycles at each of
zero, one and three wait cycles. It checks valid bus transactions, look-ahead
signals, strobed bytes, traps and the final store. `MEM_LAT=3 bash bench/sv/run_picorv32.sh 2000`
runs the separate read-only loop and fails if the engines disagree on the
read count. `MEM_LAT` specifies extra wait cycles before each acknowledgement.

The `sv_bringup` suite runs the interpreter on the CPU. Device tests require a
working adapter. The PicoRV32 example checks an ALU sequence, a branch loop
and a backward jump. A trap, a missing store, incorrect byte enables or
incorrect data causes a nonzero exit.

## Interpreting the benchmarks

The [research notes](rrtl-optimizations.md) report results for specific
workloads. These are historical measurements.

- On the three 32-bit multiply-add designs in `bench/extsim` the scalar JIT
  ran at 1.7–3.2× Verilator 5.030's cycle rate. On the PicoRV32 host-bus
  workload Verilator ran at about 8 million cycles/s, AOT at 3.3–4.6 million
  and Cranelift at 1.6 million.
- On the one-bit netlist in `bench/sv/gate` the bit-parallel AOT reached
  about 1,900 million aggregate lane-cycles/s on one core. One Verilator
  instance ran at 19.7 million cycles/s. The AOT figure combines many
  independent instances.
- Behavioral CRC32 timings from before the loop fix are unverified. The
  old importer could apply one bit update per byte. Recheck the workload
  with the Verilator test above before using any of those comparisons.

### Reproduce

```sh
# Gate-level bit-parallel: interp / SIMD-CPU / scalar-JIT / AOT / vector-JIT
cargo run --release --features "aot jit" -p rrtl-sim-ir --example bitparallel_bench

# CRC32 verification on the bit-slice and linear AOT backends and vector JIT
cargo run --release --features "aot jit" -p rrtl-sim-ir --example bitslice_aot_bench

# GPU batch vs packed CPU vs scalar lanes
cargo run --release -p rrtl-gpu-sim --example batch_bench
```

## Scalar reference

The deterministic cycle simulator in `rrtl-core` is the oracle every other
backend is checked against:

```rust
use rrtl_core::Simulator;

let mut sim = Simulator::new(&design, "Counter").unwrap();
sim.set(en, 1);
sim.tick();
let count = sim.get(out);
```

See [`gpu.md`](gpu.md) for the GPU batch path and
[`runtime.md`](runtime.md) for sharding huge batches across CPU/GPU workers.

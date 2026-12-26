# RRTL

**A data-parallel RTL simulator in Rust** — plus a typed RTL frontend, a
SystemVerilog importer/exporter, and a distributed runtime to drive it at scale.

Import a supported SystemVerilog design or build one in Rust. The scalar
simulator evaluates the typed design directly. The packed CPU interpreter and
Cranelift JIT run without compiling a C++ model for each design. The optional
AOT backend compiles generated C with an external compiler.

For fuzzing or verification, one design can run with independent inputs and
state in many lanes. Each backend supports a different set of operations. See
[simulation engines and correctness checks](docs/simulation.md) for the
supported execution paths, regression commands and benchmark methodology.

## Quick start

```rust
use rrtl_core::{lit_u, mux, uint, Design, Simulator};

fn main() {
    let mut design = Design::new();
    let mut m = design.module("Counter");
    let clk = m.input("clk", uint(1));
    let rst = m.input("rst", uint(1));
    let en = m.input("en", uint(1));
    let out = m.output("out", uint(8));
    let count = m.reg("count", uint(8));
    m.clock(count, clk);
    m.reset(count, rst, 0);
    m.next(count, mux(en, count + lit_u(1, 8), count));
    m.assign(out, count);

    let mut sim = Simulator::new(&design, "Counter").unwrap();
    sim.set(en, 1);
    sim.tick();
    assert_eq!(sim.get(out), 1);
    sim.set(rst, 1);
    sim.tick();
    assert_eq!(sim.get(out), 0);
    println!("{}", rrtl_sv::emit(&design).unwrap());
}
```

## Run the regression checks

```sh
cargo test --locked -p rrtl-core -p rrtl-sv-frontend --lib --tests
cargo test --locked -p rrtl-sim-ir --lib --tests --features "jit aot"
cargo run --locked --release -p rrtl-sim-ir --features jit --example picorv32_exec
```

The second command requires a C compiler. The last command imports the
checked-in PicoRV32 design, runs three RV32I programs and checks their stores.

## Crates

- `rrtl-ir` — core IR, identifiers, expressions, modules, diagnostics.
- `rrtl-core` — builder API, validation passes, scalar cycle simulation.
- `rrtl-sim-ir` — packed simulation IR and the accelerated CPU backends (SIMD
  batch, Cranelift JIT, AOT C, bit-parallel, bit-slice).
- `rrtl-gpu-sim` — batched GPU simulation research backend (`wgpu`).
- `rrtl-runtime` — distributed CPU/GPU lane runtime and partition planning.
- `rrtl-sv` / `rrtl-sv-frontend` — SystemVerilog export and import.
- `rrtl-riscv-asm` — RV32I assembler for simulation harnesses.
- `rrtl-macros` — procedural macros for concise structured RTL.
- `rrtl-pyrtl` — PyRTL block importer and `pyrtl2rrtl` CLI.
- `rrtl-surrogate` — RTL-derived surrogate model scaffold.

## Documentation

- [Simulation engines](docs/simulation.md) — the backend ladder and performance.
- [Optimization deep-dive](docs/rrtl-optimizations.md) — the full methodology and
  research write-up (paper draft).
- [RTL authoring](docs/authoring.md) — typed construction, the macro DSL, VCD
  tracing, assertions and covers.
- [Experimental GPU simulation](docs/gpu.md) — the `wgpu` batch path and autotune.
- [Distributed runtime](docs/runtime.md) — sharding huge batches across workers,
  checkpoints, and transports.
- [PyRTL bridge](docs/pyrtl.md) — import, corpus migration, and benchmarking.
- [RTL-derived surrogates](docs/surrogate.md) — surrogate ingestion and FAST
  orchestration.

//! Multi-TU parallel + incremental compile for the bit-parallel AOT (§4g.4c).
//!
//! The partitioned emitter writes each chunk as its own translation unit and
//! compiles them in parallel to content-addressed `.o` files; an unchanged
//! chunk's object is reused across rebuilds. This probe measures the three
//! regimes on a real netlist:
//!   1. COLD   — object cache empty: N clang jobs run in parallel.
//!   2. WARM   — recompile the identical design: every object is a cache hit.
//!   3. INCR   — perturb ONE chunk: only that TU (+ the driver) recompiles.
//!
//! Because throughput is unmeasurable here (thermally throttled / shared box),
//! the deliverable is compile-latency structure: TU count, and the cold/warm/
//! incremental wall ratio — throttle-robust and the whole point of partitioning.
//!
//! Build: cargo run --release --features aot -p rrtl-sim-ir --example aot_incremental_probe
use rrtl_sim_ir::bitparallel::BitParallelAot;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
use std::time::Instant;

fn main() {
    let (name, path, top) = ("picorv32", "bench/sv/picorv32_gates.json", "picorv32");
    let Ok(json) = std::fs::read_to_string(path) else {
        // Fall back to the committed crc32 netlist so the probe always runs.
        return run("crc32", "bench/sv/crc32_gates.json", "crc32");
    };
    let _ = json;
    run(name, path, top);
}

fn run(name: &str, path: &str, top: &str) {
    let json = match std::fs::read_to_string(path) {
        Ok(j) => j,
        Err(_) => {
            println!("skip: {path} absent");
            return;
        }
    };
    let gates = rrtl_sv_frontend::import_yosys_netlist(&json, top).expect("import");
    let gc = rrtl_core::compile(&gates).unwrap();
    let program = lower_to_packed_program(&gc, top).unwrap();
    let machine = lower_to_machine_program(&program);

    // Force -O0 for a bounded, comparable wall on the shared machine (the ratios,
    // not the absolute seconds, are the result). Override with RRTL_BP_CC_OPT.
    if std::env::var("RRTL_BP_CC_OPT").is_err() {
        std::env::set_var("RRTL_BP_CC_OPT", "-O0");
    }
    let lanes = 128;
    let opt = std::env::var("RRTL_BP_CC_OPT").unwrap();
    println!("{name}: multi-TU incremental compile probe (clang {opt}, {lanes} lanes)");

    // Purge this design's cached objects/libs so COLD is honest.
    purge_cache();

    let t = Instant::now();
    BitParallelAot::compile_lanes(&machine, lanes).expect("cold compile");
    let cold = t.elapsed().as_secs_f32();

    let t = Instant::now();
    BitParallelAot::compile_lanes(&machine, lanes).expect("warm compile");
    let warm = t.elapsed().as_secs_f32();

    // INCR: invalidate exactly one object (delete it) → only that TU recompiles.
    // (Deleting an object is equivalent to a source edit that changed one chunk:
    // its content hash would miss the cache, everything else stays a hit.)
    let removed = remove_one_object();
    let t = Instant::now();
    BitParallelAot::compile_lanes(&machine, lanes).expect("incremental compile");
    let incr = t.elapsed().as_secs_f32();

    println!("  cold  (all TUs, parallel): {cold:6.2}s");
    println!("  warm  (all cache hits):    {warm:6.2}s   [{:.0}x faster than cold]", cold / warm.max(1e-3));
    println!(
        "  incr  (1 TU changed{}):    {incr:6.2}s   [{:.0}x faster than cold]",
        if removed { "" } else { ", none found" },
        cold / incr.max(1e-3)
    );
    println!("  → parallel cold + near-free warm/incremental: the §4g.9 compile-wall fix, applied to AOT emission");
}

fn cache_files() -> impl Iterator<Item = std::path::PathBuf> {
    let dir = std::env::temp_dir();
    std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.starts_with("rrtl_bp_obj_") || n.starts_with("rrtl_bp_tu_") || n.starts_with("librrtl_bp_"))
            .unwrap_or(false)
    })
}

fn purge_cache() {
    for p in cache_files() {
        let _ = std::fs::remove_file(p);
    }
}

fn remove_one_object() -> bool {
    for p in cache_files() {
        if p.file_name().and_then(|n| n.to_str()).map(|n| n.starts_with("rrtl_bp_obj_")).unwrap_or(false) {
            let _ = std::fs::remove_file(&p);
            // Also drop the linked libs so the link step re-runs against the new object.
            for l in cache_files() {
                if l.file_name().and_then(|n| n.to_str()).map(|n| n.starts_with("librrtl_bp_")).unwrap_or(false) {
                    let _ = std::fs::remove_file(l);
                }
            }
            return true;
        }
    }
    false
}

//! Work-stealing for the bulk-synchronous batch (§4g.13). When instances diverge
//! in cost — some run far longer than others (early-exit, a triggered slow path,
//! variable program length) — STATIC partitioning (fixed contiguous chunks) load-
//! imbalances: whichever core gets the heavy instances gates the whole batch while
//! the others idle. DYNAMIC dispatch — a shared atomic "next instance" counter,
//! the simplest form of work-stealing — hands each core the next pending instance
//! as soon as it's free, so the heavy ones spread out and all cores finish together.
//!
//! Each worker reuses a private buffer initialized from the compiled state.
//! Build: cargo run --release --features jit -p rrtl-sim-ir --example worksteal_jit
#[path = "support/batch.rs"]
mod batch;

fn main() {
    use rrtl_sim_ir::jit::JitSimulator;
    use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
    use rrtl_sv_frontend::import_sv;

    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/sv");
    let src = std::fs::read_to_string(format!("{base}/cfgdsp.sv")).unwrap();
    let imported = import_sv(&src, Some("cfgdsp")).unwrap();
    let compiled = rrtl_core::compile(&imported.design).unwrap();
    let program = lower_to_packed_program(&compiled, "cfgdsp").unwrap();
    let machine = lower_to_machine_program(&program);
    let idx = |n: &str| program.signals.iter().position(|s| s.name.ends_with(n)).unwrap();
    let (clk, cfg_we, cfg_in, a, b, acc) =
        (idx(".clk"), idx(".cfg_we"), idx(".cfg_in"), idx(".a"), idx(".b"), idx(".acc"));

    let jit = JitSimulator::compile(&machine).unwrap();
    let tick = jit.batch_ticker();
    let cores = rayon::current_num_threads();
    let m = cores * 64;
    // SKEWED + CLUSTERED cost: the first 1/8 of instances run 32× longer, and they
    // sit at the front so static chunking dumps them onto the first core(s).
    let base_cycles = 3_000usize;
    let cost = |i: usize| if i < m / 8 { base_cycles * 32 } else { base_cycles };
    let work = |state: &mut [i64], i: usize| {
        state[clk * 2] = 1;
        state[cfg_we * 2] = 1;
        state[cfg_in * 2] = (i % 4) as i64;
        state[a * 2] = (i as i64).wrapping_mul(2_654_435_761) & 0xffff_ffff;
        state[b * 2] = (i as i64).wrapping_mul(40_503).wrapping_add(7) & 0xffff_ffff;
        tick(state, cost(i));
        (cost(i), state[acc * 2])
    };
    let (cycles, fixed, dynamic) = batch::compare_schedules(jit.state_words(), m, cores, work);
    println!("Verified {m} instances on {cores} workers, {cycles} total cycles");
    println!("Fixed chunks {:.1} M cycles/s", cycles as f64 / fixed / 1e6);
    println!("Dynamic scheduling {:.1} M cycles/s", cycles as f64 / dynamic / 1e6);
}

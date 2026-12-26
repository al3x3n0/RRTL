//! Work-stealing on a batch with GENUINE data-driven divergence (§4g.14, made
//! real). Each instance is seeded with its own run length and HALTS when its
//! internal counter reaches 0 — so instances run different numbers of cycles by
//! data, not by an assigned cost. Execution is the fast baked tick in chunks of K,
//! checking the (register) counter between chunks to early-exit. We compare STATIC
//! chunking vs an atomic-counter WORK-STEALING schedule; bit-exact either way.
//! Build: cargo run --release --features jit -p rrtl-sim-ir --example divergent_batch
#[path = "support/batch.rs"]
mod batch;

fn main() {
    use rrtl_sim_ir::jit::JitSimulator;
    use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
    use rrtl_sv_frontend::import_sv;

    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/sv");
    let src = std::fs::read_to_string(format!("{base}/workload.sv")).unwrap();
    let imported = import_sv(&src, Some("workload")).unwrap();
    let compiled = rrtl_core::compile(&imported.design).unwrap();
    let program = lower_to_packed_program(&compiled, "workload").unwrap();
    let machine = lower_to_machine_program(&program);
    let idx = |n: &str| program.signals.iter().position(|s| s.name.ends_with(n)).unwrap();
    let (clk, load, seed_in, din, acc, counter) =
        (idx(".clk"), idx(".load"), idx(".seed"), idx(".din"), idx(".acc"), idx(".counter"));

    let jit = JitSimulator::compile(&machine).unwrap();
    let tick = jit.batch_ticker();
    let cores = rayon::current_num_threads();
    let m = cores * 64;

    const CHUNK: usize = 1024;
    let work = |state: &mut [i64], i: usize| {
        let count = if i < m / 8 { 100_000usize } else { 4_000 };
        state[clk * 2] = 1;
        state[din * 2] = ((i as u32).wrapping_mul(2_654_435_761) | 1) as i64;
        state[load * 2] = 1;
        state[seed_in * 2] = count as i64;
        tick(state, 1);
        state[load * 2] = 0;
        let mut ran = 0;
        while state[counter * 2] != 0 {
            assert!(ran < count, "instance {i} did not halt");
            tick(state, CHUNK);
            ran += CHUNK;
        }
        assert_eq!(ran, count.next_multiple_of(CHUNK));
        (ran + 1, state[acc * 2])
    };
    let (cycles, fixed, dynamic) = batch::compare_schedules(jit.state_words(), m, cores, work);
    println!("Verified {m} instances on {cores} workers, {cycles} total cycles");
    println!("Fixed chunks {:.1} M cycles/s", cycles as f64 / fixed / 1e6);
    println!("Dynamic scheduling {:.1} M cycles/s", cycles as f64 / dynamic / 1e6);
}

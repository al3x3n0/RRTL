//! Run the Verilator benchmark loop through the production AOT backend.
#[path = "support/picorv32.rs"]
mod picorv32;
use rrtl_sim_ir::aot::AotSimulator as Simulator;
use std::time::Instant;

fn main() {
    let bench = picorv32::Bench::new(5_000_000);
    let t0 = Instant::now();
    let mut sim = Simulator::compile(&bench.machine).expect("aot compile");
    println!(
        "AOT compile: {:.0} ms ({} signals)",
        t0.elapsed().as_secs_f64() * 1e3,
        sim.signal_count()
    );
    let (rate, fetches) = bench.drive(&mut sim, |_, _| {});
    println!(
        "AOT picorv32: {} cycles, {fetches} mem reads, {rate:.2} Mcyc/s (MEM_LAT={})",
        bench.cycles, bench.latency
    );
}

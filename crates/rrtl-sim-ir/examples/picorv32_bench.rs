//! Compare plain and activity-skipping JITs on the Verilator benchmark loop.
#[path = "support/picorv32.rs"]
mod picorv32;
use rrtl_sim_ir::jit::JitSimulator as Simulator;

fn main() {
    let bench = picorv32::Bench::new(5_000_000);
    let mut plain = Simulator::compile(&bench.machine).expect("jit compile");
    let (mc0, f0) = bench.drive(&mut plain, |_, _| {});
    println!(
        "RRTL-JIT picorv32: {} cycles, {f0} mem reads, {mc0:.2} Mcyc/s (MEM_LAT={})",
        bench.cycles, bench.latency
    );

    let mut act =
        Simulator::compile_activity_instrumented(&bench.machine).expect("activity jit compile");
    let (mc1, f1) = bench.drive(&mut act, |_, _| {});
    assert_eq!(f0, f1, "activity JIT read count differs from plain JIT");
    let rate = act.activity_skip_rate().unwrap_or(0.0);
    println!(
        "RRTL-JIT+activity: {} cycles, {f1} mem reads, {mc1:.2} Mcyc/s, skip {:.1}% => {:.2}x vs oblivious",
        bench.cycles, rate * 100.0, mc1 / mc0,
    );
}

//! Switching-activity / power instrumentation on the bit-parallel batch engine,
//! WITHOUT losing the moat: toggle counting is a lane-parallel `popcount` of
//! `state ^ prev` per signal each tick, accumulated into a small per-signal
//! buffer — no per-cycle readback, no per-net trace. The instrument reuses the
//! engine's own XOR/popcount primitive, so an instrumented batch run stays a
//! batch run.
//!
//! Dynamic power ∝ Σ_net (toggles · C_net · V²f). We take toggle counts as the
//! engine primitive and use per-net FANOUT (number of readers) as a
//! capacitance proxy for a relative "activity energy" — the weighting is a model
//! choice left to the caller; the engine just counts transitions.
//!
//! Validated: the aggregate popcount accumulator equals an independent per-lane,
//! per-cycle recount (bit-exact instrument), on the crc32 gate netlist.
//! Build: cargo run --release -p rrtl-sim-ir --example power_probe
use rrtl_sim_ir::bitparallel::BitParallelSimulator;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedInstrKind};

fn main() {
    let json = std::fs::read_to_string("bench/sv/crc32_gates.json").expect("read netlist");
    let gates = rrtl_sv_frontend::import_yosys_netlist(&json, "crc32").expect("import");
    let gc = rrtl_core::compile(&gates).unwrap();
    let program = lower_to_packed_program(&gc, "crc32").unwrap();
    let machine = lower_to_machine_program(&program);
    let gh = |n: &str| gc.find_module("crc32").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
    let idx = |n: &str| program.signal_index(gh(n)).unwrap();
    let nsig = program.signals.len();

    // Per-net fanout (reader count) as a capacitance proxy, from the machine ops.
    let fanout = fanout_per_signal(&machine, nsig);

    let lanes = 256;
    let cycles = 200u64;
    let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
    for l in 0..lanes {
        bp.set_signal(idx("clk"), l, true);
    }
    bp.enable_toggle_counting();

    // Independent per-lane recount to prove the aggregate instrument is exact.
    let mut prev: Vec<Vec<bool>> = (0..nsig).map(|s| (0..lanes).map(|l| bp.get_signal(s, l)).collect()).collect();
    let mut recount = vec![0u64; nsig];

    for cyc in 0..cycles {
        let rst = cyc < 1;
        for l in 0..lanes {
            let din = ((cyc + l as u64).wrapping_mul(2654435761) >> 13) & 0xff;
            bp.set_signal(idx("rst"), l, rst);
            for i in 0..8 {
                bp.set_signal(idx(&format!("din_{i}")), l, (din >> i) & 1 == 1);
            }
        }
        bp.tick();
        for s in 0..nsig {
            for l in 0..lanes {
                let cur = bp.get_signal(s, l);
                if cur != prev[s][l] {
                    recount[s] += 1;
                    prev[s][l] = cur;
                }
            }
        }
    }

    // Validate the instrument.
    let exact = (0..nsig).all(|s| bp.toggle_count(s) == recount[s]);
    println!("crc32 activity/power probe: {lanes} lanes × {cycles} cyc, {nsig} nets");
    println!("  instrument vs independent recount: {}", if exact { "BIT-EXACT" } else { "MISMATCH" });
    assert!(exact, "toggle instrument diverged from the recount");

    // Aggregate activity + a fanout-weighted relative energy.
    let total = bp.total_toggles();
    let lane_cyc = lanes as u64 * cycles;
    let energy: f64 = (0..nsig).map(|s| bp.toggle_count(s) as f64 * fanout[s] as f64).sum();
    println!("  total toggles: {total}  ({:.2} transitions / net / cycle across the batch)", total as f64 / (nsig as f64 * lane_cyc as f64));
    println!("  fanout-weighted activity energy (relative): {energy:.3e}");

    // The hottest nets — where the switching power goes.
    let mut ranked: Vec<usize> = (0..nsig).collect();
    ranked.sort_by_key(|&s| std::cmp::Reverse(bp.toggle_count(s)));
    println!("  hottest nets (toggles, fanout):");
    for &s in ranked.iter().take(6) {
        println!("    {:<24} {:>10}  fanout {}", program.signals[s].name, bp.toggle_count(s), fanout[s]);
    }
    println!("  → activity/energy for the whole batch, one popcount/net/cycle, zero per-cycle readback — moat intact");
}

/// Reader count per signal: how many machine instructions read each signal
/// (a `Signal(s)` operand), summed across all streams — a fanout/capacitance proxy.
fn fanout_per_signal(m: &rrtl_sim_ir::PackedMachineProgram, nsig: usize) -> Vec<u32> {
    let mut fo = vec![0u32; nsig];
    for block in [&m.streams.async_reset_comb, &m.streams.comb, &m.streams.tick_next, &m.streams.tick_commit] {
        for pkt in &block.packets {
            for instr in &pkt.instrs {
                if let PackedInstrKind::Signal(s) = &instr.kind {
                    if *s < nsig {
                        fo[*s] += 1;
                    }
                }
            }
        }
    }
    fo
}

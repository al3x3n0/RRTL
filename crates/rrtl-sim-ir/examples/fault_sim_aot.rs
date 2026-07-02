//! Fault simulation on the bit-parallel AOT — the fault campaign (§4g.15) moved
//! from the frozen interpreter onto the throughput engine (~96×-Verilator,
//! clang -O3 auto-vectorized).
//!
//! The AOT emits a second entry point `tick_bp_force(st, fm, fv, ng, nc)` whose
//! per-lane force masks clamp `v = (v & ~m) | (m & val)` after every comb store
//! and register commit — the interpreter's exact clamp points, so faults
//! propagate identically. The unforced `tick_bp` is untouched (the pure batch
//! path pays nothing).
//!
//! Campaign: crc32 gate netlist (195 cells, 32 flops), both stuck-at polarities
//! per flop = 64 faults + golden lane, one AOT batch. Validated three ways:
//!   1. golden lane bit-exact vs the fault-free scalar reference;
//!   2. per-fault detection verdicts IDENTICAL to the interpreter campaign;
//!   3. coverage 100% (the crc32 ground truth from §4g.15).
//!
//! Build: cargo run --release --features aot -p rrtl-sim-ir --example fault_sim_aot
use rrtl_sim_ir::bitparallel::{BitParallelAot, BitParallelSimulator};
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedSignalKind};

fn main() {
    let json = std::fs::read_to_string("bench/sv/crc32_gates.json").expect("read netlist");
    let gates = rrtl_sv_frontend::import_yosys_netlist(&json, "crc32").expect("import netlist");
    let gc = rrtl_core::compile(&gates).unwrap();
    let program = lower_to_packed_program(&gc, "crc32").unwrap();
    let machine = lower_to_machine_program(&program);
    let gh = |n: &str| gc.find_module("crc32").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
    let idx = |n: &str| program.signal_index(gh(n)).unwrap();

    // Fault sites: every flop, both polarities; lane 0 = golden.
    let regs: Vec<usize> = program
        .signals
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind == PackedSignalKind::Reg)
        .map(|(i, _)| i)
        .collect();
    let faults: Vec<(usize, bool)> = regs.iter().flat_map(|&i| [(i, false), (i, true)]).collect();
    let lanes = faults.len() + 1;
    println!("crc32 fault campaign on the bit-parallel AOT: {} faults + golden = {lanes} lanes", faults.len());

    let mut aot = BitParallelAot::compile_lanes(&machine, lanes).expect("bit-parallel AOT");
    let mut interp = BitParallelSimulator::new(&machine, lanes).expect("interpreter");
    for (f, &(sig, stuck)) in faults.iter().enumerate() {
        aot.set_force(f + 1, sig, stuck);
        interp.set_force(sig, f + 1, stuck);
    }

    // Fault-free scalar oracle for the golden lane.
    let mut gold = rrtl_core::Simulator::new(&gates, "crc32").unwrap();
    gold.set(gh("clk"), 1);
    for l in 0..lanes {
        aot.set_signal(l, idx("clk"), true);
        interp.set_signal(idx("clk"), l, true);
    }

    let out: Vec<usize> = (0..32).map(|i| idx(&format!("crc_{i}"))).collect();
    let read_aot = |a: &BitParallelAot, lane: usize| -> u32 {
        out.iter().enumerate().fold(0, |acc, (b, &o)| acc | ((a.get_signal(lane, o) as u32) << b))
    };
    let read_interp = |s: &BitParallelSimulator, lane: usize| -> u32 {
        out.iter().enumerate().fold(0, |acc, (b, &o)| acc | ((s.get_signal(o, lane) as u32) << b))
    };

    let mut det_aot = vec![false; faults.len()];
    let mut det_interp = vec![false; faults.len()];
    let mut golden_mism = 0u64;
    let cycles = 96u64;
    for cyc in 0..cycles {
        let rst = cyc < 1;
        let din = (cyc.wrapping_mul(2654435761) >> 13) & 0xff;
        gold.set(gh("rst"), rst as u128);
        for l in 0..lanes {
            aot.set_signal(l, idx("rst"), rst);
            interp.set_signal(idx("rst"), l, rst);
        }
        for i in 0..8 {
            let bit = (din >> i) & 1 == 1;
            gold.set(gh(&format!("din_{i}")), bit as u128);
            for l in 0..lanes {
                aot.set_signal(l, idx(&format!("din_{i}")), bit);
                interp.set_signal(idx(&format!("din_{i}")), l, bit);
            }
        }
        aot.tick();
        interp.tick();
        gold.tick();

        let g_scalar = (0..32).fold(0u32, |acc, b| acc | ((gold.get(gh(&format!("crc_{b}"))) as u32 & 1) << b));
        let (ga, gi) = (read_aot(&aot, 0), read_interp(&interp, 0));
        if ga != g_scalar || gi != g_scalar {
            golden_mism += 1;
        }
        for f in 0..faults.len() {
            if !det_aot[f] && read_aot(&aot, f + 1) != ga {
                det_aot[f] = true;
            }
            if !det_interp[f] && read_interp(&interp, f + 1) != gi {
                det_interp[f] = true;
            }
        }
    }

    println!(
        "  golden lane (AOT & interp) vs fault-free scalar ({cycles} cyc): {}",
        if golden_mism == 0 { "BIT-EXACT" } else { "MISMATCH" }
    );
    assert_eq!(golden_mism, 0);
    let agree = det_aot == det_interp;
    println!(
        "  per-fault verdicts AOT vs interpreter: {}",
        if agree { "IDENTICAL (all faults)" } else { "DIVERGED" }
    );
    assert!(agree, "AOT fault campaign diverged from the interpreter");
    let n_det = det_aot.iter().filter(|d| **d).count();
    println!(
        "  fault coverage: {}/{} = {:.1}%  — the campaign now runs on the ~96×-Verilator engine",
        n_det,
        faults.len(),
        100.0 * n_det as f64 / faults.len() as f64
    );
    assert_eq!(n_det, faults.len(), "crc32 ground truth is 100% coverage");
}

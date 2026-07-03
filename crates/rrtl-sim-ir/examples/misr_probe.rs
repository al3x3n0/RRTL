//! MISR signature on the bit-parallel batch engine — the streaming hash-fold that
//! replaces per-cycle divergence checking with ONE readback per lane.
//!
//! A fault campaign normally detects a fault by comparing each faulty lane's
//! observed outputs to the golden lane EVERY cycle (per-cycle readback / compare).
//! A MISR folds the whole observed lane×time stream into a per-lane 64-bit
//! signature on-device; at the end, a lane whose signature differs from golden
//! diverged *somewhere* — one comparison per lane, no per-cycle traffic. This is
//! the primitive that lets a GPU/AOT campaign run N cycles per launch and read
//! back only a tiny signature buffer.
//!
//! We run the crc32 stuck-at campaign (64 faults + golden = 65 lanes) BOTH ways
//! in one pass — per-cycle output comparison AND the MISR signature — and check
//! the detection verdicts are IDENTICAL (aliasing at 64 bits is ~2⁻⁶⁴). The MISR
//! compresses 32 observed bits × 96 cycles = 3072 bits/lane into 64.
//!
//! Build: cargo run --release -p rrtl-sim-ir --example misr_probe
use rrtl_sim_ir::bitparallel::BitParallelSimulator;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedSignalKind};

fn main() {
    let json = std::fs::read_to_string("bench/sv/crc32_gates.json").expect("read netlist");
    let gates = rrtl_sv_frontend::import_yosys_netlist(&json, "crc32").expect("import");
    let gc = rrtl_core::compile(&gates).unwrap();
    let program = lower_to_packed_program(&gc, "crc32").unwrap();
    let machine = lower_to_machine_program(&program);
    let gh = |n: &str| gc.find_module("crc32").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
    let idx = |n: &str| program.signal_index(gh(n)).unwrap();

    let regs: Vec<usize> = program.signals.iter().enumerate().filter(|(_, s)| s.kind == PackedSignalKind::Reg).map(|(i, _)| i).collect();
    let faults: Vec<(usize, bool)> = regs.iter().flat_map(|&i| [(i, false), (i, true)]).collect();
    let lanes = faults.len() + 1; // lane 0 golden
    let out: Vec<usize> = (0..32).map(|i| idx(&format!("crc_{i}"))).collect();

    let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
    for (f, &(sig, stuck)) in faults.iter().enumerate() {
        bp.set_force(sig, f + 1, stuck);
    }
    for l in 0..lanes {
        bp.set_signal(idx("clk"), l, true);
    }
    bp.enable_misr(&out); // fold the 32 crc outputs into a per-lane signature

    // Per-cycle reference detection (compare each lane's crc word to golden each cycle).
    let cycles = 96u64;
    let mut det_percycle = vec![false; lanes];
    let read = |bp: &BitParallelSimulator, lane: usize| -> u32 {
        out.iter().enumerate().fold(0, |acc, (b, &o)| acc | ((bp.get_signal(o, lane) as u32) << b))
    };
    for cyc in 0..cycles {
        let rst = cyc < 1;
        let din = (cyc.wrapping_mul(2654435761) >> 13) & 0xff;
        for l in 0..lanes {
            bp.set_signal(idx("rst"), l, rst);
            for i in 0..8 {
                bp.set_signal(idx(&format!("din_{i}")), l, (din >> i) & 1 == 1);
            }
        }
        bp.tick();
        let g = read(&bp, 0);
        for l in 1..lanes {
            if !det_percycle[l] && read(&bp, l) != g {
                det_percycle[l] = true;
            }
        }
    }

    // MISR detection: one comparison per lane, at the end.
    let golden_sig = bp.misr_signature(0);
    let det_misr: Vec<bool> = (0..lanes).map(|l| bp.misr_signature(l) != golden_sig).collect();

    println!("crc32 fault campaign, MISR signature vs per-cycle detection ({lanes} lanes, {cycles} cyc):");
    println!("  golden lane signature: 0x{golden_sig:016x}");
    let agree = (1..lanes).all(|l| det_misr[l] == det_percycle[l]);
    let n_misr = det_misr[1..].iter().filter(|d| **d).count();
    let n_pc = det_percycle[1..].iter().filter(|d| **d).count();
    println!("  faults detected: MISR {n_misr}/{}, per-cycle {n_pc}/{}", faults.len(), faults.len());
    println!("  MISR verdicts vs per-cycle verdicts: {}", if agree { "IDENTICAL" } else { "DIVERGED" });
    assert!(agree, "MISR detection diverged from per-cycle detection");

    let observed_bits = out.len() as u64 * cycles;
    println!(
        "  compression: {observed_bits} observed bits/lane → 64-bit signature ({}× smaller), read back ONCE not per cycle",
        observed_bits / 64
    );
    println!("  → the on-device detection primitive: fold N cycles, compare signatures once — no per-cycle readback");
}

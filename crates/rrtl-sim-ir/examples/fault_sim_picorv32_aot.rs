//! The picorv32 fault campaign AT SCALE ON THE FAST ENGINE: all 3,194 stuck-at
//! faults of the synthesized core (11,735 cells, 1,597 flops) graded in one
//! 3,195-lane batch on the bit-parallel AOT (§4g.4b, the ~96×-Verilator engine),
//! via the emitted `tick_bp_force` fault-injection entry point.
//!
//! Stimulus: the compute-and-store loop from §4g.15 (the best of the three
//! characterized streams — `sw` exposes the accumulator on `mem_wdata`, making
//! datapath faults observable; ~20% coverage ground truth). Validation:
//!   1. golden lane bit-exact vs the fault-free scalar reference (400 cyc);
//!   2. per-fault detection verdicts IDENTICAL to the interpreter campaign;
//!   3. coverage equals the interpreter's (the §4g.15 characterization).
//!
//! Needs bench/sv/picorv32_gates.json (gitignored, 6.8MB):
//!   yosys -q bench/sv/synth_picorv32.ys
//! Build: cargo run --release --features aot -p rrtl-sim-ir --example fault_sim_picorv32_aot
use rrtl_sim_ir::bitparallel::{BitParallelAot, BitParallelSimulator};
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedSignalKind};

fn main() {
    let path = "bench/sv/picorv32_gates.json";
    let Ok(json) = std::fs::read_to_string(path) else {
        println!("skip: {path} not present (gitignored 6.8MB). Generate: yosys -q bench/sv/synth_picorv32.ys");
        return;
    };
    let gates = rrtl_sv_frontend::import_yosys_netlist(&json, "picorv32").expect("import netlist");
    let gc = rrtl_core::compile(&gates).unwrap();
    let program = lower_to_packed_program(&gc, "picorv32").unwrap();
    let machine = lower_to_machine_program(&program);
    let gh = |n: &str| gc.find_module("picorv32").unwrap().signals.iter().find(|s| s.name == n).map(|s| s.handle);
    let idx = |n: &str| gh(n).and_then(|h| program.signal_index(h)).unwrap_or_else(|| panic!("no signal {n}"));

    let regs: Vec<usize> = program
        .signals
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind == PackedSignalKind::Reg)
        .map(|(i, _)| i)
        .collect();
    let faults: Vec<(usize, bool)> = regs.iter().flat_map(|&i| [(i, false), (i, true)]).collect();
    let lanes = faults.len() + 1;
    println!(
        "picorv32 fault campaign on the bit-parallel AOT: {} cells, {} flops → {} faults + golden = {lanes} lanes ({} u64 groups)",
        11_735,
        regs.len(),
        faults.len(),
        lanes.div_ceil(64)
    );

    let t0 = std::time::Instant::now();
    let mut aot = BitParallelAot::compile_lanes(&machine, lanes).expect("bit-parallel AOT (needs clang)");
    println!("  AOT compile (clang -O3, tick_bp + tick_bp_force over 11,735 cells): {:.1}s", t0.elapsed().as_secs_f32());
    let mut interp = BitParallelSimulator::new(&machine, lanes).expect("interpreter");
    for (f, &(sig, stuck)) in faults.iter().enumerate() {
        aot.set_force(f + 1, sig, stuck);
        interp.set_force(sig, f + 1, stuck);
    }

    // Fault-free scalar oracle for the golden lane.
    let mut gold = rrtl_core::Simulator::new(&gates, "picorv32").unwrap();
    let set_gold = |g: &mut rrtl_core::Simulator, n: &str, v: u128| {
        if let Some(h) = gh(n) {
            g.set(h, v);
        }
    };
    set_gold(&mut gold, "clk", 1);
    let clk = idx("clk");
    for l in 0..lanes {
        aot.set_signal(l, clk, true);
        interp.set_signal(clk, l, true);
    }

    // Observation: the 71-bit memory interface (same as §4g.15).
    let mut obs: Vec<usize> = Vec::new();
    for n in ["mem_valid", "mem_instr", "trap"] {
        obs.push(idx(n));
    }
    for (base, w) in [("mem_addr", 32), ("mem_wdata", 32), ("mem_wstrb", 4)] {
        for b in 0..w {
            obs.push(idx(&format!("{base}_{b}")));
        }
    }
    let read_aot = |a: &BitParallelAot, lane: usize| -> u128 {
        obs.iter().enumerate().fold(0u128, |acc, (b, &o)| acc | ((a.get_signal(lane, o) as u128) << b))
    };
    let read_interp = |s: &BitParallelSimulator, lane: usize| -> u128 {
        obs.iter().enumerate().fold(0u128, |acc, (b, &o)| acc | ((s.get_signal(o, lane) as u128) << b))
    };
    let read_gold = |g: &rrtl_core::Simulator| -> u128 {
        let names: Vec<String> = ["mem_valid", "mem_instr", "trap"]
            .iter()
            .map(|s| s.to_string())
            .chain((0..32).map(|b| format!("mem_addr_{b}")))
            .chain((0..32).map(|b| format!("mem_wdata_{b}")))
            .chain((0..4).map(|b| format!("mem_wstrb_{b}")))
            .collect();
        names.iter().enumerate().fold(0u128, |acc, (b, n)| acc | ((gh(n).map(|h| g.get(h)).unwrap_or(0) & 1) << b))
    };

    // The compute-and-store stimulus (§4g.15's best): addi x2,x0,16 / addi x1,x1,imm
    // / xor x1,x1,x2 / sw x1,0(x2), each held 8 cycles.
    let stim = |c: u64| -> u32 {
        let n = c / 32;
        match (c / 8) % 4 {
            0 => 0x0100_0113,
            1 => (((n.wrapping_mul(2654435761) >> 20) as u32 & 0xfff) << 20) | 0x0000_8093,
            2 => 0x0020_C0B3,
            _ => 0x0011_2023,
        }
    };

    let resetn = idx("resetn");
    let mem_ready = idx("mem_ready");
    let rdata: Vec<usize> = (0..32).map(|i| idx(&format!("mem_rdata_{i}"))).collect();
    let mut det_aot = vec![false; faults.len()];
    let mut det_interp = vec![false; faults.len()];
    let mut golden_mism = 0u64;
    let cycles = 400u64;
    let t1 = std::time::Instant::now();
    for cyc in 0..cycles {
        let rn = cyc >= 4;
        let rd = stim(cyc);
        set_gold(&mut gold, "resetn", rn as u128);
        set_gold(&mut gold, "mem_ready", 1);
        for l in 0..lanes {
            aot.set_signal(l, resetn, rn);
            aot.set_signal(l, mem_ready, true);
            interp.set_signal(resetn, l, rn);
            interp.set_signal(mem_ready, l, true);
        }
        for i in 0..32 {
            let bit = (rd >> i) & 1 == 1;
            set_gold(&mut gold, &format!("mem_rdata_{i}"), bit as u128);
            for l in 0..lanes {
                aot.set_signal(l, rdata[i], bit);
                interp.set_signal(rdata[i], l, bit);
            }
        }
        aot.tick();
        interp.tick();
        gold.tick();

        let g_scalar = read_gold(&gold);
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
    println!("  campaign wall (AOT + interpreter side-by-side, {cycles} cyc): {:.1}s", t1.elapsed().as_secs_f32());

    println!(
        "  golden lane (AOT & interp) vs fault-free scalar ({cycles} cyc): {}",
        if golden_mism == 0 { "BIT-EXACT" } else { "MISMATCH" }
    );
    assert_eq!(golden_mism, 0);
    let agree = det_aot == det_interp;
    println!(
        "  per-fault verdicts AOT vs interpreter (all {} faults): {}",
        faults.len(),
        if agree { "IDENTICAL" } else { "DIVERGED" }
    );
    assert!(agree, "AOT campaign diverged from the interpreter");
    let n_det = det_aot.iter().filter(|d| **d).count();
    println!(
        "  fault coverage: {}/{} = {:.1}%  — 3,194 faults graded on the ~96×-Verilator engine",
        n_det,
        faults.len(),
        100.0 * n_det as f64 / faults.len() as f64
    );
}

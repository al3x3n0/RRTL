//! Toggle coverage on the bit-parallel batch engine — the cheapest moat-native
//! instrument, and a direct demonstration that the batch axis *closes coverage*.
//!
//! A net is toggle-covered if it is ever observed both 0 and 1. The instrument
//! folds each cycle's state into per-signal `seen0`/`seen1` bits with one
//! OR-reduction per net (masked to valid lanes) — no per-cycle readback. Crucially
//! the fold is aggregate ACROSS LANES, so coverage is the *union* over the whole
//! stimulus batch: put P diverse stimuli in the lanes and one run closes the
//! coverage of P independent runs.
//!
//! We sweep lane count at a fixed short cycle budget and watch coverage climb as
//! more diverse stimulus lanes are added, then validate the aggregate `seen`
//! masks bit-exact against an independent per-lane, per-cycle recount.
//!
//! Build: cargo run --release -p rrtl-sim-ir --example coverage_probe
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
    let nsig = program.signals.len();

    // A short cycle budget so a single stimulus lane leaves real coverage gaps.
    let cycles = 6u64;
    // Per-(lane,cycle) diverse stimulus: distinct seeds → distinct trajectories.
    let din_of = |lane: usize, cyc: u64| ((cyc + lane as u64 * 2654435761).wrapping_mul(40503) >> 7) & 0xff;

    let run = |lanes: usize| -> (usize, usize) {
        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        for l in 0..lanes {
            bp.set_signal(idx("clk"), l, true);
        }
        bp.enable_toggle_coverage();
        for cyc in 0..cycles {
            for l in 0..lanes {
                let din = din_of(l, cyc);
                bp.set_signal(idx("rst"), l, cyc < 1);
                for i in 0..8 {
                    bp.set_signal(idx(&format!("din_{i}")), l, (din >> i) & 1 == 1);
                }
            }
            bp.tick();
        }
        bp.toggle_coverage()
    };

    println!("crc32 toggle coverage vs stimulus breadth ({cycles} cycles, {nsig} nets):");
    for &lanes in &[1usize, 4, 16, 64, 256] {
        let (cov, tot) = run(lanes);
        println!("  {lanes:>4} lane(s): {cov}/{tot} nets toggled = {:.1}%", 100.0 * cov as f64 / tot as f64);
    }

    // Validate the aggregate instrument bit-exact against an independent recount.
    let lanes = 64;
    let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
    for l in 0..lanes {
        bp.set_signal(idx("clk"), l, true);
    }
    bp.enable_toggle_coverage();
    let mut r0 = vec![false; nsig];
    let mut r1 = vec![false; nsig];
    let obs = |bp: &BitParallelSimulator, r0: &mut [bool], r1: &mut [bool]| {
        for s in 0..nsig {
            for l in 0..lanes {
                if bp.get_signal(s, l) {
                    r1[s] = true;
                } else {
                    r0[s] = true;
                }
            }
        }
    };
    obs(&bp, &mut r0, &mut r1); // seed (matches enable's seeding pass)
    for cyc in 0..cycles {
        for l in 0..lanes {
            let din = din_of(l, cyc);
            bp.set_signal(idx("rst"), l, cyc < 1);
            for i in 0..8 {
                bp.set_signal(idx(&format!("din_{i}")), l, (din >> i) & 1 == 1);
            }
        }
        bp.tick();
        obs(&bp, &mut r0, &mut r1);
    }
    let exact = (0..nsig).all(|s| bp.signal_toggled(s) == (r0[s] && r1[s]));
    println!("  instrument vs independent recount ({lanes} lanes): {}", if exact { "BIT-EXACT" } else { "MISMATCH" });
    assert!(exact, "coverage instrument diverged from recount");

    // The residual uncovered nets — and the honest reason.
    let uncov = bp.uncovered_signals();
    let clk_stuck = uncov.iter().filter(|&&s| program.signals[s].kind == PackedSignalKind::Input && program.signals[s].name.ends_with("clk")).count();
    println!("  uncovered at {lanes} lanes: {} nets ({} is the clock — a cycle-based sim never toggles it, §4j)", uncov.len(), clk_stuck);
    for &s in uncov.iter().take(4) {
        println!("    never toggled: {}", program.signals[s].name);
    }
    println!("  → coverage is the UNION over the lane batch: more stimulus lanes close more nets, one run, no readback");

    picorv32_coverage();
}

/// crc32 is small and covers fast; a real core is where coverage is hard and the
/// batch axis pays. Same instrument on picorv32, diverse per-lane instruction
/// streams — coverage climbs sharply with stimulus breadth.
fn picorv32_coverage() {
    let path = "bench/sv/picorv32_gates.json";
    let Ok(json) = std::fs::read_to_string(path) else {
        println!("\npicorv32: skip ({path} absent)");
        return;
    };
    let gates = rrtl_sv_frontend::import_yosys_netlist(&json, "picorv32").expect("import");
    let gc = rrtl_core::compile(&gates).unwrap();
    let program = lower_to_packed_program(&gc, "picorv32").unwrap();
    let machine = lower_to_machine_program(&program);
    let gh = |n: &str| gc.find_module("picorv32").unwrap().signals.iter().find(|s| s.name == n).map(|s| s.handle);
    let idx = |n: &str| gh(n).and_then(|h| program.signal_index(h)).unwrap();
    let nsig = program.signals.len();

    let resetn = idx("resetn");
    let mem_ready = idx("mem_ready");
    let clk = idx("clk");
    let rdata: Vec<usize> = (0..32).map(|i| idx(&format!("mem_rdata_{i}"))).collect();
    let cycles = 80u64;

    // Per-lane compute-and-store loop with a lane-varying immediate, so different
    // lanes exercise different datapath values (diverse stimulus for the union).
    let instr = |lane: usize, cyc: u64| -> u32 {
        let n = cyc / 32;
        match (cyc / 8) % 4 {
            0 => 0x0100_0113,                                                                     // addi x2,x0,16
            1 => (((n.wrapping_add(lane as u64).wrapping_mul(2654435761) >> 20) as u32 & 0xfff) << 20) | 0x0000_8093, // addi x1,x1,imm(lane)
            2 => 0x0020_C0B3,                                                                     // xor x1,x1,x2
            _ => 0x0011_2023,                                                                     // sw x1,0(x2)
        }
    };

    let run = |lanes: usize| -> (usize, usize) {
        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        for l in 0..lanes {
            bp.set_signal(clk, l, true);
        }
        bp.enable_toggle_coverage();
        for cyc in 0..cycles {
            for l in 0..lanes {
                bp.set_signal(resetn, l, cyc >= 4);
                bp.set_signal(mem_ready, l, true);
                let w = instr(l, cyc);
                for i in 0..32 {
                    bp.set_signal(rdata[i], l, (w >> i) & 1 == 1);
                }
            }
            bp.tick();
        }
        bp.toggle_coverage()
    };

    println!("\npicorv32 toggle coverage vs stimulus breadth ({cycles} cycles, {nsig} nets):");
    for &lanes in &[1usize, 8, 64] {
        let (cov, tot) = run(lanes);
        println!("  {lanes:>4} lane(s): {cov}/{tot} nets toggled = {:.1}%", 100.0 * cov as f64 / tot as f64);
    }
    println!("  → a single stimulus leaves many control/datapath nets untoggled; the diverse lane batch closes them in one run");
}

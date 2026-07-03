//! State (value) coverage on the bit-parallel batch engine — the coverage metric
//! beyond toggle: which VALUES a signal group (an FSM state register) actually
//! reached, aggregated across the whole stimulus batch. Moat-native for a narrow
//! group: each value bin is a pure bitwise match over the lane words, so cost is
//! 2^k bitwise ops, no per-lane extract.
//!
//! On the one-hot unlock FSM (s0..s3), the legal states are the one-hot values
//! {1,2,4,8}; anything else (0 = no state, or multi-hot) is illegal. Three points:
//!   1. batch closes state coverage — diverse per-lane stimulus reaches states a
//!      single stimulus does not (the union again);
//!   2. bit-exact against an independent per-lane recount;
//!   3. composition with fault injection — a stuck-at that breaks one-hotness
//!      drives lanes into the ILLEGAL state 0, which state coverage reveals (a bug
//!      the toggle metric would miss).
//!
//! Build: cargo run --release -p rrtl-sim-ir --example state_coverage_probe
use rrtl_sim_ir::bitparallel::BitParallelSimulator;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
use rrtl_core::{compile, uint, Design};

fn main() {
    let mut design = Design::new();
    {
        let mut d = design.module("Lock");
        let clk = d.input("clk", uint(1));
        let btn = d.input("btn", uint(1));
        let s0 = d.reg("s0", uint(1));
        let s1 = d.reg("s1", uint(1));
        let s2 = d.reg("s2", uint(1));
        let s3 = d.reg("s3", uint(1));
        for r in [s0, s1, s2, s3] {
            d.clock(r, clk);
        }
        d.next(s0, (s0.value() & !btn.value()) | (s2.value() & !btn.value()));
        d.next(s1, (s0.value() & btn.value()) | (s1.value() & btn.value()));
        d.next(s2, s1.value() & !btn.value());
        d.next(s3, (s2.value() & btn.value()) | s3.value());
    }
    let compiled = compile(&design).unwrap();
    let program = lower_to_packed_program(&compiled, "Lock").unwrap();
    let machine = lower_to_machine_program(&program);
    let idx = |n: &str| program.signal_index(compiled.find_module("Lock").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle).unwrap();
    let grp = [idx("s0"), idx("s1"), idx("s2"), idx("s3")];
    // value = s0 | s1<<1 | s2<<2 | s3<<3; legal one-hot states:
    let legal = [1u32, 2, 4, 8]; // s0, s1, s2, s3
    let state_name = |v: u32| match v {
        1 => "s0",
        2 => "s1",
        4 => "s2",
        8 => "s3",
        0 => "NONE(illegal)",
        _ => "multi(illegal)",
    };
    let cycles = 24u64;
    // Diverse per-lane input so different lanes walk different state paths. Lane 0
    // is a deliberately poor stimulus (never presses btn → never leaves s0), so a
    // single stimulus covers 1 state while the diverse batch covers all four.
    let btn_of = |lane: usize, cyc: u64| lane != 0 && ((cyc + lane as u64).wrapping_mul(2654435761) >> 19) & 1 == 1;

    let run = |lanes: usize, fault: bool| -> (BitParallelSimulator, usize) {
        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        for l in 0..lanes {
            bp.set_signal(idx("clk"), l, true);
            bp.set_signal(idx("s0"), l, true); // one-hot init in s0
        }
        if fault {
            for l in (0..lanes).step_by(3) {
                bp.set_force(idx("s2"), l, false); // breaks one-hotness at state 2
            }
        }
        let id = bp.enable_value_coverage(&grp);
        for cyc in 0..cycles {
            for l in 0..lanes {
                bp.set_signal(idx("btn"), l, btn_of(l, cyc));
            }
            bp.tick();
        }
        (bp, id)
    };

    // 1. Batch closes state coverage (legal states reached vs stimulus breadth).
    println!("one-hot FSM state coverage vs stimulus breadth ({cycles} cyc, 4 legal states):");
    for &lanes in &[1usize, 4, 64] {
        let (bp, id) = run(lanes, false);
        let legal_hit = legal.iter().filter(|&&v| bp.value_covered(id, v)).count();
        let cov = bp.covered_values(id);
        println!("  {lanes:>3} lane(s): {legal_hit}/4 legal states [{}]", cov.iter().map(|&v| state_name(v)).collect::<Vec<_>>().join(", "));
    }

    // 2. Validate bit-exact against an independent per-lane recount at 64 lanes.
    let lanes = 64;
    let (bp, id) = run(lanes, false);
    let mut seen = vec![false; 16];
    {
        // recompute by replaying the same run and assembling each lane's value.
        let mut b2 = BitParallelSimulator::new(&machine, lanes).unwrap();
        for l in 0..lanes {
            b2.set_signal(idx("clk"), l, true);
            b2.set_signal(idx("s0"), l, true);
        }
        let mark = |b: &BitParallelSimulator, seen: &mut [bool]| {
            for l in 0..lanes {
                let v = grp.iter().enumerate().fold(0u32, |acc, (i, &s)| acc | ((b.get_signal(s, l) as u32) << i));
                seen[v as usize] = true;
            }
        };
        mark(&b2, &mut seen); // seed matches enable's seeding pass
        for cyc in 0..cycles {
            for l in 0..lanes {
                b2.set_signal(idx("btn"), l, btn_of(l, cyc));
            }
            b2.tick();
            mark(&b2, &mut seen);
        }
    }
    let exact = (0..16u32).all(|v| bp.value_covered(id, v) == seen[v as usize]);
    println!("  instrument vs independent recount (64 lanes): {}", if exact { "BIT-EXACT" } else { "MISMATCH" });
    assert!(exact, "value coverage diverged from recount");
    assert!(legal.iter().all(|&v| bp.value_covered(id, v)), "batch should reach all 4 legal states");
    assert!(!(0..16).any(|v| !legal.contains(&v) && bp.value_covered(id, v)), "golden run must reach no illegal state");

    // 3. Composition with a fault: the stuck-at drives lanes into ILLEGAL state 0.
    let (bpf, idf) = run(64, true);
    let illegal: Vec<u32> = bpf.covered_values(idf).into_iter().filter(|v| !legal.contains(v)).collect();
    println!(
        "  with s2 stuck-at-0 (1/3 of lanes): illegal states reached = [{}]",
        illegal.iter().map(|&v| format!("0x{v:x}={}", state_name(v))).collect::<Vec<_>>().join(", ")
    );
    assert!(bpf.value_covered(idf, 0), "the fault must drive the FSM into the illegal no-state (0000)");
    println!("  → state coverage reaches the illegal state the fault produces — a bug toggle coverage would miss");
}

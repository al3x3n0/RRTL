//! Sequential ATPG: generate a multi-cycle test SEQUENCE for a fault that no
//! single-cycle test can catch.
//!
//! Single-cycle ATPG (symbolic_exec.rs, Act 3) finds a test only if the fault is
//! excited and observed in one tick. A fault buried in sequential logic needs a
//! SEQUENCE: several cycles to walk the machine into the state that excites the
//! fault, then more to propagate the effect to an observable output. We build the
//! detection function over an N-cycle unrolling by running a golden and a faulted
//! machine in the SAME BDD manager over the SAME per-cycle input variables, then
//! OR-ing their output differences across all cycles. A satisfying assignment is
//! the input sequence; false means undetectable in ≤ N cycles.
//!
//! Target: the sequence-detector FSM (see symbolic_bmc.rs). A stuck-at-0 on the
//! internal state `s2` (the "saw 1,0" state) is invisible for two cycles and only
//! diverges at `unlock` on the third — so it needs the 3-cycle sequence 1,0,1, and
//! is provably undetectable in 1 or 2 cycles. We generate the sequence symbolically
//! and confirm it on the concrete bit-parallel engine (golden unlocks, faulty
//! never does).
//!
//! Build: cargo run --release -p rrtl-sim-ir --example sequential_atpg
use rrtl_sim_ir::bitparallel::BitParallelSimulator;
use rrtl_sim_ir::symbolic::SymbolicSimulator;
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
        let unlock = d.output("unlock", uint(1));
        d.assign(unlock, s3.value());
    }
    let compiled = compile(&design).unwrap();
    let program = lower_to_packed_program(&compiled, "Lock").unwrap();
    let machine = lower_to_machine_program(&program);
    let h = |n: &str| compiled.find_module("Lock").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
    let idx = |n: &str| program.signal_index(h(n)).unwrap();

    let fault_sig = idx("s2"); // s2 stuck-at-0 — the "saw 1,0" state can never be entered
    println!("── Sequential ATPG: s2 (state \"saw 1,0\") stuck-at-0 in the unlock FSM ──");

    // Detection function over an N-cycle unrolling: golden then faulted trajectory
    // in ONE manager, sharing btn variable `cyc` per cycle; OR the unlock-output
    // difference across all cycles.
    let seq_atpg = |depth: usize| -> (u32, SymbolicSimulator) {
        let mut s = SymbolicSimulator::new(&machine).unwrap();
        let init = |s: &mut SymbolicSimulator| {
            s.set_const(idx("clk"), true);
            s.set_const(idx("s0"), true);
            for r in ["s1", "s2", "s3"] {
                s.set_const(idx(r), false);
            }
        };
        // Golden trajectory.
        init(&mut s);
        let mut golden = Vec::with_capacity(depth);
        for cyc in 0..depth {
            s.set_var(idx("btn"), cyc as u32);
            s.tick();
            golden.push(s.get(idx("unlock")));
        }
        // Faulted trajectory in the same manager, same input variables.
        init(&mut s);
        s.set_force_const(fault_sig, false);
        let mut detect = 0u32; // FALSE
        for cyc in 0..depth {
            s.set_var(idx("btn"), cyc as u32);
            s.tick();
            let faulty = s.get(idx("unlock"));
            let diff = s.mgr.xor(golden[cyc], faulty);
            detect = s.mgr.or(detect, diff);
        }
        (detect, s)
    };

    // Depth sweep: undetectable in 1–2 cycles, detectable (as a sequence) in 3.
    let mut test_seq: Option<Vec<bool>> = None;
    for depth in 1..=3usize {
        let (d, s) = seq_atpg(depth);
        if s.mgr.is_false(d) {
            println!("  test length {depth}: UNDETECTABLE — no {depth}-cycle sequence excites+propagates the fault");
        } else {
            let sol = s.mgr.sat_one(d).unwrap();
            let seq: Vec<bool> = (0..depth).map(|c| sol.iter().find(|(v, _)| *v as usize == c).map(|(_, b)| *b).unwrap_or(false)).collect();
            println!("  test length {depth}: DETECTED — sequence btn = {:?}", seq.iter().map(|b| *b as u8).collect::<Vec<_>>());
            test_seq = Some(seq);
        }
    }

    // Concrete confirmation on the bit-parallel engine: lane 0 golden, lane 1 with
    // s2 stuck-at-0, driven by the symbolic test sequence. unlock must diverge.
    let seq = test_seq.expect("a 3-cycle test must have been found");
    let mut bp = BitParallelSimulator::new(&machine, 2).unwrap();
    for l in 0..2 {
        bp.set_signal(idx("clk"), l, true);
        bp.set_signal(idx("s0"), l, true); // one-hot initial state s0=1
        for r in ["s1", "s2", "s3"] {
            bp.set_signal(idx(r), l, false);
        }
    }
    bp.set_force(fault_sig, 1, false); // lane 1: s2 stuck-at-0
    let (mut g_unlock, mut f_unlock) = (false, false);
    for (cyc, &b) in seq.iter().enumerate() {
        bp.set_signal(idx("btn"), 0, b);
        bp.set_signal(idx("btn"), 1, b);
        bp.tick();
        let (g, f) = (bp.get_signal(idx("unlock"), 0), bp.get_signal(idx("unlock"), 1));
        g_unlock |= g;
        f_unlock |= f;
        println!("    cyc {}: btn={} → golden unlock={}, faulty unlock={}", cyc + 1, b as u8, g as u8, f as u8);
    }
    println!(
        "  concrete: golden {} / faulty {} → {}",
        if g_unlock { "unlocks" } else { "never unlocks" },
        if f_unlock { "unlocks" } else { "never unlocks" },
        if g_unlock && !f_unlock { "FAULT DETECTED (sequential test confirmed)" } else { "not detected" }
    );
    assert!(g_unlock && !f_unlock, "sequential test failed to distinguish faulty from golden");
}

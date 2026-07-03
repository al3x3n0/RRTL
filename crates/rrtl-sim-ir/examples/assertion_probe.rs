//! SVA-lite immediate assertions on the bit-parallel batch engine — the
//! "task-specific" instrumentation axis, moat-native and composing with fault
//! injection. An assertion is a boolean property that must hold every cycle in
//! every lane; a violation sets a *sticky per-lane flag* and records the first
//! offending cycle (the fault-sim detection pattern, §4g.15, generalized to an
//! arbitrary predicate). One bitwise pass per assertion per tick, zero per-cycle
//! readback — the batch stays a batch.
//!
//! Demonstration: a one-hot sequence-detector FSM (states s0..s3, exactly one
//! hot). We assert `onehot(s0,s1,s2,s3)`, then in HALF the lanes inject a
//! stuck-at-0 fault on s2 — so those lanes lose one-hotness the moment the FSM
//! would enter state 2. The assertion catches exactly the faulted lanes at
//! exactly that cycle; golden lanes never fire. Both instruments (assertion +
//! fault force) are sticky per-lane flags, so they cost the same and compose.
//!
//! Build: cargo run --release -p rrtl-sim-ir --example assertion_probe
use rrtl_sim_ir::bitparallel::{AssertExpr, BitParallelSimulator};
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
use rrtl_core::{compile, uint, Design};

fn main() {
    // One-hot unlock FSM: s0 idle → s1 (saw 1) → s2 (saw 10) → s3 (saw 101).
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

    let lanes = 200;
    let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
    let (s0, s1, s2, s3) = (idx("s0"), idx("s1"), idx("s2"), idx("s3"));
    // Initial one-hot state s0=1, drive the unlock sequence 1,0,1 (repeating).
    for l in 0..lanes {
        bp.set_signal(idx("clk"), l, true);
        bp.set_signal(s0, l, true);
    }
    // Odd lanes carry a stuck-at-0 fault on s2 (breaks one-hotness at state 2).
    for l in (1..lanes).step_by(2) {
        bp.set_force(s2, l, false);
    }
    let a_onehot = bp.add_assertion("state_onehot", AssertExpr::onehot(&[s0, s1, s2, s3]));
    // A second, always-true assertion as a control (must never fire).
    let a_valid = bp.add_assertion("s3_implies_not_s0", AssertExpr::implies(AssertExpr::sig(s3), AssertExpr::not(AssertExpr::sig(s0))));

    let seq = [true, false, true, true, false, true, false, false];
    let cycles = 24;
    // Independent per-lane recount of the one-hot violation to validate the engine.
    let mut ref_fired = vec![false; lanes];
    let mut ref_first = vec![u64::MAX; lanes];
    for cyc in 0..cycles {
        let b = seq[cyc as usize % seq.len()];
        for l in 0..lanes {
            bp.set_signal(idx("btn"), l, b);
        }
        bp.tick();
        for l in 0..lanes {
            let hot = [s0, s1, s2, s3].iter().filter(|&&s| bp.get_signal(s, l)).count();
            if hot != 1 && !ref_fired[l] {
                ref_fired[l] = true;
                ref_first[l] = cyc;
            }
        }
    }

    // Validate the assertion engine against the recount.
    let mut ok = true;
    for l in 0..lanes {
        if bp.assertion_fired(a_onehot, l) != ref_fired[l] || bp.assertion_first_cycle(a_onehot, l) != (ref_fired[l].then_some(ref_first[l])) {
            ok = false;
        }
    }
    println!("SVA-lite assertions on {lanes}-lane batch (one-hot FSM, odd lanes s2 stuck-at-0):");
    println!("  assertion engine vs independent recount: {}", if ok { "BIT-EXACT" } else { "MISMATCH" });
    assert!(ok, "assertion engine diverged from the recount");

    let failed = bp.assertion_fail_lanes(a_onehot);
    let golden_first = (0..lanes).step_by(2).filter(|&l| bp.assertion_fired(a_onehot, l)).count();
    let faulted_first: Vec<u64> = (1..lanes).step_by(2).filter_map(|l| bp.assertion_first_cycle(a_onehot, l)).collect();
    println!(
        "  `{}`: {failed}/{lanes} lanes violated — {} golden lanes, all {} faulted lanes",
        bp.assertion_name(a_onehot),
        golden_first,
        faulted_first.len()
    );
    println!(
        "    faulted lanes first fail at cycle {} (uniform — the tick the FSM would enter s2)",
        faulted_first.first().copied().unwrap_or(u64::MAX)
    );
    println!("  `{}` (control, always holds): {} lanes violated", bp.assertion_name(a_valid), bp.assertion_fail_lanes(a_valid));

    assert_eq!(failed, lanes / 2, "exactly the faulted (odd) lanes must violate one-hot");
    assert_eq!(bp.assertion_fail_lanes(a_valid), 0, "the control assertion must never fire");
    assert!(faulted_first.iter().all(|&c| c == faulted_first[0]), "faulted lanes fail at the same cycle");
    println!("  → assertions + fault injection: two sticky-flag reductions, composed, moat intact");
}

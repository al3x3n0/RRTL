//! Equivalence checking by BDD miter — proving two implementations compute the
//! same function, and catching one that doesn't.
//!
//! A miter runs both circuits over the SAME symbolic inputs and XORs their
//! outputs: the FALSE BDD proves equivalence for ALL inputs (exhaustive, not
//! sampled), and a satisfying assignment is a concrete counterexample. Because the
//! miter needs both circuits in one BDD manager, we place both implementations in
//! one module and miter their output cones.
//!
//! Two acts:
//!   1. Combinational — two ways to write majority-of-3 are proven equivalent, and
//!      a buggy third is refuted with a counterexample (confirmed concretely).
//!   2. Sequential — a one-hot unlock FSM and a binary-encoded one are proven
//!      OUTPUT-equivalent over a bounded unrolling (different state encodings, same
//!      behaviour) — the classic re-encoding equivalence check.
//!
//! Build: cargo run --release -p rrtl-sim-ir --example equivalence_check
use rrtl_sim_ir::symbolic::SymbolicSimulator;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
use rrtl_core::{compile, uint, Design};

fn main() {
    combinational_ec();
    sequential_ec();
}

// ── Act 1: combinational miter — prove an optimization, catch a bug ───────────
fn combinational_ec() {
    println!("── EC: majority-of-3, three implementations ──");
    let mut design = Design::new();
    {
        let mut d = design.module("Maj");
        let a = d.input("a", uint(1));
        let b = d.input("b", uint(1));
        let c = d.input("c", uint(1));
        // sum-of-products, an optimized form (equal), and a buggy form (≠).
        let y_sop = d.output("y_sop", uint(1));
        let y_opt = d.output("y_opt", uint(1));
        let y_bug = d.output("y_bug", uint(1));
        d.assign(y_sop, (a.value() & b.value()) | (a.value() & c.value()) | (b.value() & c.value()));
        d.assign(y_opt, (a.value() & b.value()) | (c.value() & (a.value() ^ b.value())));
        d.assign(y_bug, (a.value() & b.value()) | c.value());
    }
    let compiled = compile(&design).unwrap();
    let program = lower_to_packed_program(&compiled, "Maj").unwrap();
    let machine = lower_to_machine_program(&program);
    let h = |n: &str| compiled.find_module("Maj").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
    let idx = |n: &str| program.signal_index(h(n)).unwrap();

    let mut s = SymbolicSimulator::new(&machine).unwrap();
    s.set_var(idx("a"), 0);
    s.set_var(idx("b"), 1);
    s.set_var(idx("c"), 2);
    s.settle();
    let (sop, opt, bug) = (s.get(idx("y_sop")), s.get(idx("y_opt")), s.get(idx("y_bug")));

    let miter_opt = s.mgr.xor(sop, opt);
    println!(
        "  y_sop ≟ y_opt  (optimization): {}",
        if s.mgr.is_false(miter_opt) { "EQUIVALENT — miter is false for all inputs" } else { "DIFFER" }
    );
    assert!(s.mgr.is_false(miter_opt), "the two majority forms must be equivalent");

    let miter_bug = s.mgr.xor(sop, bug);
    let cex = s.mgr.sat_one(miter_bug).expect("buggy form must differ");
    let bit = |v: u32| cex.iter().find(|(x, _)| *x == v).map(|(_, b)| *b).unwrap_or(false);
    let (av, bv, cv) = (bit(0), bit(1), bit(2));
    println!("  y_sop ≟ y_bug  (buggy):        DIFFER — counterexample a={} b={} c={}", av as u8, bv as u8, cv as u8);

    // Confirm the counterexample concretely.
    let mut cc = rrtl_core::Simulator::new(&design, "Maj").unwrap();
    cc.set(h("a"), av as u128);
    cc.set(h("b"), bv as u128);
    cc.set(h("c"), cv as u128);
    cc.tick();
    let (gs, gb) = (cc.get(h("y_sop")) & 1, cc.get(h("y_bug")) & 1);
    println!("    concrete at counterexample: y_sop={gs}, y_bug={gb} → {}", if gs != gb { "CONFIRMED distinct" } else { "not distinct" });
    assert_ne!(gs, gb, "counterexample must distinguish the implementations");
}

// ── Act 2: sequential miter — two state encodings of the same FSM ─────────────
fn sequential_ec() {
    println!("── EC: unlock FSM, one-hot vs binary encoding — output-equivalent? ──");
    // Both FSMs in one module, sharing btn/clk. One-hot: s0..s3. Binary: b1,b0
    // (state = 2·b1+b0). unlock asserts in state 3 for both. If the two encodings
    // implement the same machine, unlock_oh == unlock_bin every cycle, for every
    // input sequence.
    let mut design = Design::new();
    {
        let mut d = design.module("SeqEq");
        let clk = d.input("clk", uint(1));
        let btn = d.input("btn", uint(1));
        // one-hot
        let s0 = d.reg("s0", uint(1));
        let s1 = d.reg("s1", uint(1));
        let s2 = d.reg("s2", uint(1));
        let s3 = d.reg("s3", uint(1));
        // binary
        let b1 = d.reg("b1", uint(1));
        let b0 = d.reg("b0", uint(1));
        for r in [s0, s1, s2, s3, b1, b0] {
            d.clock(r, clk);
        }
        d.next(s0, (s0.value() & !btn.value()) | (s2.value() & !btn.value()));
        d.next(s1, (s0.value() & btn.value()) | (s1.value() & btn.value()));
        d.next(s2, s1.value() & !btn.value());
        d.next(s3, (s2.value() & btn.value()) | s3.value());
        // binary next-state (derived from the same transition table):
        //   b0' = btn | (b1 & b0);  b1' = (!b1 & b0 & !btn) | (b1 & btn) | (b1 & b0)
        d.next(b0, btn.value() | (b1.value() & b0.value()));
        d.next(b1, (!b1.value() & b0.value() & !btn.value()) | (b1.value() & btn.value()) | (b1.value() & b0.value()));
        let unlock_oh = d.output("unlock_oh", uint(1));
        let unlock_bin = d.output("unlock_bin", uint(1));
        d.assign(unlock_oh, s3.value());
        d.assign(unlock_bin, b1.value() & b0.value());
    }
    let compiled = compile(&design).unwrap();
    let program = lower_to_packed_program(&compiled, "SeqEq").unwrap();
    let machine = lower_to_machine_program(&program);
    let h = |n: &str| compiled.find_module("SeqEq").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
    let idx = |n: &str| program.signal_index(h(n)).unwrap();

    // Bounded sequential equivalence: over N cycles with a fresh btn variable each
    // cycle, OR the per-cycle output difference. False ⇒ equivalent up to depth N.
    let miter = |depth: usize| -> (u32, SymbolicSimulator) {
        let mut s = SymbolicSimulator::new(&machine).unwrap();
        s.set_const(idx("clk"), true);
        s.set_const(idx("s0"), true); // one-hot idle
        for r in ["s1", "s2", "s3", "b1", "b0"] {
            s.set_const(idx(r), false); // binary state 0 = idle
        }
        let mut diff = 0u32;
        for cyc in 0..depth {
            s.set_var(idx("btn"), cyc as u32);
            s.tick();
            let x = s.mgr.xor(s.get(idx("unlock_oh")), s.get(idx("unlock_bin")));
            diff = s.mgr.or(diff, x);
        }
        (diff, s)
    };

    for depth in [4usize, 8, 16] {
        let (d, s) = miter(depth);
        if s.mgr.is_false(d) {
            println!("  depth {depth}: EQUIVALENT — one-hot and binary agree on unlock for every {depth}-cycle input");
        } else {
            let cex = s.mgr.sat_one(d).unwrap();
            let seq: Vec<u8> = (0..depth).map(|c| cex.iter().find(|(v, _)| *v as usize == c).map(|(_, b)| *b as u8).unwrap_or(0)).collect();
            println!("  depth {depth}: DIFFER — distinguishing input sequence btn = {seq:?}");
        }
    }
    let (d16, s16) = miter(16);
    assert!(s16.mgr.is_false(d16), "the two encodings must be output-equivalent");
}

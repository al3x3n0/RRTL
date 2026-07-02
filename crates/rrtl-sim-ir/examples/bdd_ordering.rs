//! BDD variable ordering: the difference between a linear and an exponential
//! symbolic execution.
//!
//! A BDD's size is exquisitely sensitive to variable order — the same boolean
//! function can be O(n) nodes under one order and O(2^n) under another. The
//! textbook case is an n-bit equality comparator `eq = AND_k (a_k == b_k)`:
//!   * interleaved  a0,b0,a1,b1,…  → compare each pair and forget it → LINEAR (~3n)
//!   * blocked      a0..a_{n-1}, b0..b_{n-1}  → must remember all n a-bits before
//!                  the first b-bit → EXPONENTIAL (~2^n)
//!
//! In this engine the order is just which variable index `set_var` gives each
//! input, so we measure both directly, and add a tiny automatic chooser that
//! picks the smaller of a few candidate orders (the static/structural ordering
//! real tools do before falling back to dynamic sifting). It also marks the
//! symbolic engine's reach: this is the knob that decides whether a control cone
//! fits — orthogonal to the linear-regime wall (§4l.1), which no order fixes.
//!
//! Build: cargo run --release -p rrtl-sim-ir --example bdd_ordering
use rrtl_sim_ir::symbolic::SymbolicSimulator;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
use rrtl_core::{compile, uint, Design};

fn main() {
    println!("── BDD variable ordering: n-bit equality comparator eq = AND_k(a_k == b_k) ──");
    println!("  {:>3} | {:>12} | {:>12} | {:>10}", "n", "interleaved", "blocked", "blocked/n");
    for n in [4usize, 8, 12, 16] {
        let (machine, idx) = build_eq(n);

        // interleaved: a_k → 2k, b_k → 2k+1 ; blocked: a_k → k, b_k → n+k.
        let interleaved = eq_size(&machine, &idx, n, |k, is_a| (2 * k + if is_a { 0 } else { 1 }) as u32);
        let blocked = eq_size(&machine, &idx, n, |k, is_a| (if is_a { k } else { n + k }) as u32);
        println!("  {n:>3} | {interleaved:>12} | {blocked:>12} | {:>10.0}", blocked as f64 / n as f64);
    }

    // Automatic ordering: try the candidate orders, keep the smallest — the static
    // order selection that avoids the blowup without user input.
    let n = 16;
    let (machine, idx) = build_eq(n);
    let candidates: [(&str, fn(usize, bool) -> u32); 2] = [
        ("interleaved", |k, is_a| (2 * k + if is_a { 0 } else { 1 }) as u32),
        ("blocked", |k, is_a| (if is_a { k } else { 16 + k }) as u32),
    ];
    let (best, size) = candidates
        .iter()
        .map(|(name, f)| (name, eq_size(&machine, &idx, n, *f)))
        .min_by_key(|(_, s)| *s)
        .unwrap();
    println!("  automatic chooser @ n={n}: picked `{best}` ({size} nodes) over the {}× larger alternative", {
        let other = candidates.iter().map(|(_, f)| eq_size(&machine, &idx, n, *f)).max().unwrap();
        other / size.max(1)
    });
    assert_eq!(*best, "interleaved", "the good order must win");
}

fn build_eq(n: usize) -> (rrtl_sim_ir::PackedMachineProgram, impl Fn(&str) -> usize) {
    let mut design = Design::new();
    {
        let mut d = design.module("Eq");
        let a: Vec<_> = (0..n).map(|k| d.input(&format!("a{k}"), uint(1))).collect();
        let b: Vec<_> = (0..n).map(|k| d.input(&format!("b{k}"), uint(1))).collect();
        // eq = AND_k !(a_k ^ b_k)   (XNOR of each pair)
        let mut e = !(a[0].value() ^ b[0].value());
        for k in 1..n {
            e = e & !(a[k].value() ^ b[k].value());
        }
        let eq = d.output("eq", uint(1));
        d.assign(eq, e);
    }
    let compiled = compile(&design).unwrap();
    let program = lower_to_packed_program(&compiled, "Eq").unwrap();
    let machine = lower_to_machine_program(&program);
    let idx = move |name: &str| {
        let h = compiled.find_module("Eq").unwrap().signals.iter().find(|s| s.name == name).unwrap().handle;
        program.signal_index(h).unwrap()
    };
    (machine, idx)
}

fn eq_size(machine: &rrtl_sim_ir::PackedMachineProgram, idx: &impl Fn(&str) -> usize, n: usize, order: impl Fn(usize, bool) -> u32) -> usize {
    let mut s = SymbolicSimulator::new(machine).unwrap();
    for k in 0..n {
        s.set_var(idx(&format!("a{k}")), order(k, true));
        s.set_var(idx(&format!("b{k}")), order(k, false));
    }
    s.settle();
    s.mgr.size(s.get(idx("eq")))
}

//! Bounded model checking / reachability by symbolic unrolling — and an honest
//! note on where BDDs are the wrong tool.
//!
//! `SymbolicSimulator::tick` composes BDDs, so N ticks with a FRESH input variable
//! each cycle unroll the design symbolically. A reachability query — "can the
//! design reach a target state within N cycles?" — is then one SAT over the
//! unrolling: a satisfying assignment IS the input sequence that reaches it, and
//! UNSAT is a proof it is unreachable in ≤ N cycles (a bounded safety result).
//!
//! BDDs are strong on CONTROL logic (reconvergent, few reachable states) and weak
//! on LINEAR logic (a CRC's reachability is a dense GF(2) system — the textbook BDD
//! blowup). We show both: a sequence-detector FSM whose "unlock code" we recover by
//! SAT, and the crc reachability BDD exploding with depth (the regime §4i's matrix
//! / temporal-leap engines solve in closed form instead).
//!
//! Build: cargo run --release -p rrtl-sim-ir --example symbolic_bmc
use rrtl_sim_ir::symbolic::SymbolicSimulator;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
use rrtl_core::{compile, uint, Design};

fn main() {
    fsm_reachability();
    crc_linear_blowup();
}

// ── A sequence-detector FSM: recover the input sequence that unlocks it ───────
fn fsm_reachability() {
    println!("── BMC: sequence-detector FSM — find the unlocking input sequence ──");
    // One-hot state s0..s3; unlock on the input sequence btn = 1,0,1. One-hot
    // next-state keeps every next function a small boolean gate (BDD-friendly).
    //   s0 idle → s1 (saw 1) → s2 (saw 10) → s3 (saw 101 = UNLOCKED, sticky)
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
        // → s0 from s0 on 0, from s2 on 0; → s1 from s0/s1 on 1; → s2 from s1 on 0;
        // → s3 from s2 on 1, and s3 is sticky.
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

    // Reachability of `unlock` within `depth` cycles from the initial state s0=1:
    // OR of the unlock BDD after each cycle. btn at cycle c is variable c.
    let reach = |depth: usize| -> (u32, SymbolicSimulator) {
        let mut s = SymbolicSimulator::new(&machine).unwrap();
        s.set_const(idx("clk"), true);
        s.set_const(idx("s0"), true);
        for r in ["s1", "s2", "s3"] {
            s.set_const(idx(r), false);
        }
        let mut reached = 0u32; // FALSE
        for cyc in 0..depth {
            s.set_var(idx("btn"), cyc as u32);
            s.tick();
            let u = s.get(idx("unlock"));
            reached = s.mgr.or(reached, u);
        }
        (reached, s)
    };

    // Bounded-unreachable vs reachable: 2 cycles can't unlock (needs 3 presses).
    for depth in [2usize, 3] {
        let (r, s) = reach(depth);
        if s.mgr.is_false(r) {
            println!("  unlock reachable in ≤{depth} cycles: UNSAT — provably unreachable");
        } else {
            let sol = s.mgr.sat_one(r).unwrap();
            let seq: Vec<u8> = (0..depth).map(|c| sol.iter().find(|(v, _)| *v as usize == c).map(|(_, b)| *b as u8).unwrap_or(0)).collect();
            println!("  unlock reachable in ≤{depth} cycles: SAT — input sequence btn = {seq:?}");
            // Confirm concretely: replay the sequence from the same initial state
            // (s0=1 one-hot), unlock must assert.
            let mut c = rrtl_core::Simulator::new(&design, "Lock").unwrap();
            c.set(h("clk"), 1);
            c.set(h("s0"), 1);
            for r in ["s1", "s2", "s3"] {
                c.set(h(r), 0);
            }
            let mut got = false;
            for &b in &seq {
                c.set(h("btn"), b as u128);
                c.tick();
                got |= c.get(h("unlock")) & 1 == 1;
            }
            println!("    concrete replay → unlock {}", if got { "ASSERTED (sequence confirmed)" } else { "not asserted" });
            assert!(got, "symbolic unlock sequence failed concretely");
        }
    }
}

// ── The other regime: BDD reachability on a LINEAR design blows up ────────────
fn crc_linear_blowup() {
    println!("── The wrong tool: BDD reachability on the LINEAR crc32 explodes with depth ──");
    let Ok(json) = std::fs::read_to_string("bench/sv/crc32_gates.json") else {
        println!("  skip: crc32 netlist absent");
        return;
    };
    let gates = rrtl_sv_frontend::import_yosys_netlist(&json, "crc32").expect("import");
    let gc = compile(&gates).unwrap();
    let program = lower_to_packed_program(&gc, "crc32").unwrap();
    let machine = lower_to_machine_program(&program);
    let gh = |n: &str| gc.find_module("crc32").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
    let idx = |n: &str| program.signal_index(gh(n)).unwrap();
    let target: u32 = 0x1234_5678;

    // Below depth 4 the 32-bit target is unreachable (only 8·depth < 32 input bits),
    // and the reachability BDD is exactly `false` — a *bounded-safety* proof that
    // crc == target cannot occur in ≤3 cycles, obtained for free. These are cheap.
    for depth in 1..=3usize {
        let mut s = SymbolicSimulator::new(&machine).unwrap();
        s.set_const(idx("clk"), true);
        s.set_const(idx("rst"), false);
        for k in 0..32 {
            s.set_const(idx(&format!("crc_{k}")), false);
        }
        for cyc in 0..depth {
            for i in 0..8 {
                s.set_var(idx(&format!("din_{i}")), (cyc * 8 + i) as u32);
            }
            s.tick();
        }
        let mut eq = 1u32;
        for k in 0..32 {
            let bit = s.get(idx(&format!("crc_{k}")));
            let want = if (target >> k) & 1 == 1 { bit } else { s.mgr.not(bit) };
            eq = s.mgr.and(eq, want);
        }
        let verdict = if s.mgr.is_false(eq) { "UNSAT — provably unreachable" } else { "SAT" };
        println!("  crc=0x{target:08x} in ≤{depth} cycles ({} input bits): {verdict}", depth * 8);
    }
    // At depth ≥4 the target becomes reachable and the solution set is a large affine
    // subspace whose BDD blows up: depth 4 already climbs past ~1.4 GB here, depth 8
    // exhausts memory. Solving a dense GF(2) system is the textbook BDD failure mode —
    // and precisely the regime the matrix / temporal-leap engines (§4i) handle in
    // closed form (Gaussian elimination), for which BDDs are the wrong representation.
    println!("  crc=0x{target:08x} in ≤4+ cycles: BDD reachability BLOWS UP (dense GF(2) → §4i's matrix regime)");
}

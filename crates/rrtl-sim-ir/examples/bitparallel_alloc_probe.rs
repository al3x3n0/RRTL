//! Quantify the per-cycle allocation the bit-parallel engine used to do.
//!
//! `settle()` ran twice per `tick()` and each call DEEP-CLONED the async-reset and
//! comb packet streams; `tick()` also cloned `tick_next`. So every simulated cycle
//! deep-copied `2·(async+comb) + tick_next` packets (and all their instrs) onto the
//! heap, then freed them — pure overhead that scales with design size. Wrapping the
//! machine in an `Arc` turned each of those clones into a refcount bump. This probe
//! reports the packet/instr volume that WAS copied per tick (now eliminated), which
//! is the structural size of the win — measurable without a stopwatch (this machine
//! is thermally throttled).
//!
//! Build: cargo run --release -p rrtl-sim-ir --example bitparallel_alloc_probe
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedMachineProgram};

fn main() {
    for (name, path, top) in [
        ("crc32", "bench/sv/crc32_gates.json", "crc32"),
        ("picorv32", "bench/sv/picorv32_gates.json", "picorv32"),
    ] {
        let Ok(json) = std::fs::read_to_string(path) else {
            println!("{name}: skip ({path} absent)");
            continue;
        };
        let gates = rrtl_sv_frontend::import_yosys_netlist(&json, top).expect("import");
        let gc = rrtl_core::compile(&gates).unwrap();
        let program = lower_to_packed_program(&gc, top).unwrap();
        let machine = lower_to_machine_program(&program);
        report(name, &machine);
    }
}

fn report(name: &str, m: &PackedMachineProgram) {
    let count = |b: &rrtl_sim_ir::PackedBlock| -> (usize, usize) {
        (b.packets.len(), b.packets.iter().map(|p| p.instrs.len()).sum())
    };
    let (ap, ai) = count(&m.streams.async_reset_comb);
    let (cp, ci) = count(&m.streams.comb);
    let (tp, ti) = count(&m.streams.tick_next);
    // Per tick: settle() runs twice (each clones async+comb); tick() clones tick_next.
    let pkts = 2 * (ap + cp) + tp;
    let instrs = 2 * (ai + ci) + ti;
    // Rough heap bytes: PackedMachineInstr is ~24–40 B; use 32 B/instr + 48 B/packet.
    let bytes = instrs * 32 + pkts * 48;
    println!(
        "{name}: per-tick deep-clone was {pkts} packets / {instrs} instrs (~{} KiB) — now an Arc refcount bump",
        bytes / 1024
    );
}

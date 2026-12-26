//! Shared input and independent reference for the behavioral CRC benchmarks.
use rrtl_sim_ir::{cone_of_influence, lower_to_packed_program, slice_present, PackedProgram};

pub fn program() -> PackedProgram {
    let source = include_str!("../../../../bench/sv/crc32.sv");
    let design = rrtl_sv_frontend::import_sv(source, Some("crc32"))
        .unwrap()
        .design;
    let compiled = rrtl_core::compile(&design).unwrap();
    let program = lower_to_packed_program(&compiled, "crc32").unwrap();
    // Observe the public CRC output. The intermediate 'c' is an internal
    // blocking variable whose retained value never feeds another cycle.
    let crc = program
        .signal_index(design.find_signal("crc32", "crc").unwrap())
        .unwrap();
    let (signals, memories) = cone_of_influence(&program, &[crc], &[]);
    slice_present(&program, &signals, &memories)
        .unwrap()
        .program
}

pub fn index(program: &PackedProgram, name: &str) -> usize {
    program
        .signals
        .iter()
        .position(|s| s.name.rsplit('.').next() == Some(name))
        .unwrap_or_else(|| panic!("missing CRC signal {name}"))
}

pub fn step(mut state: u32, byte: u8) -> u32 {
    for bit in 0..8 {
        let feedback = (state >> 31) ^ ((u32::from(byte) >> bit) & 1);
        state = (state << 1) ^ (feedback * 0x04c1_1db7);
    }
    state
}

//! Shared checks and observation rules for the scalar JIT and AOT backends.
use crate::{PackedEffect, PackedInstrKind, PackedMachineProgram, PackedSignalKind};
use rrtl_ir::{Diagnostic, ErrorReport};
use std::collections::HashMap;

pub(super) fn clock_bits(
    machine: &PackedMachineProgram,
) -> Result<HashMap<usize, u32>, ErrorReport> {
    let program = &machine.source;
    let mut ids: Vec<_> = program
        .reg_clocks
        .values()
        .chain(program.mem_clocks.values())
        .copied()
        .collect();
    ids.sort_unstable();
    ids.dedup();
    if ids.len() > u64::BITS as usize {
        return Err(ErrorReport::new(vec![Diagnostic::new(
            "E_SIM_IR_CLOCKS",
            format!("native clock mask supports 64 clocks, found {}", ids.len()),
        )]));
    }
    Ok(ids
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c, i as u32))
        .collect())
}

/// Single-driver outputs that can be copied directly at commit. A child
/// input may itself be combinational and must not be treated as stable.
pub(super) fn trivial_output_aliases(machine: &PackedMachineProgram) -> Vec<(usize, usize)> {
    let signals = &machine.source.signals;
    let mut drivers = HashMap::new();
    for block in [&machine.streams.async_reset_comb, &machine.streams.comb] {
        // A slot-allocated program can redefine a value ID in later packets.
        // Inspect the reaching definition at each store.
        let mut copies = HashMap::new();
        for packet in &block.packets {
            for instr in &packet.instrs {
                if let PackedInstrKind::Signal(src) = instr.kind {
                    copies.insert(instr.dst.0, src);
                } else {
                    copies.remove(&instr.dst.0);
                }
            }
            for effect in &packet.effects {
                let PackedEffect::StoreSignal { dst, value } = effect else {
                    continue;
                };
                if signals[*dst].kind != PackedSignalKind::Output {
                    continue;
                }
                let alias = copies.get(&value.0).copied().filter(|&src| {
                    let signal = &signals[src];
                    signal.kind == PackedSignalKind::Reg
                        || (signal.kind == PackedSignalKind::Input && signal.source.is_some())
                });
                drivers
                    .entry(*dst)
                    .and_modify(|src| *src = None)
                    .or_insert(alias);
            }
        }
    }
    let mut aliases: Vec<_> = drivers
        .into_iter()
        .filter_map(|(dst, src)| Some((dst, src?)))
        .collect();
    aliases.sort_unstable();
    aliases
}

pub(super) fn post_tick_settle_mask(machine: &PackedMachineProgram) -> Vec<bool> {
    let mut mask = vec![false; machine.source.signals.len()];
    for block in [&machine.streams.async_reset_comb, &machine.streams.comb] {
        for packet in &block.packets {
            for effect in &packet.effects {
                match effect {
                    PackedEffect::StoreSignal { dst, .. }
                    | PackedEffect::CaptureReg { dst, .. } => {
                        mask[*dst] = true;
                    }
                    PackedEffect::MemoryWrite { .. } => {}
                }
            }
        }
    }
    for (dst, _) in trivial_output_aliases(machine) {
        mask[dst] = false;
    }
    mask
}

/// Build in an isolated directory. A second simulator may compile the same
/// source while the first one still has its shared library mapped.
#[cfg(feature = "aot")]
pub(super) fn compile_c(
    source: &str,
    extra: &[String],
) -> Result<libloading::Library, ErrorReport> {
    let error = |message| ErrorReport::new(vec![Diagnostic::new("E_AOT", message)]);
    let dir = tempfile::Builder::new()
        .prefix("rrtl-aot-")
        .tempdir()
        .map_err(|e| error(format!("create build directory: {e}")))?;
    let c = dir.path().join("model.c");
    let lib = dir.path().join(if cfg!(target_os = "macos") {
        "model.dylib"
    } else {
        "model.so"
    });
    std::fs::write(&c, source).map_err(|e| error(format!("write C: {e}")))?;
    let cc = std::env::var("CC").unwrap_or_else(|_| "clang".into());
    let output = std::process::Command::new(&cc)
        .arg("-O3")
        .args(extra)
        .args(["-shared", "-fPIC", "-o"])
        .arg(&lib)
        .arg(&c)
        .output()
        .map_err(|e| error(format!("spawn {cc}: {e}")))?;
    if !output.status.success() {
        return Err(error(format!(
            "{cc} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    // Unix keeps the mapped image alive after the directory is unlinked.
    unsafe { libloading::Library::new(&lib) }.map_err(|e| error(format!("dlopen: {e}")))
}

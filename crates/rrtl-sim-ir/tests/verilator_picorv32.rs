//! Compare the core's externally visible transactions with the independent Verilog model.
#![cfg(any(feature = "jit", feature = "aot"))]

use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program};
use std::path::Path;
use std::process::Command;

const CYCLES: usize = 1000;
// Byte, halfword and word accesses, sign extension, arithmetic shift and a backward branch.
const PROGRAM: &str = "
    li x1, 512
    li x2, -126
    sb x2, 1(x1)
    lb x3, 1(x1)
    lbu x4, 1(x1)
    li x5, -12655
    sh x5, 2(x1)
    lh x6, 2(x1)
    lhu x7, 2(x1)
    lw x8, 0(x1)
    srai x8, x8, 24
    add x9, x3, x4
    add x9, x9, x6
    add x9, x9, x7
    add x9, x9, x8
    li x10, -5
loop:
    add x9, x9, x10
    addi x10, x10, 1
    blt x10, x0, loop
    sw x9, 4(x1)
spin:
    j spin
";

// Input and output columns in bench/sv/picorv32_tb.cpp, sampled after the rising edge.
const NAMES: [&str; 14] = [
    "resetn",
    "mem_ready",
    "mem_rdata",
    "trap",
    "mem_valid",
    "mem_instr",
    "mem_addr",
    "mem_wstrb",
    "mem_wdata",
    "mem_la_read",
    "mem_la_write",
    "mem_la_addr",
    "mem_la_wstrb",
    "mem_la_wdata",
];

fn run(command: &mut Command) {
    let output = command
        .output()
        .expect("run Verilator or its compiled model");
    assert!(
        output.status.success(),
        "{command:?}\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn byte_mask(strobes: u64) -> u64 {
    (0..4)
        .filter(|b| strobes & (1 << b) != 0)
        .map(|b| 0xff << (8 * b))
        .sum()
}

fn check_trace(trace: &[[u64; 14]], latency: usize) {
    assert_eq!(trace.len(), CYCLES);
    let mut stores = Vec::new();
    let mut wait = 0;
    for pair in trace.windows(2) {
        let (bus, response) = (&pair[0], &pair[1]);
        if bus[4] == 0 || bus[1] != 0 {
            assert_eq!(response[1], 0);
            wait = 0;
        } else if response[1] == 0 {
            wait += 1;
        } else {
            assert_eq!(wait, latency);
            wait = 0;
            if bus[7] != 0 {
                stores.push((bus[6], bus[7], bus[8] & byte_mask(bus[7])));
            }
        }
    }
    // Final sum = (-126 + 130) + (-12655 + 52881) - 50 - (5+4+3+2+1).
    assert_eq!(
        stores,
        [(512, 2, 0x8200), (512, 12, 0xce91_0000), (516, 15, 40165)]
    );
}

#[test]
#[ignore = "requires Verilator, make and a C++ compiler"]
fn picorv32_matches_verilator_with_stalls_and_partial_stores() {
    let dir = tempfile::tempdir().unwrap();
    let bench = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/sv");
    let source = bench.join("picorv32.v");
    run(Command::new("verilator")
        .current_dir(dir.path())
        .args([
            "--cc",
            "--exe",
            "--build",
            "-j",
            "1",
            "--top-module",
            "picorv32",
            "--x-assign",
            "0",
            "--x-initial",
            "0",
            "-Wno-fatal",
            "-Wno-WIDTH",
            "-Wno-UNOPTFLAT",
            "-Wno-CASEINCOMPLETE",
            "-Wno-UNUSED",
            "-Wno-PINMISSING",
        ])
        .arg(&source)
        .arg(bench.join("picorv32_tb.cpp")));

    let words = rrtl_riscv_asm::assemble(PROGRAM).unwrap();
    let hex: String = words.iter().map(|w| format!("{w:08x}\n")).collect();
    std::fs::write(dir.path().join("prog.hex"), hex).unwrap();
    let sv = std::fs::read_to_string(source).unwrap();
    let imported = rrtl_sv_frontend::import_sv(&sv, Some("picorv32")).unwrap();
    let compiled = rrtl_core::compile(&imported.design).unwrap();
    let packed = lower_to_packed_program(&compiled, "picorv32").unwrap();
    let top = compiled.find_module("picorv32").unwrap();
    let port = |name: &str| {
        let signal = top.signals.iter().find(|s| s.name == name).unwrap();
        packed.signal_index(signal.handle).unwrap()
    };
    let clk = port("clk");
    let ports = NAMES.map(port);
    let machine = lower_to_machine_program(&packed);

    for latency in [0, 1, 3] {
        run(Command::new(dir.path().join("obj_dir/Vpicorv32"))
            .current_dir(dir.path())
            .env("MEM_LAT", latency.to_string())
            .arg(CYCLES.to_string())
            .args(["prog.hex", "bus.txt"]));
        let trace: Vec<[u64; 14]> = std::fs::read_to_string(dir.path().join("bus.txt"))
            .unwrap()
            .lines()
            .map(|line| {
                line.split_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            })
            .collect();
        check_trace(&trace, latency);

        macro_rules! replay {
            ($name:literal, $sim:expr) => {{
                let mut sim = $sim.unwrap();
                sim.set_signal(clk, 1);
                for (cycle, bus) in trace.iter().enumerate() {
                    for i in 0..3 {
                        sim.set_signal(ports[i], bus[i]);
                    }
                    sim.tick();
                    for i in 3..ports.len() {
                        // Only compare defined payload, including exactly the enabled bytes.
                        let mask = match i {
                            5..=8 if bus[4] == 0 => 0,
                            8 => byte_mask(bus[7]),
                            11 if bus[9] | bus[10] == 0 => 0,
                            12..=13 if bus[10] == 0 => 0,
                            13 => byte_mask(bus[12]),
                            _ => u64::MAX,
                        };
                        assert_eq!(
                            sim.get_signal(ports[i]) & mask,
                            bus[i] & mask,
                            "{} latency={latency} cycle={cycle} {}",
                            $name,
                            NAMES[i]
                        );
                    }
                }
            }};
        }
        #[cfg(feature = "jit")]
        {
            use rrtl_sim_ir::jit::JitSimulator;
            replay!("JIT", JitSimulator::compile(&machine));
            replay!("activity JIT", JitSimulator::compile_activity(&machine));
        }
        #[cfg(feature = "aot")]
        replay!("AOT", rrtl_sim_ir::aot::AotSimulator::compile(&machine));
    }
}

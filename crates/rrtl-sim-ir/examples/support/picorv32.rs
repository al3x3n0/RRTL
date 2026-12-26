//! Shared fetch-only workload for the JIT, activity probe and AOT examples.
use super::Simulator;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedMachineProgram};
use std::time::Instant;

pub struct Bench {
    pub machine: PackedMachineProgram,
    pub cycles: usize,
    pub latency: u64,
    clk: usize,
    resetn: usize,
    mem_ready: usize,
    mem_rdata: usize,
    mem_valid: usize,
    mem_addr: usize,
    mem_wstrb: usize,
    mem_instr: usize,
    trap: usize,
}

impl Bench {
    pub fn new(default_cycles: usize) -> Self {
        let cycles = std::env::args()
            .nth(1)
            .map_or(default_cycles, |s| s.parse().expect("cycle count"));
        assert!(cycles > 0, "expected positive cycle count");
        let latency = std::env::var("MEM_LAT").map_or(0, |s| s.parse().expect("MEM_LAT"));
        let src = include_str!("../../../../bench/sv/picorv32.v");
        let imported = rrtl_sv_frontend::import_sv(src, Some("picorv32")).expect("import picorv32");
        let compiled = rrtl_core::compile(&imported.design).expect("compile");
        let program = lower_to_packed_program(&compiled, "picorv32").expect("lower packed");
        let top = compiled.find_module("picorv32").unwrap();
        let port = |name: &str| {
            let signal = top.signals.iter().find(|s| s.name == name).unwrap();
            program.signal_index(signal.handle).unwrap()
        };
        Self {
            machine: lower_to_machine_program(&program),
            cycles,
            latency,
            clk: port("clk"),
            resetn: port("resetn"),
            mem_ready: port("mem_ready"),
            mem_rdata: port("mem_rdata"),
            mem_valid: port("mem_valid"),
            mem_addr: port("mem_addr"),
            mem_wstrb: port("mem_wstrb"),
            mem_instr: port("mem_instr"),
            trap: port("trap"),
        }
    }

    /// Return the rate in Mcycles/s and the number of completed memory reads.
    pub fn drive(
        &self,
        sim: &mut Simulator,
        mut observe: impl FnMut(&mut Simulator, usize),
    ) -> (f64, u64) {
        // Verilator reads the same six words. Two initializers precede a four-instruction loop.
        let program: Vec<_> = include_str!("../../../../bench/sv/picorv32_prog.hex")
            .lines()
            .map(|line| u32::from_str_radix(line, 16).expect("program hex"))
            .collect();
        let mut prev_ready = false;
        let mut wait = 0;
        let mut fetches = 0;
        let mut pc = 0;
        let start = Instant::now();
        for c in 0..self.cycles {
            let request = sim.get_signal(self.mem_valid) != 0 && !prev_ready;
            let ready = request && wait == self.latency;
            wait = if request && !ready { wait + 1 } else { 0 };
            let mut rdata = 0;
            if ready {
                assert_eq!(
                    sim.get_signal(self.mem_addr),
                    pc as u64 * 4,
                    "fetch at cycle {c}"
                );
                assert_eq!(sim.get_signal(self.mem_instr), 1, "data read at cycle {c}");
                assert_eq!(sim.get_signal(self.mem_wstrb), 0, "write at cycle {c}");
                rdata = program[pc] as u64;
                pc = if pc + 1 == program.len() { 2 } else { pc + 1 };
                fetches += 1;
            }
            prev_ready = ready;
            sim.set_signal(self.clk, 1);
            sim.set_signal(self.resetn, (c >= 4) as u64);
            sim.set_signal(self.mem_ready, ready as u64);
            sim.set_signal(self.mem_rdata, rdata);
            sim.tick();
            assert_eq!(sim.get_signal(self.trap), 0, "trap at cycle {c}");
            observe(sim, c);
        }
        let dt = start.elapsed().as_secs_f64();
        (self.cycles as f64 / dt / 1e6, fetches)
    }
}

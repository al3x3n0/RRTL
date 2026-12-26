//! Validates the design-as-data interpreter GPU kernel against the CPU SIMD
//! engine, and times it. Crucially runs designs the straight-line codegen
//! cannot compile (its WGSL blows up super-linearly).
//!
//! Usage: cargo run --release -p rrtl-gpu-sim --example gpu_interp_check -- [W D lanes steps]

use std::time::Instant;

use rrtl_core::{compile, lit_u, uint, Design, Signal};
use rrtl_gpu_sim::interp::{InterpGpuSimulator, InterpProgram};
use rrtl_sim_ir::{lower_to_packed_program, SimdCpuSimulator};

fn build_wide(width: usize, depth: usize) -> Design {
    let mut design = Design::new();
    let mut m = design.module("Wide");
    let clk = m.input("clk", uint(1));
    let din = m.input("din", uint(32));
    for lane in 0..width {
        let acc = m.reg(format!("acc{lane}"), uint(32));
        m.clock(acc, clk);
        let mut prev = acc;
        for stage in 0..depth {
            let w = m.wire(format!("w{lane}_{stage}"), uint(32));
            m.assign(w, prev * lit_u(0x9e37_79b9, 32) + din);
            prev = w;
        }
        m.next(acc, prev + acc);
        let o = m.output(format!("o{lane}"), uint(32));
        m.assign(o, acc);
    }
    design
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let p = |i: usize, d: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
    let (width, depth, lanes, steps) = (p(1, 8), p(2, 4), p(3, 1024), p(4, 64));
    assert!(width > 0 && lanes > 0 && steps > 0);
    let wg = u32::try_from(p(5, 64)).expect("workgroup size exceeds u32");
    println!("Wide width={width} depth={depth} lanes={lanes} steps={steps} wg={wg}");

    let design = build_wide(width, depth);
    let compiled = compile(&design).unwrap();
    let program = lower_to_packed_program(&compiled, "Wide").unwrap();
    let sig = |name: &str| -> Signal {
        compiled
            .find_module("Wide")
            .and_then(|m| m.signals.iter().find(|s| s.name == name))
            .map(|s| s.handle)
            .unwrap()
    };
    let off = |s: Signal| {
        program.signals[program.signal_index(s).unwrap()]
            .layout
            .offset
    };
    let (din, clk) = (sig("din"), sig("clk"));

    let din_u32: Vec<u32> = (0..lanes as u32).map(|l| l.wrapping_mul(2_654_435_761)).collect();
    let din_u128: Vec<u128> = din_u32.iter().map(|&v| v as u128).collect();

    eprintln!("encoding ...");
    let encoded = InterpProgram::encode_design(&program).unwrap();
    let words: usize = encoded.blocks.iter().map(|b| b.len()).sum();
    println!("encoded code: {} bytes ({} signals)", words * 4, program.signals.len());

    eprintln!("GPU construct ...");
    let gpu = InterpGpuSimulator::new_with_workgroup(&encoded, lanes, wg).unwrap();
    gpu.set_signal(off(clk), &vec![1u32; lanes]);
    gpu.set_signal(off(din), &din_u32);
    eprintln!("GPU tick_many ...");
    let t = Instant::now();
    gpu.tick_many(steps);
    gpu.synchronize();
    let gpu_secs = t.elapsed().as_secs_f64();
    eprintln!("GPU done");

    let mut cpu = SimdCpuSimulator::new(program.clone(), lanes).unwrap();
    cpu.set_signal(clk, &vec![1u128; lanes]).unwrap();
    cpu.set_signal(din, &din_u128).unwrap();
    let t = Instant::now();
    cpu.tick_many(steps).unwrap();
    let cpu_secs = t.elapsed().as_secs_f64();

    for i in 0..width {
        let signal = sig(&format!("o{i}"));
        let actual = gpu.get_signal(off(signal));
        let expected = cpu.get_signal(signal).unwrap();
        assert_eq!(actual.len(), lanes);
        for lane in 0..lanes {
            assert_eq!(u128::from(actual[lane]), expected[lane], "o{i} lane {lane}");
        }
    }
    let mlc = |secs: f64| (lanes * steps) as f64 / secs / 1.0e6;
    println!(
        "Verified {width} outputs on {lanes} lanes. CPU-SIMD {:.0} Mlc/s   GPU-interp {:.0} Mlc/s   ({:.2}x)",
        mlc(cpu_secs),
        mlc(gpu_secs),
        cpu_secs / gpu_secs,
    );
}

//! Fault simulation on the REAL GPU: the §4g.15 stuck-at campaign running on the
//! lane-parallel OpenCL kernel (one GPU thread = one fault), via the emitted
//! `tick_force(st, fm, fv, nl, ncyc)` fault-injection kernel.
//!
//! `fm`/`fv` are lane-major per-lane stuck-at masks, clamped branch-free
//! `v = (v & ~m) | (m & fv)` after every comb store and register commit — the
//! same clamp points as the interpreter and the bit-parallel AOT, so faults
//! excite and propagate identically on all three engines.
//!
//! Campaign: crc32 gate netlist (195 cells, 32 flops) — 64 stuck-at faults +
//! golden lane = 65 GPU threads, one cycle per launch (inputs change per cycle),
//! full-state readback for detection. Validated three ways: golden lane
//! bit-exact vs the fault-free scalar reference; per-fault verdicts IDENTICAL to
//! the interpreter campaign; 100% coverage (the §4g.15 ground truth).
//!
//! Build: cargo run --release -p rrtl-sim-ir --example opencl_fault_sim
use std::ffi::c_void;
use std::os::raw::{c_char, c_int};
use std::ptr;

use rrtl_sim_ir::bitparallel::BitParallelSimulator;
use rrtl_sim_ir::gpu_codegen::{emit_kernel_force, Flavor};
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedSignalKind};

// ---- minimal OpenCL 1.2 FFI (Apple framework) ----
type Id = *mut c_void;
#[link(name = "OpenCL", kind = "framework")]
extern "C" {
    fn clGetPlatformIDs(n: u32, p: *mut Id, np: *mut u32) -> c_int;
    fn clGetDeviceIDs(plat: Id, ty: u64, n: u32, d: *mut Id, nd: *mut u32) -> c_int;
    fn clCreateContext(props: *const isize, n: u32, d: *const Id, cb: *const c_void, ud: *mut c_void, e: *mut c_int) -> Id;
    fn clCreateCommandQueue(ctx: Id, dev: Id, props: u64, e: *mut c_int) -> Id;
    fn clCreateProgramWithSource(ctx: Id, n: u32, s: *const *const c_char, l: *const usize, e: *mut c_int) -> Id;
    fn clBuildProgram(p: Id, n: u32, d: *const Id, opt: *const c_char, cb: *const c_void, ud: *mut c_void) -> c_int;
    fn clCreateKernel(p: Id, name: *const c_char, e: *mut c_int) -> Id;
    fn clCreateBuffer(ctx: Id, flags: u64, size: usize, host: *mut c_void, e: *mut c_int) -> Id;
    fn clEnqueueWriteBuffer(q: Id, b: Id, block: u32, off: usize, size: usize, p: *const c_void, n: u32, wl: *const Id, ev: *mut Id) -> c_int;
    fn clEnqueueReadBuffer(q: Id, b: Id, block: u32, off: usize, size: usize, p: *mut c_void, n: u32, wl: *const Id, ev: *mut Id) -> c_int;
    fn clSetKernelArg(k: Id, i: u32, size: usize, val: *const c_void) -> c_int;
    fn clEnqueueNDRangeKernel(q: Id, k: Id, dim: u32, off: *const usize, g: *const usize, l: *const usize, n: u32, wl: *const Id, ev: *mut Id) -> c_int;
    fn clFinish(q: Id) -> c_int;
}
const CL_DEVICE_TYPE_ALL: u64 = 0xFFFF_FFFF;
const CL_MEM_READ_WRITE: u64 = 1;
const CL_TRUE: u32 = 1;
fn ck(e: c_int, what: &str) {
    assert_eq!(e, 0, "OpenCL {what} failed: {e}");
}

fn main() {
    let json = std::fs::read_to_string("bench/sv/crc32_gates.json").expect("read netlist");
    let gates = rrtl_sv_frontend::import_yosys_netlist(&json, "crc32").expect("import");
    let gc = rrtl_core::compile(&gates).unwrap();
    let program = lower_to_packed_program(&gc, "crc32").unwrap();
    let machine = lower_to_machine_program(&program);
    let gh = |n: &str| gc.find_module("crc32").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
    let idx = |n: &str| program.signal_index(gh(n)).unwrap();
    let nsig = program.signals.len();

    // Fault list: both polarities per flop; lane 0 golden.
    let regs: Vec<usize> = program
        .signals
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind == PackedSignalKind::Reg)
        .map(|(i, _)| i)
        .collect();
    let faults: Vec<(usize, bool)> = regs.iter().flat_map(|&i| [(i, false), (i, true)]).collect();
    let lanes = faults.len() + 1;
    println!("crc32 fault campaign on the GPU: {} faults + golden = {lanes} OpenCL threads", faults.len());

    let kernel_src = emit_kernel_force(&machine, Flavor::OpenCl).unwrap();

    // Interpreter campaign alongside (verdict oracle) + fault-free scalar (golden oracle).
    let mut interp = BitParallelSimulator::new(&machine, lanes).unwrap();
    for (f, &(sig, stuck)) in faults.iter().enumerate() {
        interp.set_force(sig, f + 1, stuck);
    }
    let mut gold = rrtl_core::Simulator::new(&gates, "crc32").unwrap();
    gold.set(gh("clk"), 1);

    // Host mirrors: lane-major state + force masks.
    let mut state = vec![0u64; nsig * lanes];
    let mut fm = vec![0u64; nsig * lanes];
    let mut fv = vec![0u64; nsig * lanes];
    for l in 0..lanes {
        state[idx("clk") * lanes + l] = 1;
        interp.set_signal(idx("clk"), l, true);
    }
    for (f, &(sig, stuck)) in faults.iter().enumerate() {
        fm[sig * lanes + (f + 1)] = u64::MAX; // 1-bit signal; whole-word mask is fine
        fv[sig * lanes + (f + 1)] = if stuck { u64::MAX } else { 0 };
    }

    let out: Vec<usize> = (0..32).map(|i| idx(&format!("crc_{i}"))).collect();
    let read_lane = |st: &[u64], lane: usize| -> u32 {
        out.iter().enumerate().fold(0, |acc, (b, &o)| acc | (((st[o * lanes + lane] & 1) as u32) << b))
    };
    let read_interp = |s: &BitParallelSimulator, lane: usize| -> u32 {
        out.iter().enumerate().fold(0, |acc, (b, &o)| acc | ((s.get_signal(o, lane) as u32) << b))
    };

    unsafe {
        let mut plat: Id = ptr::null_mut();
        ck(clGetPlatformIDs(1, &mut plat, ptr::null_mut()), "GetPlatformIDs");
        let mut dev: Id = ptr::null_mut();
        ck(clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &mut dev, ptr::null_mut()), "GetDeviceIDs");
        let mut e = 0;
        let ctx = clCreateContext(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut e);
        ck(e, "CreateContext");
        let q = clCreateCommandQueue(ctx, dev, 0, &mut e);
        ck(e, "CreateCommandQueue");
        let csrc = std::ffi::CString::new(kernel_src.clone()).unwrap();
        let sptr = csrc.as_ptr();
        let prog = clCreateProgramWithSource(ctx, 1, &sptr, ptr::null(), &mut e);
        ck(e, "CreateProgramWithSource");
        ck(clBuildProgram(prog, 1, &dev, ptr::null(), ptr::null(), ptr::null_mut()), "BuildProgram");
        let kname = std::ffi::CString::new("tick_force").unwrap();
        let kern = clCreateKernel(prog, kname.as_ptr(), &mut e);
        ck(e, "CreateKernel");

        let bytes = state.len() * 8;
        let sbuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut e);
        ck(e, "CreateBuffer st");
        let mbuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut e);
        ck(e, "CreateBuffer fm");
        let vbuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut e);
        ck(e, "CreateBuffer fv");
        ck(clEnqueueWriteBuffer(q, sbuf, CL_TRUE, 0, bytes, state.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "Write st");
        ck(clEnqueueWriteBuffer(q, mbuf, CL_TRUE, 0, bytes, fm.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "Write fm");
        ck(clEnqueueWriteBuffer(q, vbuf, CL_TRUE, 0, bytes, fv.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "Write fv");
        let nl = lanes as i64;
        let one = 1i64;
        ck(clSetKernelArg(kern, 0, 8, &sbuf as *const _ as *const c_void), "Arg0");
        ck(clSetKernelArg(kern, 1, 8, &mbuf as *const _ as *const c_void), "Arg1");
        ck(clSetKernelArg(kern, 2, 8, &vbuf as *const _ as *const c_void), "Arg2");
        ck(clSetKernelArg(kern, 3, 8, &nl as *const _ as *const c_void), "Arg3");
        ck(clSetKernelArg(kern, 4, 8, &one as *const _ as *const c_void), "Arg4");

        let mut det_gpu = vec![false; faults.len()];
        let mut det_interp = vec![false; faults.len()];
        let mut golden_mism = 0u64;
        let cycles = 96u64;
        let global = lanes;
        // One launch per cycle: inputs change per cycle, and detection wants
        // per-cycle observation (matching the interpreter/AOT campaigns exactly).
        let mut inputs: Vec<(usize, u64)> = Vec::new();
        for cyc in 0..cycles {
            let rst = (cyc < 1) as u64;
            let din = (cyc.wrapping_mul(2654435761) >> 13) & 0xff;
            inputs.clear();
            inputs.push((idx("rst"), rst));
            for i in 0..8 {
                inputs.push((idx(&format!("din_{i}")), (din >> i) & 1));
            }
            // Write ONLY the input slots (each slot is a contiguous lane-major run).
            let mut lane_words = vec![0u64; lanes];
            for &(slot, v) in &inputs {
                for w in lane_words.iter_mut() {
                    *w = v;
                }
                ck(
                    clEnqueueWriteBuffer(q, sbuf, CL_TRUE, slot * lanes * 8, lanes * 8, lane_words.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()),
                    "Write inputs",
                );
                for l in 0..lanes {
                    interp.set_signal(slot, l, v == 1);
                }
            }
            gold.set(gh("rst"), rst as u128);
            for i in 0..8 {
                gold.set(gh(&format!("din_{i}")), ((din >> i) & 1) as u128);
            }
            ck(clEnqueueNDRangeKernel(q, kern, 1, ptr::null(), &global, ptr::null(), 0, ptr::null(), ptr::null_mut()), "NDRange");
            ck(clFinish(q), "Finish");
            ck(clEnqueueReadBuffer(q, sbuf, CL_TRUE, 0, bytes, state.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "Read");
            interp.tick();
            gold.tick();

            let g_scalar = (0..32).fold(0u32, |acc, b| acc | ((gold.get(gh(&format!("crc_{b}"))) as u32 & 1) << b));
            let (gg, gi) = (read_lane(&state, 0), read_interp(&interp, 0));
            if gg != g_scalar || gi != g_scalar {
                golden_mism += 1;
            }
            for f in 0..faults.len() {
                if !det_gpu[f] && read_lane(&state, f + 1) != gg {
                    det_gpu[f] = true;
                }
                if !det_interp[f] && read_interp(&interp, f + 1) != gi {
                    det_interp[f] = true;
                }
            }
        }

        println!(
            "  golden lane (GPU & interp) vs fault-free scalar ({cycles} cyc): {}",
            if golden_mism == 0 { "BIT-EXACT" } else { "MISMATCH" }
        );
        assert_eq!(golden_mism, 0);
        let agree = det_gpu == det_interp;
        println!(
            "  per-fault verdicts GPU vs interpreter: {}",
            if agree { "IDENTICAL (all faults)" } else { "DIVERGED" }
        );
        assert!(agree, "GPU fault campaign diverged from the interpreter");
        let n_det = det_gpu.iter().filter(|d| **d).count();
        println!(
            "  fault coverage: {}/{} = {:.1}%  — the campaign now runs on the GPU batch engine",
            n_det,
            faults.len(),
            100.0 * n_det as f64 / faults.len() as f64
        );
        assert_eq!(n_det, faults.len(), "crc32 ground truth is 100% coverage");
    }
}

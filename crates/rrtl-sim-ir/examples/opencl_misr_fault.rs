//! No-readback GPU fault simulation: the crc32 stuck-at campaign as a SINGLE
//! OpenCL launch of N cycles, detecting faults by a per-lane MISR signature read
//! back ONCE — the payoff of the MISR primitive (§4m) on the throughput engine.
//!
//! The earlier GPU campaign (`opencl_fault_sim.rs`) launched once PER CYCLE to
//! observe outputs for detection — host-bound. Here the emitted `tick_force_misr`
//! kernel injects the faults AND folds the crc outputs into each lane's signature
//! on-device across all N cycles in one launch; the host reads back only the
//! signature buffer (one word per lane) and flags any lane whose signature differs
//! from golden. Validated: the GPU signature verdicts are IDENTICAL to the
//! bit-parallel interpreter's per-cycle detection on the same (constant-input)
//! campaign, and the golden lane's GPU signature matches the interpreter's MISR.
//!
//! Constant per-cycle inputs (fixed `din`) keep the whole run in one launch — the
//! point being the detection readback, not input scheduling.
//! Build: cargo run --release -p rrtl-sim-ir --example opencl_misr_fault
use std::ffi::c_void;
use std::os::raw::{c_char, c_int};
use std::ptr;

use rrtl_sim_ir::bitparallel::BitParallelSimulator;
use rrtl_sim_ir::gpu_codegen::{emit_kernel_force_misr, Flavor};
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedSignalKind};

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

    let regs: Vec<usize> = program.signals.iter().enumerate().filter(|(_, s)| s.kind == PackedSignalKind::Reg).map(|(i, _)| i).collect();
    let faults: Vec<(usize, bool)> = regs.iter().flat_map(|&i| [(i, false), (i, true)]).collect();
    let lanes = faults.len() + 1;
    let out: Vec<usize> = (0..32).map(|i| idx(&format!("crc_{i}"))).collect();
    let ncyc = 200i64;
    let din_const = 0xABu64;

    let kernel_src = emit_kernel_force_misr(&machine, Flavor::OpenCl, &out).unwrap();

    // ---- reference: interpreter, same constant-input campaign, MISR + per-cycle ----
    let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
    for (f, &(sig, stuck)) in faults.iter().enumerate() {
        bp.set_force(sig, f + 1, stuck);
    }
    for l in 0..lanes {
        bp.set_signal(idx("clk"), l, true);
        for i in 0..8 {
            bp.set_signal(idx(&format!("din_{i}")), l, (din_const >> i) & 1 == 1);
        }
    }
    bp.enable_misr(&out);
    let read = |bp: &BitParallelSimulator, lane: usize| -> u32 {
        out.iter().enumerate().fold(0, |acc, (b, &o)| acc | ((bp.get_signal(o, lane) as u32) << b))
    };
    let mut det_ref = vec![false; lanes];
    for _ in 0..ncyc {
        bp.tick();
        let g = read(&bp, 0);
        for l in 1..lanes {
            if !det_ref[l] && read(&bp, l) != g {
                det_ref[l] = true;
            }
        }
    }
    let ref_golden_sig = bp.misr_signature(0);

    // ---- GPU: one launch, read back only the signature buffer ----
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
        let kname = std::ffi::CString::new("tick_force_misr").unwrap();
        let kern = clCreateKernel(prog, kname.as_ptr(), &mut e);
        ck(e, "CreateKernel");

        // lane-major state + force masks + signature buffer.
        let mut state = vec![0u64; nsig * lanes];
        let mut fm = vec![0u64; nsig * lanes];
        let mut fv = vec![0u64; nsig * lanes];
        for l in 0..lanes {
            state[idx("clk") * lanes + l] = 1;
            for i in 0..8 {
                state[idx(&format!("din_{i}")) * lanes + l] = (din_const >> i) & 1;
            }
        }
        for (f, &(sig, stuck)) in faults.iter().enumerate() {
            fm[sig * lanes + (f + 1)] = u64::MAX;
            fv[sig * lanes + (f + 1)] = if stuck { u64::MAX } else { 0 };
        }
        let bytes = state.len() * 8;
        let sbuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut e);
        ck(e, "buf st");
        let mbuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut e);
        ck(e, "buf fm");
        let vbuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut e);
        ck(e, "buf fv");
        let sigbytes = lanes * 8;
        let gbuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sigbytes, ptr::null_mut(), &mut e);
        ck(e, "buf sig");
        let mut sig = vec![0u64; lanes];
        ck(clEnqueueWriteBuffer(q, sbuf, CL_TRUE, 0, bytes, state.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "wr st");
        ck(clEnqueueWriteBuffer(q, mbuf, CL_TRUE, 0, bytes, fm.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "wr fm");
        ck(clEnqueueWriteBuffer(q, vbuf, CL_TRUE, 0, bytes, fv.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "wr fv");
        ck(clEnqueueWriteBuffer(q, gbuf, CL_TRUE, 0, sigbytes, sig.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "wr sig");
        let nl = lanes as i64;
        ck(clSetKernelArg(kern, 0, 8, &sbuf as *const _ as *const c_void), "a0");
        ck(clSetKernelArg(kern, 1, 8, &mbuf as *const _ as *const c_void), "a1");
        ck(clSetKernelArg(kern, 2, 8, &vbuf as *const _ as *const c_void), "a2");
        ck(clSetKernelArg(kern, 3, 8, &gbuf as *const _ as *const c_void), "a3");
        ck(clSetKernelArg(kern, 4, 8, &nl as *const _ as *const c_void), "a4");
        ck(clSetKernelArg(kern, 5, 8, &ncyc as *const _ as *const c_void), "a5");
        let global = lanes;
        // ONE launch for the whole N-cycle campaign.
        ck(clEnqueueNDRangeKernel(q, kern, 1, ptr::null(), &global, ptr::null(), 0, ptr::null(), ptr::null_mut()), "NDRange");
        ck(clFinish(q), "Finish");
        // Read back ONLY the signature buffer (one word per lane).
        ck(clEnqueueReadBuffer(q, gbuf, CL_TRUE, 0, sigbytes, sig.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "rd sig");

        let det_gpu: Vec<bool> = (0..lanes).map(|l| sig[l] != sig[0]).collect();
        println!("crc32 no-readback GPU fault campaign ({lanes} lanes, {ncyc} cyc, ONE launch):");
        println!("  golden signature: GPU 0x{:016x} | interpreter 0x{ref_golden_sig:016x}", sig[0]);
        assert_eq!(sig[0], ref_golden_sig, "GPU golden signature must match the interpreter MISR");
        let agree = (1..lanes).all(|l| det_gpu[l] == det_ref[l]);
        let (ng, nr) = (det_gpu[1..].iter().filter(|d| **d).count(), det_ref[1..].iter().filter(|d| **d).count());
        println!("  faults detected: GPU-MISR {ng}/{}, interpreter per-cycle {nr}/{}", faults.len(), faults.len());
        println!("  GPU-MISR verdicts vs interpreter per-cycle: {}", if agree { "IDENTICAL" } else { "DIVERGED" });
        assert!(agree, "GPU MISR detection diverged from the interpreter");
        println!("  readback: {} bytes (one word/lane) — vs {} state-reads for per-cycle detection", sigbytes, lanes * out.len() * ncyc as usize);
        println!("  → whole campaign in ONE launch, detection folded on-device, tiny signature readback — moat intact");
    }
}

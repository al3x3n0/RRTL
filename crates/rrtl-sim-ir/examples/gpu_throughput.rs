//! Compile both CRC kernels and verify every lane against the byte recurrence.
//! cargo run --release -p rrtl-sim-ir --example gpu_throughput -- --check
//! Omit --check to run the batch size sweep after validating the kernels.
#[path = "support/crc32.rs"]
mod crc32;
use std::ffi::{c_void, CString};
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::time::Instant;

use rrtl_sim_ir::gpu_codegen::{emit_kernel, emit_kernel_linear, Flavor};
use rrtl_sim_ir::lower_to_machine_program;

type Id = *mut c_void;
#[cfg_attr(target_os = "macos", link(name = "OpenCL", kind = "framework"))]
#[cfg_attr(not(target_os = "macos"), link(name = "OpenCL"))]
extern "C" {
    fn clGetPlatformIDs(n: u32, p: *mut Id, np: *mut u32) -> c_int;
    fn clGetDeviceIDs(plat: Id, ty: u64, n: u32, d: *mut Id, nd: *mut u32) -> c_int;
    fn clCreateContext(
        props: *const isize,
        n: u32,
        d: *const Id,
        cb: *const c_void,
        ud: *mut c_void,
        e: *mut c_int,
    ) -> Id;
    fn clCreateCommandQueue(ctx: Id, dev: Id, props: u64, e: *mut c_int) -> Id;
    fn clCreateProgramWithSource(
        ctx: Id,
        n: u32,
        s: *const *const c_char,
        l: *const usize,
        e: *mut c_int,
    ) -> Id;
    fn clBuildProgram(
        p: Id,
        n: u32,
        d: *const Id,
        opt: *const c_char,
        cb: *const c_void,
        ud: *mut c_void,
    ) -> c_int;
    fn clCreateKernel(p: Id, name: *const c_char, e: *mut c_int) -> Id;
    fn clCreateBuffer(ctx: Id, flags: u64, size: usize, host: *mut c_void, e: *mut c_int) -> Id;
    fn clEnqueueWriteBuffer(
        q: Id,
        b: Id,
        block: u32,
        off: usize,
        size: usize,
        p: *const c_void,
        n: u32,
        wl: *const Id,
        ev: *mut Id,
    ) -> c_int;
    fn clEnqueueReadBuffer(
        q: Id,
        b: Id,
        block: u32,
        off: usize,
        size: usize,
        p: *mut c_void,
        n: u32,
        wl: *const Id,
        ev: *mut Id,
    ) -> c_int;
    fn clReleaseMemObject(buf: Id) -> c_int;
    fn clReleaseProgram(program: Id) -> c_int;
    fn clReleaseKernel(kernel: Id) -> c_int;
    fn clReleaseCommandQueue(queue: Id) -> c_int;
    fn clReleaseContext(ctx: Id) -> c_int;
    fn clSetKernelArg(k: Id, i: u32, size: usize, val: *const c_void) -> c_int;
    fn clEnqueueNDRangeKernel(
        q: Id,
        k: Id,
        dim: u32,
        off: *const usize,
        g: *const usize,
        l: *const usize,
        n: u32,
        wl: *const Id,
        ev: *mut Id,
    ) -> c_int;
    fn clFinish(q: Id) -> c_int;
}
const GPU: u64 = 1 << 2;
const RW: u64 = 1;
const TRUE: u32 = 1;
fn ck(e: c_int, what: &str) {
    assert_eq!(e, 0, "OpenCL {what} failed: {e}");
}

struct Gpu {
    q: Id,
}
unsafe fn build(ctx: Id, dev: Id, src: &str) -> Id {
    let cs = CString::new(src).unwrap();
    let sp = cs.as_ptr();
    let mut e = 0;
    let prog = clCreateProgramWithSource(ctx, 1, &sp, ptr::null(), &mut e);
    ck(e, "program");
    ck(
        clBuildProgram(prog, 1, &dev, ptr::null(), ptr::null(), ptr::null_mut()),
        "build",
    );
    let kn = CString::new("tick").unwrap();
    let k = clCreateKernel(prog, kn.as_ptr(), &mut e);
    ck(e, "kernel");
    ck(clReleaseProgram(prog), "release program");
    k
}

/// Time `ncyc` cycles on `lanes` lanes (NDRange→Finish only); return seconds.
unsafe fn timed(g: &Gpu, kern: Id, buf: Id, lanes: usize, ncyc: i64) -> f64 {
    let nl = lanes as i64;
    ck(
        clSetKernelArg(
            kern,
            0,
            std::mem::size_of::<Id>(),
            &buf as *const _ as *const c_void,
        ),
        "arg0",
    );
    ck(
        clSetKernelArg(kern, 1, 8, &nl as *const _ as *const c_void),
        "arg1",
    );
    ck(
        clSetKernelArg(kern, 2, 8, &ncyc as *const _ as *const c_void),
        "arg2",
    );
    let gl = lanes;
    let t = Instant::now();
    ck(
        clEnqueueNDRangeKernel(
            g.q,
            kern,
            1,
            ptr::null(),
            &gl,
            ptr::null(),
            0,
            ptr::null(),
            ptr::null_mut(),
        ),
        "ndrange",
    );
    ck(clFinish(g.q), "finish");
    t.elapsed().as_secs_f64()
}

const BYTE: u8 = 0xab;
fn reference(steps: u64) -> u32 {
    (0..steps).fold(u32::MAX, |state, _| crc32::step(state, BYTE))
}

fn main() {
    let check_only = match std::env::args().nth(1).as_deref() {
        Some("--check") => true,
        None => false,
        _ => panic!("usage: gpu_throughput [--check]"),
    };
    let program = crc32::program();
    let machine = lower_to_machine_program(&program);
    let gate = emit_kernel(&machine, Flavor::OpenCl).unwrap();
    let linear = emit_kernel_linear(&program, Flavor::OpenCl).unwrap();
    let crc = crc32::index(&program, "crc__sv_reg");
    let din = crc32::index(&program, "din");

    unsafe {
        let mut plat: Id = ptr::null_mut();
        let status = clGetPlatformIDs(1, &mut plat, ptr::null_mut());
        if status != 0 || plat.is_null() {
            eprintln!("No OpenCL platform available (clGetPlatformIDs returned {status}).");
            std::process::exit(1);
        }
        let mut dev: Id = ptr::null_mut();
        let status = clGetDeviceIDs(plat, GPU, 1, &mut dev, ptr::null_mut());
        if status != 0 || dev.is_null() {
            eprintln!("No OpenCL GPU on the selected platform (clGetDeviceIDs returned {status}).");
            std::process::exit(1);
        }
        let mut e = 0;
        let ctx = clCreateContext(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut e);
        ck(e, "context");
        let q = clCreateCommandQueue(ctx, dev, 0, &mut e);
        ck(e, "command queue");
        let g = Gpu { q };
        let kernels = [build(ctx, dev, &gate), build(ctx, dev, &linear)];
        let mut cpu_rate = 0.0;
        for (lanes, cycles) in [
            (1024usize, 200i64),
            (16_384, 2000),
            (65_536, 2000),
            (262_144, 2000),
            (1_048_576, 2000),
        ] {
            let expected = u64::from(reference(cycles as u64));
            let mut initial = vec![0u64; program.signals.len() * lanes];
            initial[crc * lanes..(crc + 1) * lanes].fill(u64::from(u32::MAX));
            initial[din * lanes..(din + 1) * lanes].fill(u64::from(BYTE));
            let bytes = initial.len() * std::mem::size_of::<u64>();
            let buf = clCreateBuffer(ctx, RW, bytes, ptr::null_mut(), &mut e);
            ck(e, "buffer");
            let mut seconds = [0.0; 2];
            for (i, &kernel) in kernels.iter().enumerate() {
                let restore = || {
                    ck(
                        clEnqueueWriteBuffer(
                            q,
                            buf,
                            TRUE,
                            0,
                            bytes,
                            initial.as_ptr().cast(),
                            0,
                            ptr::null(),
                            ptr::null_mut(),
                        ),
                        "initialize",
                    )
                };
                restore();
                timed(&g, kernel, buf, lanes, 50);
                restore();
                seconds[i] = timed(&g, kernel, buf, lanes, cycles);
                let mut output = vec![0u64; lanes];
                ck(
                    clEnqueueReadBuffer(
                        q,
                        buf,
                        TRUE,
                        crc * lanes * 8,
                        lanes * 8,
                        output.as_mut_ptr().cast(),
                        0,
                        ptr::null(),
                        ptr::null_mut(),
                    ),
                    "read CRC",
                );
                for (lane, actual) in output.into_iter().enumerate() {
                    assert_eq!(
                        actual, expected,
                        "kernel {i} lane {lane} after {cycles} cycles"
                    );
                }
            }
            ck(clReleaseMemObject(buf), "release buffer");
            if lanes == 1024 {
                println!("Verified both OpenCL kernels on {lanes} lanes for {cycles} cycles, crc = {expected:#010x}");
                if check_only {
                    break;
                }
                let iterations = 50_000_000;
                let start = Instant::now();
                std::hint::black_box(reference(iterations));
                cpu_rate = iterations as f64 / start.elapsed().as_secs_f64();
                println!("One CPU core {:.1} M cycles/s", cpu_rate / 1e6);
                println!("GPU rates in M lane-cycles/s, dispatch through completion");
                println!("  lanes    gate-tree     linear    linear / CPU");
                continue;
            }
            let work = lanes as f64 * cycles as f64;
            let [gate_rate, linear_rate] = seconds.map(|s| work / s);
            println!(
                "{lanes:7} {0:12.0} {1:10.0} {2:14.2}x",
                gate_rate / 1e6,
                linear_rate / 1e6,
                linear_rate / cpu_rate
            );
        }
        for kernel in kernels {
            ck(clReleaseKernel(kernel), "release kernel");
        }
        ck(clReleaseCommandQueue(q), "release command queue");
        ck(clReleaseContext(ctx), "release context");
    }
}

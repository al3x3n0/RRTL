//! Check the production CRC engines against the byte recurrence, then run
//! each from the same state and validate every final lane before printing.
//! cargo run --release -p rrtl-sim-ir --features "aot jit" --example bitslice_aot_bench -- [lanes steps]
#[path = "support/crc32.rs"]
mod crc32;

use rrtl_sim_ir::bitslice::{BitSliceAot, BitSliceSimulator};
use rrtl_sim_ir::linear_aot::LinearAot;
use rrtl_sim_ir::{lower_to_machine_program, SimdCpuSimulator};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let lanes: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(4096);
    let steps: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(20000);
    assert!(lanes > 0 && steps > 0);

    let program = crc32::program();
    let machine = lower_to_machine_program(&program);
    let index = |name| crc32::index(&program, name);
    let (rst, din, crc, reg) = (
        index("rst"),
        index("din"),
        index("crc"),
        index("crc__sv_reg"),
    );
    let port = |i: usize| program.signals[i].source.unwrap();

    let mut cpu = SimdCpuSimulator::new(program.clone(), lanes).unwrap();
    let mut sliced = BitSliceSimulator::new(&machine, lanes).unwrap();
    let mut aot = BitSliceAot::compile_lanes(&machine, lanes).unwrap();
    let mut linear = LinearAot::compile(&program, lanes).unwrap();
    assert_eq!(linear.linear_signals(), &[reg]);
    #[cfg(feature = "jit")]
    let mut vector = rrtl_sim_ir::jit::SimdJitSimulator::compile_lanes(&machine, lanes).unwrap();

    let mut expected = vec![u32::MAX; lanes];
    let mut bytes = vec![0u128; lanes];
    for cycle in 0..40 {
        for lane in 0..lanes {
            let byte = (lane + cycle * 79) as u8;
            bytes[lane] = u128::from(byte);
            if cycle > 0 {
                expected[lane] = crc32::step(expected[lane], byte);
            }
            for (s, v) in [(rst, u128::from(cycle == 0)), (din, bytes[lane])] {
                sliced.set_signal(s, lane, v);
                aot.set_signal(s, lane, v);
                linear.set_signal(s, lane, v);
                #[cfg(feature = "jit")]
                vector.set_signal(lane, s, v as u32);
            }
        }
        cpu.set_signal(port(rst), &vec![u128::from(cycle == 0); lanes])
            .unwrap();
        cpu.set_signal(port(din), &bytes).unwrap();
        cpu.tick().unwrap();
        sliced.tick();
        aot.tick();
        linear.tick();
        #[cfg(feature = "jit")]
        vector.tick();
        let actual = cpu.get_signal(port(crc)).unwrap();
        for (lane, &state) in expected.iter().enumerate() {
            let value = u128::from(state);
            assert_eq!(actual[lane], value, "CPU lane {lane} cycle {cycle}");
            assert_eq!(
                sliced.get_signal(crc, lane),
                value,
                "slice lane {lane} cycle {cycle}"
            );
            assert_eq!(
                aot.get_signal(crc, lane),
                value,
                "AOT lane {lane} cycle {cycle}"
            );
            assert_eq!(
                linear.get_signal(reg, lane),
                value,
                "linear lane {lane} cycle {cycle}"
            );
            #[cfg(feature = "jit")]
            assert_eq!(
                vector.get_signal(lane, crc),
                state,
                "JIT lane {lane} cycle {cycle}"
            );
        }
    }

    // Only the compiled engines run the long timing loop. No extrapolation
    // from a shorter trace and no comparison of unequal amounts of work.
    for (state, &byte) in expected.iter_mut().zip(&bytes) {
        for _ in 0..steps {
            *state = crc32::step(*state, byte as u8);
        }
    }
    let measure = |name: &str, run: &mut dyn FnMut()| {
        let start = Instant::now();
        run();
        (name.to_owned(), start.elapsed())
    };
    let times = [
        measure("Bit-slice AOT", &mut || aot.tick_many(steps)),
        measure("Linear AOT", &mut || linear.tick_many(steps)),
        #[cfg(feature = "jit")]
        measure("Vector JIT", &mut || vector.tick_many(steps)),
    ];
    for (lane, &state) in expected.iter().enumerate() {
        assert_eq!(
            aot.get_signal(crc, lane),
            u128::from(state),
            "AOT lane {lane}"
        );
        assert_eq!(
            linear.get_signal(reg, lane),
            u128::from(state),
            "linear lane {lane}"
        );
        #[cfg(feature = "jit")]
        assert_eq!(vector.get_signal(lane, crc), state, "JIT lane {lane}");
    }
    println!("Verified {lanes} lanes over 40 input cycles and {steps} held-input cycles");
    for (name, elapsed) in times {
        let rate = lanes as f64 * steps as f64 / elapsed.as_secs_f64();
        println!("{name} {:.2} M lane-cycles/s", rate / 1e6);
    }
}

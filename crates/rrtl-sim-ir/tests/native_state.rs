#![cfg(any(feature = "jit", feature = "aot"))]

use rrtl_core::compile;
#[cfg(feature = "jit")]
use rrtl_sim_ir::jit::JitSimulator;
use rrtl_sim_ir::{lower_to_machine_program, lower_to_packed_program, PackedMachineProgram};
use rrtl_sv_frontend::import_sv;

fn machine(src: &str) -> PackedMachineProgram {
    let imported = import_sv(src, Some("Top")).unwrap();
    let design = compile(&imported.design).unwrap();
    lower_to_machine_program(&lower_to_packed_program(&design, "Top").unwrap())
}

fn index(machine: &PackedMachineProgram, name: &str) -> usize {
    let full = format!("Top.{name}");
    machine
        .source
        .signals
        .iter()
        .position(|s| s.name == full)
        .unwrap()
}

#[test]
fn reset_pulse_between_reads_and_zero_ticks_are_observable() {
    let m = machine(
        r#"module Top(input clk, rst, input [7:0] a, output [7:0] q, echo);
               reg [7:0] count;
               always @(posedge clk or posedge rst)
                  if (rst) count <= 8'd31; else count <= count + 1;
               assign q = count;
               assign echo = a;
           endmodule"#,
    );
    macro_rules! check {
        ($engine:expr) => {{
            let mut sim = $engine.unwrap();
            sim.tick();
            sim.set_signal(index(&m, "rst"), 1);
            sim.set_signal(index(&m, "rst"), 0);
            sim.set_signal(index(&m, "a"), 19);
            sim.tick_many(0);
            assert_eq!(sim.get_signal(index(&m, "echo")), 19);
            assert_eq!(sim.get_signal(index(&m, "q")), 31);
            sim.tick();
            assert_eq!(sim.get_signal(index(&m, "q")), 32);
        }};
    }
    #[cfg(feature = "jit")]
    {
        check!(JitSimulator::compile(&m));
        check!(JitSimulator::compile_activity(&m));
    }
    #[cfg(feature = "aot")]
    check!(rrtl_sim_ir::aot::AotSimulator::compile(&m));
}

#[test]
fn wide_register_and_memory_power_on_retain_all_limbs() {
    let m = machine(
        r#"module Top(input clk, addr, output [95:0] q, data);
               reg [95:0] value;
               reg [95:0] ram [0:1];
               initial begin
                   value = 96'hdeadbeef_98765432_abcd1234;
                   ram[1] = 96'h12345678_90abcdef_baadf00d;
               end
               always @(posedge clk) value <= value + 1;
               assign q = value;
               assign data = ram[addr];
           endmodule"#,
    );
    macro_rules! check {
        ($engine:expr) => {{
            let mut sim = $engine.unwrap();
            assert_eq!(
                sim.get_signal_u128(index(&m, "q")),
                0xdeadbeef_98765432_abcd1234
            );
            sim.set_signal(index(&m, "addr"), 1);
            assert_eq!(
                sim.get_signal_u128(index(&m, "data")),
                0x12345678_90abcdef_baadf00d
            );
            sim.tick_many(3);
            assert_eq!(
                sim.get_signal_u128(index(&m, "q")),
                0xdeadbeef_98765432_abcd1237
            );
        }};
    }
    #[cfg(feature = "jit")]
    {
        check!(JitSimulator::compile(&m));
        check!(JitSimulator::compile_activity(&m));
    }
    #[cfg(feature = "aot")]
    check!(rrtl_sim_ir::aot::AotSimulator::compile(&m));
}

#[cfg(feature = "jit")]
#[test]
fn trace_only_drives_top_level_ports_and_clears_the_high_limb() {
    let m = machine(
        r#"module Child(input [71:0] a, output [71:0] y);
               assign y = a + 1;
           endmodule
           module Top(input [71:0] a, output [71:0] y);
               Child u(.a(a),.y(y));
           endmodule"#,
    );
    for mut jit in [
        JitSimulator::compile(&m).unwrap(),
        JitSimulator::compile_activity(&m).unwrap(),
    ] {
        assert_eq!(jit.input_indices(), [index(&m, "a")]);
        assert_eq!(jit.output_indices(), [index(&m, "y")]);
        jit.set_signal_u128(index(&m, "a"), (23 << 64) | 14);
        assert!(jit.run_trace(&[], 0).is_empty());
        assert_eq!(jit.get_signal_u128(index(&m, "y")), (23 << 64) | 15);
        assert_eq!(jit.run_trace(&[4, u64::MAX, 7], 3), [5, 0, 8]);
        assert_eq!(jit.get_signal_u128(index(&m, "y")), 8);
    }
}

#[cfg(feature = "jit")]
#[test]
fn direct_writes_invalidate_activity_snapshots_and_memory_reads() {
    let m = machine(
        r#"module Top(input clk, input [7:0] a, output [7:0] q, inv, echo, data);
               reg [7:0] value;
               reg [7:0] mem [0:1];
               always @(posedge clk) value <= a;
               assign q = value;
               assign inv = ~a;
               assign echo = a;
               assign data = mem[0];
           endmodule"#,
    );
    let a = index(&m, "a");
    for mut sim in [
        JitSimulator::compile(&m).unwrap(),
        JitSimulator::compile_activity(&m).unwrap(),
    ] {
        sim.set_signal(a, 14);
        sim.tick_many(2);
        sim.set_signal(a, 9);
        assert_eq!(sim.get_signal(index(&m, "inv")), 246);
        sim.set_signal(a, 14);
        sim.tick();
        assert_eq!(sim.get_signal(index(&m, "inv")), 241);
        sim.set_signal(index(&m, "value"), 77);
        sim.tick();
        assert_eq!(sim.get_signal(index(&m, "q")), 14);
        sim.state_words_mut()[JitSimulator::signal_word(a)] = 125;
        assert_eq!(sim.get_signal(index(&m, "echo")), 125);
        sim.set_memory(0, &[0xabc, 0]);
        assert_eq!(sim.get_signal(index(&m, "data")), 0xbc);
        assert_eq!(sim.state_words()[sim.memory_word_base(0)], 0xbc);
    }
}

#[cfg(feature = "jit")]
#[test]
#[should_panic(expected = "short next state buffer")]
fn double_buffered_tick_checks_lengths_before_calling_native_code() {
    let m = machine("module Top(input a, output y); assign y = ~a; endmodule");
    let sim = JitSimulator::compile(&m).unwrap();
    sim.tick_db(sim.state_words(), &mut []);
}

#[test]
fn a_native_clock_mask_cannot_silently_drop_a_domain() {
    let ports = (0..65)
        .map(|i| format!("input c{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let body = (0..65)
        .map(|i| format!("reg r{i}; always @(posedge c{i}) r{i} <= ~r{i};"))
        .collect::<Vec<_>>()
        .join("\n");
    let m = machine(&format!("module Top({ports}); {body} endmodule"));
    #[cfg(feature = "jit")]
    assert!(matches!(JitSimulator::compile(&m), Err(e) if e.to_string().contains("64 clocks")));
    #[cfg(feature = "aot")]
    assert!(
        matches!(rrtl_sim_ir::aot::generate_c(&m), Err(e) if e.to_string().contains("64 clocks"))
    );
}

#[cfg(feature = "jit")]
#[test]
fn shared_batch_code_keeps_state_independent_and_settles_outputs() {
    let m = machine(
        r#"module Top(input clk, input [7:0] a, output [7:0] y);
               reg [7:0] q;
               initial q = 8'd5;
               always @(posedge clk) q <= q + a;
               assign y = q ^ 8'hff;
           endmodule"#,
    );
    let a = JitSimulator::signal_word(index(&m, "a"));
    let y = JitSimulator::signal_word(index(&m, "y"));
    for sim in [
        JitSimulator::compile(&m).unwrap(),
        JitSimulator::compile_activity(&m).unwrap(),
    ] {
        let tick = sim.batch_ticker();
        let mut states = vec![sim.state_words().to_vec(); 3];
        std::thread::scope(|scope| {
            for (lane, state) in states.iter_mut().enumerate() {
                scope.spawn(move || {
                    state[a] = lane as i64 + 1;
                    tick(state, 3);
                    assert_eq!(state[y], (5 + 3 * state[a]) ^ 255);
                    state[a] = 7;
                    tick(state, 1);
                    assert_eq!(state[y], (12 + 3 * (lane as i64 + 1)) ^ 255);
                });
            }
        });
        assert_eq!(sim.state_words()[y], 250);
        assert!(std::panic::catch_unwind(|| tick(&mut [], 1)).is_err());
    }
}

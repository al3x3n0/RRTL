use rrtl_core::{compile, SignalKind, Simulator};
#[cfg(any(feature = "jit", feature = "aot"))]
use rrtl_sim_ir::lower_to_machine_program;
use rrtl_sim_ir::{
    lower_to_packed_program, PackedSimulator, SimdCpuSimulator, SingleLaneMachineSimulator,
};
use rrtl_sv_frontend::import_sv;

// Each operation is either a drive with no clock edge or a clock edge with
// held inputs. Sample every output at power-on and after every operation.
fn compare(src: &str, steps: &[(&str, u128)]) {
    compare_module(src, "Top", steps);
}

fn compare_module(src: &str, top: &str, steps: &[(&str, u128)]) {
    let imported = import_sv(src, Some(top)).unwrap();
    let compiled = compile(&imported.design).unwrap();
    let program = lower_to_packed_program(&compiled, top).unwrap();
    let outputs = compiled
        .find_module(top)
        .unwrap()
        .signals
        .iter()
        .filter(|s| s.kind == SignalKind::Output)
        .collect::<Vec<_>>();
    assert!(!outputs.is_empty());
    let mut oracle = Simulator::new(&imported.design, top).unwrap();
    let mut packed = PackedSimulator::new(program.clone(), 3).unwrap();
    let mut simd = SimdCpuSimulator::new(program.clone(), 3).unwrap();
    let mut single = SingleLaneMachineSimulator::new(program.clone()).unwrap();
    #[cfg(any(feature = "jit", feature = "aot"))]
    let machine = lower_to_machine_program(&program);
    #[cfg(feature = "jit")]
    let mut native = [
        rrtl_sim_ir::jit::JitSimulator::compile(&machine).unwrap(),
        rrtl_sim_ir::jit::JitSimulator::compile_activity(&machine).unwrap(),
    ];
    #[cfg(feature = "aot")]
    let mut aot = rrtl_sim_ir::aot::AotSimulator::compile(&machine).unwrap();

    for (step, &(name, value)) in std::iter::once(&("", 0)).chain(steps).enumerate() {
        if name == "tick" {
            oracle.tick();
            packed.tick();
            simd.tick().unwrap();
            single.tick();
            #[cfg(feature = "jit")]
            for jit in &mut native {
                jit.tick();
            }
            #[cfg(feature = "aot")]
            aot.tick();
        } else if step != 0 {
            let port = imported.design.find_signal(top, name).unwrap();
            oracle.set(port, value);
            packed.set_signal(port, &[value; 3]).unwrap();
            simd.set_signal(port, &[value; 3]).unwrap();
            single.set_signal(port, value).unwrap();
            #[cfg(feature = "jit")]
            for jit in &mut native {
                jit.set_signal_u128(program.signal_index(port).unwrap(), value);
            }
            #[cfg(feature = "aot")]
            aot.set_signal_u128(program.signal_index(port).unwrap(), value);
        }
        for port in &outputs {
            let expected = oracle.get(port.handle);
            let context = format!("{} at step {step} ({name} {value})", port.name);
            assert_eq!(
                packed.get_signal(port.handle).unwrap(),
                [expected; 3],
                "packed {context}"
            );
            assert_eq!(
                simd.get_signal(port.handle).unwrap(),
                [expected; 3],
                "SIMD {context}"
            );
            assert_eq!(
                single.get_signal(port.handle).unwrap(),
                expected,
                "single {context}"
            );
            #[cfg(any(feature = "jit", feature = "aot"))]
            let index = program.signal_index(port.handle).unwrap();
            #[cfg(feature = "jit")]
            for (i, jit) in native.iter_mut().enumerate() {
                assert_eq!(jit.get_signal_u128(index), expected, "JIT {i} {context}");
            }
            #[cfg(feature = "aot")]
            assert_eq!(aot.get_signal_u128(index), expected, "AOT {context}");
        }
    }
}

#[test]
fn byte_recurrence_matches_after_each_drive_and_edge() {
    let mut steps = vec![("rst", 1), ("tick", 0), ("rst", 0)];
    for byte in [0, 1, 128, 255, 42, 99] {
        steps.extend([("din", byte), ("tick", 0)]);
    }
    compare_module(include_str!("../../../bench/sv/crc32.sv"), "crc32", &steps);
}

#[test]
fn observe_time_zero_and_multiple_drives_between_edges() {
    compare(
        r#"module Top(input [7:0] a, output [7:0] echo, inv, plus);
               assign echo = a;
               assign inv = ~a;
               assign plus = a + 8'd1;
           endmodule"#,
        &[
            ("a", 9),
            ("a", 0),
            ("tick", 0),
            ("a", 255),
            ("a", 1),
            ("tick", 0),
        ],
    );
}

#[test]
fn async_reset_is_visible_immediately_through_a_child_port() {
    compare(
        r#"module Cell(input clk, input rst, output reg [7:0] q);
               always @(posedge clk or posedge rst)
                   if (rst) q <= 8'd31; else q <= q + 8'd1;
           endmodule
           module Top(input clk, input rst, output [7:0] q, doubled);
               Cell child(.clk(clk), .rst(rst), .q(q));
               assign doubled = q + q;
           endmodule"#,
        &[
            ("tick", 0),
            ("rst", 1),
            ("rst", 0),
            ("tick", 0),
            ("rst", 1),
            ("tick", 0),
        ],
    );
}

#[test]
fn initial_values_survive_flattening_per_instance_and_lane() {
    compare(
        r#"module Cell(input clk, input en, input addr, output [7:0] q, data);
               reg [7:0] count;
               reg [7:0] ram [0:1];
               initial begin
                   count = 8'd42;
                   ram[0] = 8'd91;
                   ram[1] = 8'd17;
               end
               always @(posedge clk) if (en) begin
                   count <= count + 8'd1;
                   ram[addr] <= count;
               end
               assign q = count;
               assign data = ram[addr];
           endmodule
           module Top(input clk, input en, input addr, output [7:0] p, q, x, y);
               Cell first(.clk(clk), .en(en), .addr(addr), .q(p), .data(x));
               Cell second(.clk(clk), .en(~en), .addr(addr), .q(q), .data(y));
           endmodule"#,
        &[
            ("addr", 1),
            ("tick", 0),
            ("addr", 0),
            ("en", 1),
            ("tick", 0),
            ("addr", 1),
        ],
    );
}

#[test]
fn widened_and_mixed_arithmetic_matches_scalar() {
    compare(
        r#"module Top(input [3:0] a, input [3:0] b, input signed [3:0] s,
                      output [7:0] sum, product, mixed, shifted, inv, cmp);
               assign sum = a + b;
               assign product = s * s;
               assign mixed = s + {a,b};
               assign shifted = (a + b) >> 1;
               assign inv = ~a;
               assign cmp = s < 0;
           endmodule"#,
        &[
            ("a", 15),
            ("b", 14),
            ("s", 9),
            ("tick", 0),
            ("s", 1),
            ("b", 0),
        ],
    );
}

#[test]
fn post_commit_async_reset_reaches_direct_register_aliases() {
    compare(
        r#"module Top(input clk, arm, gate, output [7:0] q);
               reg armed;
               wire rst;
               reg [7:0] value;
               always @(posedge clk) armed <= arm;
               assign rst = armed & gate;
               always @(posedge clk or posedge rst)
                   if (rst) value <= 8'd31; else value <= value + 8'd1;
               assign q = value;
           endmodule"#,
        &[
            ("gate", 1),
            ("arm", 1),
            ("tick", 0),
            ("gate", 0),
            ("tick", 0),
        ],
    );
}

const MEMORY_SWAP: &str = r#"
    module Top(input clk, input overwrite, output [7:0] a, b);
        reg [7:0] ram [0:1];
        initial begin
            ram[0] = 8'd17;
            ram[1] = 8'd42;
        end
        always @(posedge clk) begin
            ram[0] <= ram[1];
            ram[1] <= ram[0];
            if (overwrite) ram[1] <= 8'd9;
        end
        assign a = ram[0];
        assign b = ram[1];
    endmodule
"#;

#[test]
fn nonblocking_memory_writes_read_old_values_and_commit_in_order() {
    compare(
        MEMORY_SWAP,
        &[
            ("tick", 0),
            ("tick", 0),
            ("overwrite", 1),
            ("tick", 0),
            ("overwrite", 0),
            ("tick", 0),
        ],
    );
}

#[cfg(feature = "jit")]
#[test]
fn vector_jit_memory_writes_read_old_values_in_each_lane() {
    let imported = import_sv(MEMORY_SWAP, Some("Top")).unwrap();
    let design = compile(&imported.design).unwrap();
    let program = lower_to_packed_program(&design, "Top").unwrap();
    let machine = lower_to_machine_program(&program);
    let signal = |name| {
        program
            .signal_index(imported.design.find_signal("Top", name).unwrap())
            .unwrap()
    };
    let mut sim = rrtl_sim_ir::jit::SimdJitSimulator::compile_lanes(&machine, 19).unwrap();
    for lane in 0..19 {
        sim.set_signal(lane, signal("overwrite"), (lane & 1) as u32);
    }
    sim.tick();
    for lane in 0..19 {
        assert_eq!(sim.get_signal(lane, signal("a")), 42);
        assert_eq!(
            sim.get_signal(lane, signal("b")),
            if lane & 1 == 0 { 17 } else { 9 }
        );
        sim.set_signal(lane, signal("overwrite"), 0);
    }
    sim.tick();
    for lane in 0..19 {
        assert_eq!(
            sim.get_signal(lane, signal("a")),
            if lane & 1 == 0 { 17 } else { 9 }
        );
        assert_eq!(sim.get_signal(lane, signal("b")), 42);
    }
}

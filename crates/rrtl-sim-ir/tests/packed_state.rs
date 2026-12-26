use rrtl_core::{compile, Simulator};
use rrtl_sim_ir::bitparallel::BitParallelSimulator;
use rrtl_sim_ir::bitslice::BitSliceSimulator;
use rrtl_sim_ir::{
    lower_to_machine_program, lower_to_packed_program, slice_present, PackedProgram,
    SimdCpuSimulator,
};
use rrtl_sv_frontend::import_sv;

fn program(src: &str) -> PackedProgram {
    let imported = import_sv(src, Some("Top")).unwrap();
    let design = compile(&imported.design).unwrap();
    lower_to_packed_program(&design, "Top").unwrap()
}

fn index(program: &PackedProgram, name: &str) -> usize {
    let full = format!("{}.{name}", program.top);
    program
        .signals
        .iter()
        .position(|s| s.name == full)
        .unwrap_or_else(|| panic!("missing {full}"))
}

#[test]
fn initialized_gate_and_bit_slice_lanes_including_partial_last_group() {
    let program = program(
        r#"module Top(input clk, output q);
              reg value;
              initial value = 1'b1;
              always @(posedge clk) value <= ~value;
              assign q = value;
           endmodule"#,
    );
    let machine = lower_to_machine_program(&program);
    let reg = index(&program, "value");
    let q = index(&program, "q");
    let lanes = 131;
    let mut gates = BitParallelSimulator::new(&machine, lanes).unwrap();
    let mut slices = BitSliceSimulator::new(&machine, lanes).unwrap();
    #[cfg(feature = "jit")]
    let mut gate_jit =
        rrtl_sim_ir::jit::BitParallelJitSimulator::compile_lanes(&machine, lanes).unwrap();
    #[cfg(feature = "jit")]
    let mut vectors = rrtl_sim_ir::jit::SimdJitSimulator::compile_lanes(&machine, lanes).unwrap();
    #[cfg(feature = "aot")]
    let mut gate_c =
        rrtl_sim_ir::bitparallel::BitParallelAot::compile_lanes(&machine, lanes).unwrap();
    #[cfg(feature = "aot")]
    let mut slice_c = rrtl_sim_ir::bitslice::BitSliceAot::compile_lanes(&machine, lanes).unwrap();
    #[cfg(feature = "aot")]
    let mut linear = rrtl_sim_ir::linear_aot::LinearAot::compile(&program, lanes).unwrap();

    for cycle in 0..4 {
        let expected = cycle % 2 == 0;
        for lane in 0..lanes {
            for signal in [reg, q] {
                assert_eq!(gates.get_signal(signal, lane), expected);
                assert_eq!(slices.get_signal(signal, lane), expected as u128);
                #[cfg(feature = "jit")]
                {
                    assert_eq!(
                        gate_jit.get_signal(lane, signal),
                        expected,
                        "gate JIT, {cycle} {lane} {signal}"
                    );
                    assert_eq!(
                        vectors.get_signal(lane, signal),
                        expected as u32,
                        "SIMD JIT, {cycle} {lane} {signal}"
                    );
                }
                #[cfg(feature = "aot")]
                {
                    assert_eq!(gate_c.get_signal(lane, signal), expected);
                    assert_eq!(slice_c.get_signal(signal, lane), expected as u128);
                }
            }
            #[cfg(feature = "aot")]
            assert_eq!(linear.get_signal(reg, lane), expected as u128);
        }
        gates.tick();
        slices.tick();
        #[cfg(feature = "jit")]
        {
            gate_jit.tick();
            vectors.tick();
        }
        #[cfg(feature = "aot")]
        {
            gate_c.tick();
            slice_c.tick();
            linear.tick();
        }
    }
}

#[test]
fn bit_slice_packets_follow_wire_dependencies() {
    let program = program(
        r#"module Top(input clk, input [7:0] a, output [7:0] q, doubled);
               wire [7:0] inv;
               wire [7:0] sum;
               reg [7:0] value;
               assign inv = ~a;
               assign sum = inv + 8'd5;
               always @(posedge clk) value <= sum;
               assign q = value;
               assign doubled = q + q;
           endmodule"#,
    );
    let machine = lower_to_machine_program(&program);
    let mut sim = BitSliceSimulator::new(&machine, 3).unwrap();
    #[cfg(feature = "aot")]
    let mut aot = rrtl_sim_ir::bitslice::BitSliceAot::compile_lanes(&machine, 3).unwrap();
    for a in [0u8, 8, 127, 255] {
        let expected = (!a).wrapping_add(5);
        sim.set_signal(index(&program, "a"), 2, a.into());
        sim.tick();
        #[cfg(feature = "aot")]
        {
            aot.set_signal(index(&program, "a"), 2, a.into());
            aot.tick();
        }
        for (port, value) in [("q", expected), ("doubled", expected.wrapping_mul(2))] {
            assert_eq!(sim.get_signal(index(&program, port), 2), u128::from(value));
            #[cfg(feature = "aot")]
            assert_eq!(aot.get_signal(index(&program, port), 2), u128::from(value));
        }
    }
}

#[test]
fn deasserted_async_reset_holds_current_value_until_capture() {
    let program = program(
        r#"module Top(input clk, rst, output q);
              reg value;
              always @(posedge clk or posedge rst)
                  if (rst) value <= 1'b1; else value <= ~value;
              assign q = value;
           endmodule"#,
    );
    let machine = lower_to_machine_program(&program);
    let mut gates = BitParallelSimulator::new(&machine, 1).unwrap();
    let mut slices = BitSliceSimulator::new(&machine, 1).unwrap();
    for (rst, expected) in [(true, true), (false, false), (false, true), (false, false)] {
        gates.set_signal(index(&program, "rst"), 0, rst);
        slices.set_signal(index(&program, "rst"), 0, rst as u128);
        gates.tick();
        slices.tick();
        assert_eq!(gates.get_signal(index(&program, "q"), 0), expected);
        assert_eq!(slices.get_signal(index(&program, "q"), 0), expected as u128);
    }
}

#[test]
fn child_clocks_drive_registers_and_memories_through_slices() {
    let src = r#"module Cell(input clk, input [7:0] d, output [7:0] q, r);
                     reg [7:0] value;
                     reg [7:0] mem [0:1];
                     initial begin value = 8'd7; mem[0] = 8'd9; end
                     always @(posedge clk) begin
                         value <= d;
                         mem[0] <= value;
                     end
                     assign q = value;
                     assign r = mem[0];
                 endmodule
                 module Top(input fast, slow, input [7:0] d, output [7:0] a,b,c,e);
                     Cell x(.clk(fast),.d(d),.q(a),.r(b));
                     Cell y(.clk(slow),.d(d),.q(c),.r(e));
                 endmodule"#;
    let imported = import_sv(src, Some("Top")).unwrap();
    let signal = |name| imported.design.find_signal("Top", name).unwrap();
    let original = lower_to_packed_program(&compile(&imported.design).unwrap(), "Top").unwrap();
    let slice = slice_present(
        &original,
        &vec![true; original.signals.len()],
        &[true, true],
    )
    .unwrap();
    for program in [&original, &slice.program] {
        let mut scalar = Simulator::new(&imported.design, "Top").unwrap();
        let mut simd = SimdCpuSimulator::new(program.clone(), 2).unwrap();
        #[cfg(any(feature = "jit", feature = "aot"))]
        let machine = lower_to_machine_program(program);
        #[cfg(feature = "jit")]
        let mut jit = rrtl_sim_ir::jit::JitSimulator::compile(&machine).unwrap();
        #[cfg(feature = "aot")]
        let mut aot = rrtl_sim_ir::aot::AotSimulator::compile(&machine).unwrap();
        for (clocks, data, expected) in [
            (vec![], 10, [7, 9, 7, 9]),
            (vec![signal("fast")], 11, [11, 7, 7, 9]),
            (vec![signal("slow")], 12, [11, 7, 12, 7]),
            (vec![signal("fast"), signal("slow")], 13, [13, 11, 13, 12]),
        ] {
            scalar.set(signal("d"), data);
            scalar.tick_clocked(&clocks).unwrap();
            simd.set_signal(signal("d"), &[data; 2]).unwrap();
            simd.tick_clocked(&clocks).unwrap();
            #[cfg(any(feature = "jit", feature = "aot"))]
            let active: Vec<usize> = clocks
                .iter()
                .map(|&s| program.signal_index(s).unwrap())
                .collect();
            #[cfg(feature = "jit")]
            {
                jit.set_signal_u128(index(program, "d"), data);
                jit.tick_clocked(&active);
            }
            #[cfg(feature = "aot")]
            {
                aot.set_signal_u128(index(program, "d"), data);
                aot.tick_clocked(&active);
            }
            for (name, value) in ["a", "b", "c", "e"].into_iter().zip(expected) {
                assert_eq!(
                    scalar.get(signal(name)),
                    value,
                    "scalar {name} with d={data}"
                );
                assert_eq!(
                    simd.get_signal(signal(name)).unwrap(),
                    [value; 2],
                    "simd {name} with d={data}"
                );
                #[cfg(feature = "jit")]
                assert_eq!(
                    jit.get_signal_u128(index(program, name)),
                    value,
                    "jit {name} with d={data}"
                );
                #[cfg(feature = "aot")]
                assert_eq!(
                    aot.get_signal_u128(index(program, name)),
                    value,
                    "aot {name} with d={data}"
                );
            }
        }
    }
}

#[cfg(feature = "jit")]
#[test]
fn vector_jit_initial_memory_and_wide_intermediates() {
    let program = program(
        r#"module Top(input clk, input [7:0] a, output [7:0] q, data, output carry);
               reg [7:0] ram [0:3];
               reg [7:0] value;
               initial begin
                   value = 8'd42;
                   ram[2] = 8'd156;
               end
               always @(posedge clk) begin
                   ram[2] <= a;
                   value <= ram[2];
               end
               assign data = ram[2];
               assign q = value;
               assign carry = (a + 9'd1) > 9'd255;
           endmodule"#,
    );
    let machine = lower_to_machine_program(&program);
    let mut sim = rrtl_sim_ir::jit::SimdJitSimulator::compile_lanes(&machine, 19).unwrap();
    let get = |name| index(&program, name);
    for lane in 0..19 {
        assert_eq!(sim.get_signal(lane, get("q")), 42);
        assert_eq!(sim.get_signal(lane, get("data")), 156);
        sim.set_signal(lane, get("a"), 255 - lane as u32);
    }
    sim.tick();
    for lane in 0..19 {
        assert_eq!(sim.get_signal(lane, get("q")), 156);
        assert_eq!(sim.get_signal(lane, get("data")), 255 - lane as u32);
        assert_eq!(sim.get_signal(lane, get("carry")), u32::from(lane == 0));
    }
    sim.tick_many(2);
    for lane in 0..19 {
        assert_eq!(sim.get_signal(lane, get("q")), 255 - lane as u32);
    }
}

#[test]
fn packed_memory_rejects_writes_from_different_clock_domains() {
    let src = r#"module Top(input fast, slow, input [7:0] a, b, output [7:0] x, y);
                     reg [7:0] mem [0:1];
                     always @(posedge fast) mem[0] <= a;
                     always @(posedge slow) mem[1] <= b;
                     assign x = mem[0];
                     assign y = mem[1];
                 endmodule"#;
    let imported = import_sv(src, Some("Top")).unwrap();
    let design = compile(&imported.design).unwrap();
    let error = lower_to_packed_program(&design, "Top").unwrap_err();
    assert!(
        error.to_string().contains("E_SIM_IR_MEMORY_CLOCKS"),
        "{error}"
    );
}

#[test]
fn slot_reuse_preserves_signs_and_generated_locals() {
    use rrtl_sim_ir::gpu_codegen::{emit_kernel, Flavor};
    use rrtl_sim_ir::{slot_allocate_program, specialize_program};

    let program = program(
        r#"module Top(input signed [3:0] a, input signed [11:0] b,
              output signed [31:0] x, y);
              assign x = a;
              assign y = x + b;
            endmodule"#,
    );
    let plain = lower_to_machine_program(&program);
    let (compact, stats) = slot_allocate_program(&plain);
    assert!(stats.slots_after < stats.slots_before);
    assert!(compact.streams.comb.reuses_value_ids());
    assert_eq!(slot_allocate_program(&compact).0, compact);
    assert_eq!(specialize_program(&compact).0, specialize_program(&plain).0);

    for flavor in [Flavor::OpenCl, Flavor::Cuda] {
        assert_eq!(
            emit_kernel(&compact, flavor).unwrap(),
            emit_kernel(&plain, flavor).unwrap()
        );
    }
    #[cfg(feature = "aot")]
    {
        use rrtl_sim_ir::aot::AotSimulator;
        let mut sim = AotSimulator::compile(&compact).unwrap();
        for (a, b, x, y) in [(8, 4095, 0xffff_fff8, 0xffff_fff7), (7, 2047, 7, 2054)] {
            sim.set_signal(index(&program, "a"), a);
            sim.set_signal(index(&program, "b"), b);
            sim.tick();
            assert_eq!(sim.get_signal(index(&program, "x")), x);
            assert_eq!(sim.get_signal(index(&program, "y")), y);
        }
    }
}

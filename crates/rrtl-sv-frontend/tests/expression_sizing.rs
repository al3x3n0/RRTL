use rrtl_core::Simulator;
use rrtl_sv_frontend::import_sv;

#[test]
fn assignment_width_reaches_operators_but_stops_at_concat_and_casts() {
    let imported = import_sv(include_str!("fixtures/expression_sizing.sv"), None).unwrap();
    let signal = |name| imported.design.find_signal("sizing", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "sizing").unwrap();
    for a in 0u8..16 {
        for b in 0u8..16 {
            let s = ((a << 4) as i8) >> 4;
            let u = b.wrapping_mul(17);
            for (name, value) in [("a", a), ("b", b), ("s", a), ("u", u)] {
                sim.set(signal(name), value as u128);
            }
            for (name, expected) in [
                ("sum", a + b),
                ("diff", a.wrapping_sub(b)),
                ("product", a * b),
                ("neg", a.wrapping_neg()),
                ("inv", !a),
                ("lshift", a << 2),
                ("nested", (a + b) >> 1),
                ("cat", ((a + b) << 4) | (a.wrapping_sub(b) & 15)),
                ("mixed", a.wrapping_add(u)),
                ("pick", if a & 1 == 1 { a } else { u }),
                ("extend_s", s as u8),
                ("sprod", (s * s) as u8),
                ("lt", u8::from(a < u)),
                ("eq", u8::from(a == u)),
                ("cmp", u8::from(s < 0)),
                ("scmp", u8::from(s < 1)),
                ("bitfill", u8::from(a == 15)),
                ("cast_sum", (a + b) & 15),
            ] {
                assert_eq!(
                    sim.get(signal(name)),
                    u128::from(expected),
                    "{name} for a={a} b={b} s={s} u={u}"
                );
            }
        }
    }
}

#[test]
fn clocked_slice_and_memory_writes_use_the_destination_width() {
    let imported = import_sv(
        r#"
        module Store(input clk, input we, input [3:0] a, input [3:0] b,
                     output reg [7:0] q, output reg [11:0] r, output [7:0] data);
            reg [7:0] ram [0:1];
            always @(posedge clk) begin
                q <= a * b;
                r[9:2] <= a << 3;
                if (we) ram[1] <= a + b;
            end
            assign data = ram[1];
        endmodule
        "#,
        None,
    )
    .unwrap();
    let signal = |name| imported.design.find_signal("Store", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Store").unwrap();
    sim.set(signal("we"), 1);
    sim.set(signal("a"), 15);
    sim.set(signal("b"), 14);
    sim.tick();
    assert_eq!(sim.get(signal("q")), 210);
    assert_eq!(sim.get(signal("r")), 120 << 2);
    assert_eq!(sim.get(signal("data")), 29);
}

#[test]
fn signed_reductions_and_sized_literals_are_bit_patterns() {
    let imported = import_sv(
        r#"
        module Signed(input signed [3:0] s, output [7:0] extended, neg, magnitude,
                      output all_bits, any_bit, zero, eq, output [3:0] sub);
            assign extended = 4'shf;
            assign neg = -s;
            assign magnitude = (s < 0) ? -s : s;
            assign all_bits = &s;
            assign any_bit = |s;
            assign zero = !s;
            assign eq = (s == 4'shf);
            assign sub = 4'd3-4'd1;
        endmodule
        "#,
        None,
    )
    .unwrap();
    let signal = |name| imported.design.find_signal("Signed", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Signed").unwrap();
    sim.set(signal("s"), 15);
    for (name, expected) in [
        ("extended", 255),
        ("neg", 1),
        ("magnitude", 1),
        ("all_bits", 1),
        ("any_bit", 1),
        ("zero", 0),
        ("eq", 1),
        ("sub", 2),
    ] {
        assert_eq!(sim.get(signal(name)), expected, "{name}");
    }
}

#[test]
fn signed_shifts_keep_their_type_in_boolean_contexts() {
    let imported = import_sv(
        r#"module Test(input signed [3:0] a, input [31:0] n, output truth, all_bits,
                       output [7:0] shifted);
               assign truth = (a >>> n) ? 1'b1 : 1'b0;
               assign all_bits = &(a >>> n);
               assign shifted = a >>> n;
           endmodule"#,
        None,
    )
    .unwrap();
    let signal = |name| imported.design.find_signal("Test", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Test").unwrap();
    for a in -8i8..8 {
        sim.set(signal("a"), (a as u128) & 15);
        for n in [0, 1, 3, 4, 7, 8, 17, u32::MAX] {
            sim.set(signal("n"), n as u128);
            let shifted = a >> n.min(7);
            assert_eq!(sim.get(signal("shifted")), shifted as u8 as u128);
            assert_eq!(sim.get(signal("truth")), u128::from(shifted != 0));
            assert_eq!(sim.get(signal("all_bits")), u128::from(shifted == -1));
        }
    }
}

#[test]
fn assignment_boundaries_keep_carries_and_truncate_temporaries() {
    let imported = import_sv(
        r#"module Test(input clk, input [3:0] a, b, output reg carry, output reg [3:0] sum,
                       output reg [7:0] extended);
               reg [3:0] temp;
               always @(posedge clk) begin
                   {carry, sum} <= a + b;
                   temp = a + b;
                   extended <= temp;
               end
           endmodule"#,
        None,
    )
    .unwrap();
    let signal = |name| imported.design.find_signal("Test", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Test").unwrap();
    sim.set(signal("a"), 15);
    sim.set(signal("b"), 3);
    sim.tick();
    assert_eq!(sim.get(signal("carry")), 1);
    assert_eq!(sim.get(signal("sum")), 2);
    assert_eq!(sim.get(signal("extended")), 2);
}

#[test]
fn constant_expressions_match_runtime_sizing_at_initialization_and_reset() {
    let imported = import_sv(
        r#"module Test(input clk, rst, output reg [7:0] q, r, s, output [7:0] data);
               reg [7:0] ram [0:1];
               initial begin
                   q = 4'shf;
                   r = 4'd15 + 4'd3;
                   s = {4'd2 && 4'd1, 4'd0 || 4'd2, 2'd3 == 2'd3, 5'd5};
                   ram[0] = 4'sh9;
               end
               assign data = ram[0];
               always @(posedge clk) begin
                   if (rst) begin
                       q <= 4'sh9;
                       r <= 4'd15 + 4'd3;
                       s <= 4'd2 << 128;
                   end else begin
                       q <= 8'd0;
                       r <= 8'd0;
                       s <= 8'd0;
                   end
               end
           endmodule"#,
        None,
    )
    .unwrap();
    let signal = |name| imported.design.find_signal("Test", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Test").unwrap();
    assert_eq!(sim.get(signal("q")), 255);
    assert_eq!(sim.get(signal("r")), 18);
    assert_eq!(sim.get(signal("s")), 229);
    assert_eq!(sim.get(signal("data")), 249);
    sim.set(signal("rst"), 1);
    sim.tick();
    assert_eq!(sim.get(signal("q")), 249);
    assert_eq!(sim.get(signal("r")), 18);
    assert_eq!(sim.get(signal("s")), 0);
}

#[test]
fn case_uses_the_common_comparison_width_instead_of_truncating_labels() {
    let imported = import_sv(
        r#"module Test(input [3:0] x, input signed [3:0] y, output reg wide, neg, ones);
              always @* begin
                  case (x)
                    8'h10: wide = 1;
                    default: wide = 0;
                  endcase
                  case (y)
                    -1: neg = 1;
                    default: neg = 0;
                  endcase
                  case (x)
                    '1: ones = 1;
                    default: ones = 0;
                  endcase
              end
           endmodule"#,
        None,
    )
    .unwrap();
    let signal = |name| imported.design.find_signal("Test", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Test").unwrap();
    for bits in 0..16 {
        sim.set(signal("x"), bits);
        sim.set(signal("y"), bits);
        assert_eq!(sim.get(signal("wide")), 0);
        assert_eq!(sim.get(signal("neg")), u128::from(bits == 15));
        assert_eq!(sim.get(signal("ones")), u128::from(bits == 15));
    }
}

#[test]
fn parameter_types_survive_elaboration_and_assignment() {
    let imported = import_sv(
        r#"
        package constants;
            localparam signed [3:0] NEG = 4'shf;
        endpackage
        module Top #(parameter [63:0] HIGH = 64'hfedcba98_76543210,
                     parameter signed [3:0] S = 4'she,
                     parameter [3:0] A = 8'hf3, B = '1)
                    (output [63:0] wide, output [7:0] neg, ext, pair, sum,
                     output lt, output [11:0] bits);
            localparam [7:0] SUM = 4'd15 + 4'd15;
            localparam NIBBLE = 4'hd;
            localparam integer MINUS = -1;
            assign wide = HIGH;
            assign neg = constants::NEG;
            assign ext = S;
            assign pair = {A, B};
            assign sum = SUM;
            assign lt = MINUS < 0;
            assign bits = {NIBBLE, A, B};
        endmodule
        "#,
        Some("Top"),
    )
    .unwrap();
    let sim = Simulator::new(&imported.design, "Top").unwrap();
    for (name, value) in [
        ("wide", 0xfedcba98_76543210u128),
        ("neg", 255),
        ("ext", 254),
        ("pair", 0x3f),
        ("sum", 30),
        ("lt", 1),
        ("bits", 0xd3f),
    ] {
        let signal = imported.design.find_signal("Top", name).unwrap();
        assert_eq!(sim.get(signal), value, "{name}");
    }
}

#[test]
fn parameter_override_identity_includes_width_and_signedness() {
    let imported = import_sv(
        r#"module Leaf #(parameter P = 0)(output [7:0] x);
               assign x = P;
           endmodule
           module Top(output [7:0] a, b, c, d);
               localparam signed [3:0] NEG = -1;
               Leaf #(.P(4'shf)) s (.x(a));
               Leaf #(.P(4'hf))  u (.x(b));
               Leaf #(8'shf)     w (.x(c));
               Leaf #(.P(NEG))   n (.x(d));
           endmodule"#,
        Some("Top"),
    )
    .unwrap();
    let sim = Simulator::new(&imported.design, "Top").unwrap();
    for (name, value) in [("a", 255), ("b", 15), ("c", 15), ("d", 255)] {
        let signal = imported.design.find_signal("Top", name).unwrap();
        assert_eq!(sim.get(signal), value, "{name}");
    }
}

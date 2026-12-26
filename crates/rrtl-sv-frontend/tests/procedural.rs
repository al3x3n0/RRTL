use rrtl_core::Simulator;
use rrtl_sv_frontend::import_sv;

#[test]
fn crc32_accumulates_all_eight_bits_of_each_byte() {
    let imported = import_sv(include_str!("../../../bench/sv/crc32.sv"), Some("crc32")).unwrap();
    let port = |name| imported.design.find_signal("crc32", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "crc32").unwrap();
    sim.set(port("rst"), 1);
    sim.tick();
    let mut expected = u32::MAX;
    assert_eq!(sim.get(port("crc")), u128::from(expected));
    sim.set(port("rst"), 0);
    for byte in 0..=255u32 {
        sim.set(port("din"), u128::from(byte));
        sim.tick();
        for bit in 0..8 {
            let feedback = ((expected >> 31) ^ (byte >> bit)) & 1;
            expected = (expected << 1) ^ (feedback * 0x04c1_1db7);
        }
        assert_eq!(sim.get(port("crc")), u128::from(expected), "byte {byte}");
    }
}

#[test]
fn clocked_blocking_outputs_change_only_on_an_edge() {
    let imported = import_sv(
        r#"module Top(input clk, input [3:0] d, output reg [3:0] q, sample);
            always @(posedge clk) begin
                q = d + 1;
                sample <= q;
                q = q + 2;
            end
        endmodule"#,
        None,
    )
    .unwrap();
    let port = |name| imported.design.find_signal("Top", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Top").unwrap();
    sim.set(port("d"), 14);
    assert_eq!(sim.get(port("q")), 0);
    sim.tick();
    sim.set(port("d"), 7);
    assert_eq!(sim.get(port("sample")), 15);
    assert_eq!(sim.get(port("q")), 1);
    sim.tick();
    assert_eq!(sim.get(port("sample")), 8);
    assert_eq!(sim.get(port("q")), 10);
}

#[test]
fn blocking_slices_branches_and_swaps_use_the_previous_statement() {
    for block in ["always @(*)", "always @(posedge clk)"] {
        let src = format!(
            r#"module Top(input clk, input [7:0] d, input [1:0] sel,
                            output reg [7:0] y);
            reg [3:0] a, b;
            {block} begin
                {{a, b}} = d;
                {{a, b}} = {{b, a}};
                a[1:0] = b[3:2];
                if (a[0]) b = b + 1;
                casez (sel)
                    2'b1?: a = a + b;
                    2'b11: a = 0;
                    default: a = a - b;
                endcase
                y = {{a, b}};
            end
        endmodule"#
        );
        let imported = import_sv(&src, None).unwrap();
        let port = |name| imported.design.find_signal("Top", name).unwrap();
        let mut sim = Simulator::new(&imported.design, "Top").unwrap();
        for d in 0..=255u128 {
            for sel in 0..4 {
                sim.set(port("d"), d);
                sim.set(port("sel"), sel);
                sim.tick();
                let a = (d & 12) | (d >> 6);
                let b = ((d >> 4) + (a & 1)) & 15;
                let a = if sel & 2 != 0 {
                    a + b
                } else {
                    a.wrapping_sub(b)
                } & 15;
                assert_eq!(sim.get(port("y")), (a << 4) | b, "{block} d={d} sel={sel}");
            }
        }
    }
}

#[test]
fn constant_if_branch_does_not_override_later_updates_or_enable_other_writes() {
    let imported = import_sv(
        r#"module Top(input clk, input sel, input last, input [7:0] d,
                      output reg [7:0] a, b, output [7:0] data);
            reg [7:0] mem [0:1];
            always @(posedge clk) begin
                if (sel) a <= 7;
                else begin
                    b <= d;
                    mem[0] <= d;
                end
                if (last) a <= 11;
            end
            assign data = mem[0];
        endmodule"#,
        None,
    )
    .unwrap();
    let port = |name| imported.design.find_signal("Top", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Top").unwrap();
    sim.set(port("d"), 31);
    sim.tick();
    sim.set(port("d"), 44);
    sim.set(port("sel"), 1);
    sim.set(port("last"), 1);
    sim.tick();
    assert_eq!(sim.get(port("a")), 11);
    assert_eq!(sim.get(port("b")), 31);
    assert_eq!(sim.get(port("data")), 31);
}

#[test]
fn overlapping_case_labels_select_only_the_first_memory_write() {
    let imported = import_sv(
        r#"module Top(input clk, input [1:0] sel, output [7:0] y);
            reg [7:0] mem [0:1];
            always @(posedge clk) casez (sel)
                2'b1?: mem[0] <= 9;
                2'b11: mem[0] <= 3;
                default: mem[0] <= 1;
            endcase
            assign y = mem[0];
        endmodule"#,
        None,
    )
    .unwrap();
    let port = |name| imported.design.find_signal("Top", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Top").unwrap();
    for sel in 0..4u128 {
        sim.set(port("sel"), sel);
        sim.tick();
        assert_eq!(sim.get(port("y")), if sel & 2 != 0 { 9 } else { 1 });
    }
}

#[test]
fn pending_slice_updates_win_after_blocking_writes() {
    let imported = import_sv(
        r#"module Top(input clk, input [7:0] d, output reg [7:0] q, sample);
            always @(posedge clk) begin
                q[3:0] <= d[7:4];
                q = d;
                sample <= q;
                q[1] <= 1'b1;
            end
        endmodule"#,
        None,
    )
    .unwrap();
    let port = |name| imported.design.find_signal("Top", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Top").unwrap();
    for d in [0x81u128, 0x3c, 0x43] {
        sim.set(port("d"), d);
        sim.tick();
        assert_eq!(sim.get(port("q")), (d & 0xf0) | (d >> 4) | 2);
        assert_eq!(sim.get(port("sample")), d);
    }
}

#[test]
fn incomplete_comb_case_does_not_invent_an_implicit_default() {
    // At sel=2 this needs latch storage. Treating the last arm as a default
    // would overwrite a previously selected zero with one.
    let source = r#"module Top(input [1:0] sel, output reg y);
        always @* case (sel)
            2'd0: y = 0;
            2'd1: y = 1;
        endcase
    endmodule"#;
    let err = import_sv(source, None)
        .err()
        .expect("incomplete case silently synthesized");
    assert!(err.diagnostics.iter().any(|d| d.code == "E_SV_LATCH"));
}

#[test]
fn complete_decoders_accept_unsized_labels_wildcards_and_full_case() {
    let source = r#"module Top(input [1:0] sel, output reg [1:0] ordinary,
                        output reg wildcard, output reg annotated);
        always @* case (sel)
            0: ordinary = 2;
            1: ordinary = 1;
            2, 3: ordinary = 3;
        endcase
        always @* casez (sel)
            2'b0?: wildcard = 1;
            2'b?1: wildcard = 0;
            2'b10: wildcard = 1;
        endcase
        always @* begin
            (* parallel_case, full_case *) case (sel)
                0: annotated = 0;
                1, 2: annotated = 1;
            endcase
        end
    endmodule"#;
    let imported = import_sv(source, None).unwrap();
    let port = |name| imported.design.find_signal("Top", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Top").unwrap();
    for sel in 0..4 {
        sim.set(port("sel"), sel);
        assert_eq!(sim.get(port("ordinary")), [2, 1, 3, 3][sel as usize]);
        assert_eq!(sim.get(port("wildcard")), u128::from(sel < 3));
        if sel != 3 {
            assert_eq!(sim.get(port("annotated")), u128::from(sel != 0));
        }
    }
}

#[test]
fn conditional_slices_need_defaults_for_each_written_bit() {
    for stmt in [
        "if (sel) y[0] = 1; else y[1] = 1;",
        "y[1] = 0; if (sel) y[0] = 1;",
        "case (sel) 0: y = 0; default: y[1] = 1; endcase",
    ] {
        let src = format!(
            "module Top(input sel, output reg [1:0] y); always @* begin {stmt} end endmodule"
        );
        let report = import_sv(&src, None)
            .err()
            .unwrap_or_else(|| panic!("accepted a latch in {stmt}"));
        assert!(report.diagnostics.iter().any(|e| e.code == "E_SV_LATCH"));
    }
}

#[test]
fn complete_slice_writes_and_overridden_branches_do_not_infer_latches() {
    let source = r#"module Top(input sel, output reg [1:0] y, z, w);
        always @* begin
            if (sel) y[1] = 1; else y[1] = 0;
            y[0] = !sel;
            z = 2;
            if (sel) z[0] = 1;
            case (sel) 0: w = 3; endcase
            w = y;
        end
    endmodule"#;
    let imported = import_sv(source, None).unwrap();
    let port = |name| imported.design.find_signal("Top", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "Top").unwrap();
    for sel in [0, 1, 0] {
        sim.set(port("sel"), sel);
        assert_eq!(sim.get(port("y")), 1 + sel);
        assert_eq!(sim.get(port("z")), 2 + sel);
        assert_eq!(sim.get(port("w")), 1 + sel);
    }
}

#[test]
fn high_slices_of_wide_buses_have_independent_write_coverage() {
    // Import and structural checking also support wider buses than the
    // scalar simulator can store in a single u128.
    let src = r#"module Top(input sel, input [79:0] data, output reg [159:0] y);
        always @* begin
            y[79:0] = data;
            if (sel) y[159:80] = data; else y[159:80] = ~data;
        end
    endmodule"#;
    let imported = import_sv(src, None).unwrap();
    rrtl_core::compile(&imported.design).unwrap();
    let incomplete = src.replace("else y[159:80]", "else y[158:80]");
    let report = import_sv(&incomplete, None)
        .err()
        .expect("bit 159 is conditional");
    assert!(report.diagnostics.iter().any(|e| e.code == "E_SV_LATCH"));
}

#[test]
fn out_of_range_writes_report_a_diagnostic_instead_of_wrapping() {
    for select in ["[32'hffff_ffff]", "[32'hffff_ffff:0]", "[4:3]"] {
        let src = format!(
            "module Top(output reg [3:0] y); always @* begin y = 0; y{select} = 1; end endmodule"
        );
        let report = import_sv(&src, None)
            .err()
            .expect("invalid select accepted");
        assert!(
            report.diagnostics.iter().any(|e| e.code == "E_SV_LVALUE"),
            "{select}: {report:?}"
        );
    }
}

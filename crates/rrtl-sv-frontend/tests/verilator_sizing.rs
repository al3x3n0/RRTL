use rrtl_core::Simulator;
use rrtl_sv_frontend::import_sv;
use std::{fs, process::Command};

const DESIGN: &str = include_str!("fixtures/expression_sizing.sv");
const OUTPUTS: [&str; 18] = [
    "sum", "diff", "product", "neg", "inv", "lshift", "nested", "cat", "mixed", "pick", "extend_s",
    "sprod", "lt", "eq", "cmp", "scmp", "bitfill", "cast_sum",
];

#[test]
#[ignore = "requires Verilator, make and a C++ compiler"]
fn assignment_sizing_matches_verilator() {
    let print_outputs = OUTPUTS
        .iter()
        .map(|name| format!(r#"std::printf("%u\n", unsigned(top.{name}));"#))
        .collect::<Vec<_>>()
        .join("\n");
    let harness = format!(
        r#"
#include "Vsizing.h"
#include <cstdio>

int main() {{
    Vsizing top;
    for (unsigned a = 0; a < 16; ++a) {{
        for (unsigned b = 0; b < 16; ++b) {{
            top.a = a;
            top.b = b;
            top.s = a;
            top.u = b * 17;
            top.eval();
            {print_outputs}
        }}
    }}
    top.final();
}}
"#
    );
    let stdout = verilator("sizing", DESIGN, &harness);
    let mut reference = stdout.lines();

    let imported = import_sv(DESIGN, None).unwrap();
    let signal = |name| imported.design.find_signal("sizing", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "sizing").unwrap();
    for a in 0..16 {
        for b in 0..16 {
            for (name, value) in [("a", a), ("b", b), ("s", a), ("u", b * 17)] {
                sim.set(signal(name), value);
            }
            for name in OUTPUTS {
                let expected = reference.next().unwrap().parse::<u128>().unwrap();
                assert_eq!(sim.get(signal(name)), expected, "{name} for a={a} b={b}");
            }
        }
    }
    assert!(reference.next().is_none(), "unexpected extra output");
}

#[test]
#[ignore = "requires Verilator, make and a C++ compiler"]
fn crc32_byte_updates_match_verilator() {
    let source = include_str!("../../../bench/sv/crc32.sv");
    let stdout = verilator(
        "crc32",
        source,
        r#"
#include "Vcrc32.h"
#include <cstdio>

int main() {
    Vcrc32 top;
    for (int step = -1; step < 256; ++step) {
        top.rst = step < 0;
        top.din = step < 0 ? 0 : step;
        top.clk = 0;
        top.eval();
        top.clk = 1;
        top.eval();
        std::printf("%u\n", unsigned(top.crc));
    }
    top.final();
}
"#,
    );
    let imported = import_sv(source, Some("crc32")).unwrap();
    let port = |name| imported.design.find_signal("crc32", name).unwrap();
    let mut sim = Simulator::new(&imported.design, "crc32").unwrap();
    let mut reference = stdout.lines();
    for step in -1i32..256 {
        sim.set(port("rst"), u128::from(step < 0));
        sim.set(port("din"), step.max(0) as u128);
        sim.tick();
        let expected = reference.next().unwrap().parse::<u128>().unwrap();
        assert_eq!(sim.get(port("crc")), expected, "step {step}");
    }
    assert!(reference.next().is_none());
}

fn verilator(name: &str, source: &str, harness: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("design.sv"), source).unwrap();
    fs::write(dir.path().join("compare.cpp"), harness).unwrap();
    // Width warnings are expected here. Several expressions intentionally
    // rely on context-dependent sizing.
    let build = Command::new("verilator")
        .current_dir(dir.path())
        .args([
            "--cc",
            "--exe",
            "--build",
            "-j",
            "1",
            "--top-module",
            name,
            "-Wno-fatal",
            "design.sv",
            "compare.cpp",
        ])
        .output()
        .expect("failed to invoke Verilator");
    assert!(build.status.success(), "Verilator build failed: {build:?}");
    let run = Command::new(dir.path().join(format!("obj_dir/V{name}")))
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert!(run.status.success(), "reference run failed: {run:?}");
    String::from_utf8(run.stdout).unwrap()
}

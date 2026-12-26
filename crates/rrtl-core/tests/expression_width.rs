use rrtl_core::{concat, lit_s, mux, sext, sint, uint, zext, Design, Simulator};

#[test]
fn nested_operations_discard_carry_borrow_and_complement_bits() {
    let mut design = Design::new();
    let mut m = design.module("Bounds");
    let a = m.input("a", uint(4));
    let b = m.input("b", uint(4));
    let sum = m.output("sum", uint(8));
    let diff = m.output("diff", uint(8));
    let product = m.output("product", uint(8));
    let packed = m.output("packed", uint(8));
    let overflow = m.output("overflow", uint(1));
    let inverted = m.output("inverted", uint(1));
    let chosen = m.output("chosen", uint(4));
    m.assign(sum, zext(a + b, 8));
    m.assign(diff, zext(a - b, 8));
    m.assign(product, zext(a * b, 8));
    m.assign(packed, concat(vec![a.value(), !b.value()]));
    m.assign(overflow, (a + b).lt_expr(a));
    m.assign(inverted, (!a.value()).eq_expr(b));
    m.assign(chosen, mux(!a.value().slice(0, 1), a, b));

    let mut sim = Simulator::new(&design, "Bounds").unwrap();
    for x in 0u128..16 {
        sim.set(a, x);
        for y in 0u128..16 {
            sim.set(b, y);
            assert_eq!(sim.get(sum), (x + y) & 15);
            assert_eq!(sim.get(diff), x.wrapping_sub(y) & 15);
            assert_eq!(sim.get(product), (x * y) & 15);
            assert_eq!(sim.get(packed), (x << 4) | (!y & 15));
            assert_eq!(sim.get(overflow), u128::from(x + y > 15));
            assert_eq!(sim.get(inverted), u128::from(x ^ y == 15));
            assert_eq!(sim.get(chosen), if x & 1 == 0 { x } else { y });
        }
    }
}

#[test]
fn signed_comparison_and_extension_at_the_127_bit_boundary() {
    let mut design = Design::new();
    let mut m = design.module("Wide");
    let x = m.input("x", sint(127));
    let negative = m.output("negative", uint(1));
    let extended = m.output("extended", sint(128));
    m.assign(negative, x.value().lt_expr(lit_s(0, 127)));
    m.assign(extended, sext(x, 128));
    let mut sim = Simulator::new(&design, "Wide").unwrap();
    for bits in [0, 1, (1 << 126) - 1, 1 << 126, (1 << 127) - 1] {
        sim.set(x, bits);
        assert_eq!(sim.get(negative), bits >> 126);
        assert_eq!(sim.get(extended), bits | ((bits >> 126) << 127));
    }
}

#[test]
fn explicit_edges_gate_child_assertions_and_cover_points() {
    let mut design = Design::new();
    let mut child = design.module("Child");
    let clk = child.input("clk", uint(1));
    let ok = child.input("ok", uint(1));
    child.assert_clocked("must_be_ok", clk, ok);
    child.cover_clocked("saw_ok", clk, ok);
    let mut top = design.module("Top");
    let slow = top.input("slow", uint(1));
    let fast = top.input("fast", uint(1));
    let d = top.input("d", uint(1));
    top.instance("child", "Child", [("clk", slow), ("ok", d)]);
    let mut sim = Simulator::new(&design, "Top").unwrap();
    sim.tick_clocked(&[fast]).unwrap();
    assert!(sim.tick_clocked(&[slow]).is_err());
    sim.set(d, 1);
    sim.tick_clocked(&[fast]).unwrap();
    assert_eq!(sim.cover_hits("Top.child.saw_ok"), 0);
    sim.tick_clocked(&[slow]).unwrap();
    assert_eq!(sim.cover_hits("Top.child.saw_ok"), 1);
    sim.tick_checked().unwrap();
    assert_eq!(sim.cover_hits("Top.child.saw_ok"), 2);
}

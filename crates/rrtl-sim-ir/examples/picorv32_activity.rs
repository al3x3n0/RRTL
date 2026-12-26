//! Activity profiler for picorv32: how idle is the design per cycle? Sizes the
//! activity-skipping prize before building the mechanism. Uses the existing
//! `activity::register_support` cone analysis + the real JIT execution (same
//! program/mem model as picorv32_bench), and reports:
//!   - register-count skip rate: mean fraction of register cones whose support
//!     leaves didn't change this cycle (so their next-state is provably stable),
//!   - leaf-weighted skip rate: the same weighted by cone leaf count (a rough
//!     work proxy), and the cone-size distribution (coarse vs fine cones).
//! Build: cargo run --release --features jit -p rrtl-sim-ir --example picorv32_activity -- [N]
#[path = "support/picorv32.rs"]
mod picorv32;
use rrtl_sim_ir::{activity::register_support, jit::JitSimulator as Simulator};

fn main() {
    let bench = picorv32::Bench::new(200_000);
    assert!(bench.cycles > 64, "need more than 64 cycles for warm-up");
    let supports = register_support(&bench.machine.source);

    // cone-size (leaf-count) distribution
    let total_leaves: usize = supports.iter().map(|s| s.support.len()).sum();
    let mem_cones = supports.iter().filter(|s| s.reads_memory).count();
    let mut sizes: Vec<usize> = supports.iter().map(|s| s.support.len()).collect();
    sizes.sort_unstable();
    let pct = |p: f64| {
        sizes
            .get(((sizes.len() as f64 * p) as usize).min(sizes.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0)
    };
    println!(
        "picorv32: {} register cones, {} leaf-edges total, avg {:.1} leaves/cone (median {}, p90 {}, max {}); {} cones read memory",
        supports.len(),
        total_leaves,
        total_leaves as f64 / supports.len().max(1) as f64,
        pct(0.5),
        pct(0.9),
        sizes.last().copied().unwrap_or(0),
        mem_cones,
    );

    // union of all leaves we must watch
    let mut leaves: Vec<usize> = supports
        .iter()
        .flat_map(|s| s.support.iter().copied())
        .collect();
    leaves.sort_unstable();
    leaves.dedup();

    let mut jit = Simulator::compile(&bench.machine).expect("jit compile");
    let mut prev_leaf = vec![0u64; leaves.len()];
    let mut changed = vec![false; leaves.len()];
    let mut active_cone_sum = 0.0f64; // register-count weighted
    let mut active_leaf_sum = 0.0f64; // leaf-count weighted
    let mut measured = 0usize;

    bench.drive(&mut jit, |jit, c| {
        changed.fill(false);
        for (k, &li) in leaves.iter().enumerate() {
            let v = jit.get_signal(li);
            if v != prev_leaf[k] {
                changed[k] = true;
                prev_leaf[k] = v;
            }
        }
        if c < 64 {
            return; // warm up past reset before measuring
        }
        // leaf index -> position in `leaves`
        let pos = |li: usize| leaves.binary_search(&li).unwrap();
        let mut active = 0usize;
        let mut active_leaves = 0usize;
        for s in &supports {
            let act = s.reads_memory || s.support.iter().any(|&li| changed[pos(li)]);
            if act {
                active += 1;
                active_leaves += s.support.len();
            }
        }
        active_cone_sum += active as f64 / supports.len().max(1) as f64;
        active_leaf_sum += active_leaves as f64 / total_leaves.max(1) as f64;
        measured += 1;
    });

    let act_cone = active_cone_sum / measured.max(1) as f64;
    let act_leaf = active_leaf_sum / measured.max(1) as f64;
    println!(
        "per-cycle ACTIVE: {:.1}% of cones ({:.1}% skippable), {:.1}% of leaf-work ({:.1}% skippable)",
        act_cone * 100.0,
        (1.0 - act_cone) * 100.0,
        act_leaf * 100.0,
        (1.0 - act_leaf) * 100.0,
    );
    println!(
        "  => structural ceiling on cone-skip ~{:.1}% of register cones idle/cycle (value-level ESSENT would be >=)",
        (1.0 - act_cone) * 100.0
    );
}

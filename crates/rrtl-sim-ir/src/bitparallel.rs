//! Bit-parallel gate-level batch engine.
//!
//! For a gate-level / boolean design (every signal 1 bit, every op bitwise), the
//! state of one signal across `L` lanes is `ceil(L/64)` u64 words — one bit per
//! lane. A gate then evaluates as a plain scalar bitwise op over those words, so
//! **one u64 op advances 64 independent lanes**. Compared with the SIMD vector
//! JIT's I8X16 layout (16 lanes per 128-bit register, each lane wasting 7/8 of a
//! byte on a 1-bit signal), this is ~8x the lane density with cheaper ops — the
//! classic logic-simulation bitwise-parallelism technique, applied to RRTL's
//! batch model. It targets the gate-level netlist regime (the huge-design /
//! Verilator-competition target).
//!
//! Scope: all signals/values are 1 bit; ops And/Or/Xor/Not/Mux/Signal/Lit;
//! registers with optional sync/async reset. Arithmetic, width ops, multi-bit
//! signals, and memories are rejected (use another engine, or a future
//! bit-sliced extension). [`BitParallelSimulator::new`] errors out on anything
//! out of scope so the caller can fall back.

use rrtl_ir::{Diagnostic, ErrorReport, ResetPolarity};

use crate::{
    PackedBlock, PackedEffect, PackedInstrKind, PackedMachineProgram, PackedReset, PackedValueId,
};

fn bp_err(msg: impl Into<String>) -> ErrorReport {
    ErrorReport::new(vec![Diagnostic::new("E_BITPARALLEL", msg)])
}

/// A boolean property over signals for an SVA-lite immediate assertion: the
/// property must hold (be TRUE) every cycle in every lane. Evaluated as pure
/// bitwise ops over the lane-packed signal words — moat-native, one pass per
/// assertion per tick, no per-cycle readback.
#[derive(Clone, Debug)]
pub enum AssertExpr {
    /// Signal (by state index) is high.
    Sig(usize),
    Const(bool),
    Not(Box<AssertExpr>),
    And(Box<AssertExpr>, Box<AssertExpr>),
    Or(Box<AssertExpr>, Box<AssertExpr>),
}

impl AssertExpr {
    pub fn sig(i: usize) -> Self {
        Self::Sig(i)
    }
    pub fn not(e: Self) -> Self {
        Self::Not(Box::new(e))
    }
    pub fn and(a: Self, b: Self) -> Self {
        Self::And(Box::new(a), Box::new(b))
    }
    pub fn or(a: Self, b: Self) -> Self {
        Self::Or(Box::new(a), Box::new(b))
    }
    /// `a → b` (¬a ∨ b) — the workhorse of temporal-free SVA.
    pub fn implies(a: Self, b: Self) -> Self {
        Self::or(Self::not(a), b)
    }
    /// Exactly one of `sigs` is high (one-hot). Empty/❨len 1❩ handled sanely.
    pub fn onehot(sigs: &[usize]) -> Self {
        if sigs.is_empty() {
            return Self::Const(false);
        }
        let at_least = sigs[1..].iter().fold(Self::Sig(sigs[0]), |acc, &s| Self::or(acc, Self::Sig(s)));
        let mut pairs: Option<Self> = None;
        for i in 0..sigs.len() {
            for j in (i + 1)..sigs.len() {
                let p = Self::and(Self::Sig(sigs[i]), Self::Sig(sigs[j]));
                pairs = Some(match pairs {
                    Some(acc) => Self::or(acc, p),
                    None => p,
                });
            }
        }
        let at_most = pairs.map(Self::not).unwrap_or(Self::Const(true));
        Self::and(at_least, at_most)
    }
}

/// One registered value-coverage group: which of the `2^|group|` values the
/// group of signals ever took, over any lane and cycle.
struct ValueCovState {
    group: Vec<usize>,
    seen: Vec<bool>,
}

/// One registered assertion's sticky per-lane state.
struct AssertState {
    name: String,
    prop: AssertExpr,
    /// Per-lane "ever violated" bit (lane-packed words) — `OR` over cycles.
    fired: Vec<u64>,
    /// First violating cycle per lane (`u64::MAX` = never).
    first: Vec<u64>,
}

/// A bit-parallel batch simulator: 64 lanes per u64 word, gates as bitwise ops.
pub struct BitParallelSimulator {
    /// Shared (Arc) so `settle`/`tick` can borrow the immutable stream schedule
    /// while mutating `self.state` — a refcount bump instead of a per-cycle deep
    /// clone of the whole packet vector.
    machine: std::sync::Arc<PackedMachineProgram>,
    lanes: usize,
    /// Words (u64) per signal = `ceil(lanes/64)`.
    words: usize,
    /// `num_signals * words` — signal `s` lane-words at `[s*words ..]`.
    state: Vec<u64>,
    num_signals: usize,
    /// Stuck-at forces `(signal, lane, value)` re-applied after each commit so the
    /// clamped value propagates through the settle — for per-lane fault injection.
    forces: Vec<(usize, usize, bool)>,
    /// Reusable per-cycle scratch (hoisted out of the hot loop so `settle`/`tick`
    /// don't malloc/free every cycle). `work` = value workspace; `commit_dst` /
    /// `commit_val` stage register next-states before the simultaneous commit.
    work: Vec<u64>,
    commit_dst: Vec<usize>,
    commit_val: Vec<u64>,
    /// Toggle-count instrumentation (activity / power). `tog_prev` shadows the
    /// last observed (post-settle) state; `tog_acc[sig]` accumulates the total
    /// bit transitions of `sig` summed over ALL lanes and all instrumented ticks
    /// — the moat-native aggregate: one lane-parallel `popcount` per signal-word
    /// per tick, no per-cycle readback. Off (empty) until `enable_toggle_counting`.
    tog_on: bool,
    tog_prev: Vec<u64>,
    tog_acc: Vec<u64>,
    /// SVA-lite immediate assertions (sticky per-lane), and the tick counter that
    /// timestamps their first violation.
    asserts: Vec<AssertState>,
    tick_count: u64,
    /// Toggle coverage: per-signal "was ever observed 0 / 1" over ANY lane and
    /// cycle (the union across the whole stimulus batch — batch closes coverage).
    /// A net is toggle-covered iff both are set. Off (empty) until enabled.
    cov_on: bool,
    cov_seen0: Vec<bool>,
    cov_seen1: Vec<bool>,
    /// MISR signature: a per-lane 64-bit multiple-input signature register that
    /// folds the observed signals each cycle (a Galois LFSR over GF(2⁶⁴), reduction
    /// poly x⁶⁴+x⁴+x³+x+1). Stored BIT-SLICED — `misr_sig[b*words + w]` holds bit
    /// `b` of every lane's signature — so the whole LFSR step is lane-parallel
    /// bitwise ops. Compresses the observed lane×time stream into one word per lane,
    /// read back once (not per cycle); a signature mismatch = the streams diverged.
    misr_on: bool,
    misr_obs: Vec<usize>,
    misr_sig: Vec<u64>,
    /// Value ("state") coverage groups: for a narrow set of signals (an FSM state
    /// register, an enum), which of its `2^k` values were reached across the batch.
    vcov: Vec<ValueCovState>,
}

impl BitParallelSimulator {
    /// Build for `lanes` independent instances, or error if the design is not a
    /// pure gate-level (all-1-bit, bitwise) design.
    pub fn new(machine: &PackedMachineProgram, lanes: usize) -> Result<Self, ErrorReport> {
        let num_signals = machine.source.signals.len();
        for s in &machine.source.signals {
            if s.layout.width != 1 {
                return Err(bp_err(format!(
                    "signal `{}` is {} bits — bit-parallel needs all 1-bit (gate-level) signals",
                    s.name, s.layout.width
                )));
            }
        }
        if !machine.source.memories.is_empty() {
            return Err(bp_err("memories are not supported by the bit-parallel engine"));
        }
        // Validate the op set across every stream.
        for blk in Self::streams(machine) {
            for pkt in &blk.packets {
                for instr in &pkt.instrs {
                    use PackedInstrKind::*;
                    match &instr.kind {
                        And(..) | Or(..) | Xor(..) | Not(..) | Mux { .. } | Signal(_) | Lit(_) => {}
                        other => {
                            return Err(bp_err(format!(
                                "op {:?} is not a gate-level bitwise op (bit-parallel scope)",
                                std::mem::discriminant(other)
                            )))
                        }
                    }
                }
                for eff in &pkt.effects {
                    if let PackedEffect::MemoryWrite { .. } = eff {
                        return Err(bp_err("memory writes are not supported by the bit-parallel engine"));
                    }
                }
            }
        }
        let words = lanes.div_ceil(64).max(1);
        let mut sim = Self {
            machine: std::sync::Arc::new(machine.clone()),
            lanes,
            words,
            state: vec![0u64; num_signals * words],
            num_signals,
            forces: Vec::new(),
            work: Vec::new(),
            commit_dst: Vec::new(),
            commit_val: Vec::new(),
            tog_on: false,
            tog_prev: Vec::new(),
            tog_acc: Vec::new(),
            asserts: Vec::new(),
            tick_count: 0,
            cov_on: false,
            cov_seen0: Vec::new(),
            cov_seen1: Vec::new(),
            misr_on: false,
            misr_obs: Vec::new(),
            misr_sig: Vec::new(),
            vcov: Vec::new(),
        };
        for &(idx, value) in &machine.source.initial.registers {
            sim.state[idx * words..(idx + 1) * words].fill(if value == 0 { 0 } else { u64::MAX });
        }
        sim.settle();
        Ok(sim)
    }

    /// Inject a stuck-at fault: clamp `signal` in `lane` to `value` every cycle
    /// (re-applied after commit so it propagates through the combinational logic).
    pub fn set_force(&mut self, signal: usize, lane: usize, value: bool) {
        self.forces.push((signal, lane, value));
    }
    pub fn clear_forces(&mut self) {
        self.forces.clear();
    }
    fn apply_forces(&mut self) {
        for i in 0..self.forces.len() {
            let (sig, lane, value) = self.forces[i];
            self.set_force_bit(sig, lane, value);
        }
    }
    /// Re-apply every force targeting `sig` (called after `sig` is (re)computed).
    fn clamp_signal(&mut self, sig: usize) {
        for i in 0..self.forces.len() {
            let (fs, lane, value) = self.forces[i];
            if fs == sig {
                self.set_force_bit(fs, lane, value);
            }
        }
    }
    #[inline]
    fn set_force_bit(&mut self, sig: usize, lane: usize, value: bool) {
        let (w, b) = (lane / 64, lane % 64);
        let slot = sig * self.words + w;
        if value {
            self.state[slot] |= 1u64 << b;
        } else {
            self.state[slot] &= !(1u64 << b);
        }
    }

    fn streams(machine: &PackedMachineProgram) -> [&PackedBlock; 4] {
        [
            &machine.streams.async_reset_comb,
            &machine.streams.comb,
            &machine.streams.tick_next,
            &machine.streams.tick_commit,
        ]
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Set signal `idx`'s bit for one `lane`.
    pub fn set_signal(&mut self, idx: usize, lane: usize, bit: bool) {
        let (w, b) = (lane / 64, lane % 64);
        let slot = idx * self.words + w;
        if bit {
            self.state[slot] |= 1u64 << b;
        } else {
            self.state[slot] &= !(1u64 << b);
        }
        if !self.machine.streams.async_reset_comb.packets.is_empty() {
            self.settle();
        }
    }

    /// Set signal `idx` to the same `bit` on every lane (broadcast).
    pub fn set_signal_all(&mut self, idx: usize, bit: bool) {
        let fill = if bit { u64::MAX } else { 0 };
        for w in 0..self.words {
            self.state[idx * self.words + w] = fill;
        }
        if !self.machine.streams.async_reset_comb.packets.is_empty() {
            self.settle();
        }
    }

    /// Read signal `idx`'s bit on one `lane`.
    pub fn get_signal(&self, idx: usize, lane: usize) -> bool {
        let (w, b) = (lane / 64, lane % 64);
        (self.state[idx * self.words + w] >> b) & 1 == 1
    }

    /// Evaluate a block into a fresh value workspace; returns the per-value-id
    /// word arrays so effects can read them.
    fn eval_block(&self, block: &PackedBlock, work: &mut Vec<u64>, _nvals: usize) {
        // `work` is nvals*words; value `v` at `[v*words ..]`.
        for pkt in &block.packets {
            self.eval_packet(pkt, work);
        }
    }

    /// Evaluate one packet's instructions into `work`. `Signal(s)` reads the
    /// CURRENT `self.state`, so callers that settle a multi-packet comb chain must
    /// apply each packet's stores before evaluating the next (the scheduler emits
    /// comb packets in topological order).
    fn eval_packet(&self, pkt: &crate::PackedMachinePacket, work: &mut [u64]) {
        for instr in &pkt.instrs {
            let d = instr.dst.0 * self.words;
            use PackedInstrKind::*;
            match &instr.kind {
                Signal(s) => {
                    let base = s * self.words;
                    work[d..d + self.words].copy_from_slice(&self.state[base..base + self.words]);
                }
                Lit(w) => {
                    // 1-bit literal: all-ones if bit 0 set, else all-zeros.
                    let fill = if w.first().copied().unwrap_or(0) & 1 == 1 { u64::MAX } else { 0 };
                    for k in 0..self.words {
                        work[d + k] = fill;
                    }
                }
                Not(a) => {
                    let a = a.0 * self.words;
                    for k in 0..self.words {
                        work[d + k] = !work[a + k];
                    }
                }
                And(a, b) => self.binop(work, d, a, b, |x, y| x & y),
                Or(a, b) => self.binop(work, d, a, b, |x, y| x | y),
                Xor(a, b) => self.binop(work, d, a, b, |x, y| x ^ y),
                Mux { cond, then_value, else_value } => {
                    let (c, t, e) = (cond.0 * self.words, then_value.0 * self.words, else_value.0 * self.words);
                    for k in 0..self.words {
                        let cw = work[c + k];
                        work[d + k] = (cw & work[t + k]) | (!cw & work[e + k]);
                    }
                }
                _ => unreachable!("validated in new()"),
            }
        }
    }

    #[inline]
    fn binop(
        &self,
        work: &mut [u64],
        d: usize,
        a: &PackedValueId,
        b: &PackedValueId,
        f: impl Fn(u64, u64) -> u64,
    ) {
        let (a, b) = (a.0 * self.words, b.0 * self.words);
        for k in 0..self.words {
            work[d + k] = f(work[a + k], work[b + k]);
        }
    }

    /// The per-lane "reset asserted" word for a reset (active-high = the signal;
    /// active-low = its complement).
    fn reset_asserted(&self, reset: &PackedReset, out: &mut [u64]) {
        let base = reset.signal * self.words;
        match reset.polarity {
            ResetPolarity::ActiveHigh => out.copy_from_slice(&self.state[base..base + self.words]),
            ResetPolarity::ActiveLow => {
                for k in 0..self.words {
                    out[k] = !self.state[base + k];
                }
            }
        }
    }

    fn nvals(block: &PackedBlock) -> usize {
        block
            .packets
            .iter()
            .flat_map(|p| p.instrs.iter())
            .map(|i| i.dst.0 + 1)
            .max()
            .unwrap_or(0)
    }

    /// Run combinational settle (async-reset-comb then comb), storing comb signals.
    fn settle(&mut self) {
        // Borrow the schedule via a cheap Arc clone (no per-cycle deep copy); the
        // local `m` keeps it alive independently of the `self.state` mutation.
        let m = self.machine.clone();
        // Reuse the scratch buffer across cycles (take it out so the closure body can
        // still touch `self.state`; put it back at the end).
        let mut work = std::mem::take(&mut self.work);
        for block in [&m.streams.async_reset_comb, &m.streams.comb] {
            let nvals = Self::nvals(block);
            work.clear();
            work.resize(nvals * self.words, 0);
            // Evaluate each packet then apply ITS stores before the next packet, so
            // a later packet's `Signal(wire)` sees the wire its predecessor stored
            // (multi-level comb-wire chains, e.g. from a gate netlist). Packets are
            // in topological order.
            for pkt in &block.packets {
                self.eval_packet(pkt, &mut work);
                for eff in &pkt.effects {
                    match eff {
                        PackedEffect::StoreSignal { dst, value } => {
                            let (d, v) = (dst * self.words, value.0 * self.words);
                            self.state[d..d + self.words].copy_from_slice(&work[v..v + self.words]);
                            // Re-clamp a stuck-at fault on this comb wire so it
                            // propagates instead of being recomputed away (a forced
                            // output that aliases a register is a comb-wire fault).
                            if !self.forces.is_empty() {
                                self.clamp_signal(*dst);
                            }
                        }
                        PackedEffect::CaptureReg { dst, reset, .. } => {
                            // An inactive asynchronous reset must hold the register.
                            if let Some(r) = reset {
                                let mut asserted = vec![0u64; self.words];
                                self.reset_asserted(r, &mut asserted);
                                let rv = if r.value.first().copied().unwrap_or(0) & 1 == 1 { u64::MAX } else { 0 };
                                let d = dst * self.words;
                                for k in 0..self.words {
                                    self.state[d + k] = (asserted[k] & rv) | (!asserted[k] & self.state[d + k]);
                                }
                                if !self.forces.is_empty() {
                                    self.clamp_signal(*dst);
                                }
                            }
                        }
                        PackedEffect::MemoryWrite { .. } => {}
                    }
                }
            }
        }
        self.work = work;
    }

    /// One clock tick: settle, capture register next-states, commit, settle.
    pub fn tick(&mut self) {
        self.settle();
        // Capture tick_next register next-states into a buffer (borrow via Arc, no
        // per-cycle deep clone of the block).
        let m = self.machine.clone();
        let block = &m.streams.tick_next;
        let nvals = Self::nvals(block);
        let mut work = std::mem::take(&mut self.work);
        work.clear();
        work.resize(nvals * self.words, 0);
        self.eval_block(block, &mut work, nvals);
        // Stage every register's post-reset next-state into flat reusable buffers
        // (parallel `commit_dst` / `commit_val`), computed from the CURRENT state so
        // the commit is simultaneous — no per-tick HashMap or per-reg Vec.
        let mut cdst = std::mem::take(&mut self.commit_dst);
        let mut cval = std::mem::take(&mut self.commit_val);
        cdst.clear();
        cval.clear();
        for pkt in &block.packets {
            for eff in &pkt.effects {
                if let PackedEffect::CaptureReg { dst, value, reset } = eff {
                    let v = value.0 * self.words;
                    let base = cval.len();
                    cval.extend_from_slice(&work[v..v + self.words]);
                    if let Some(r) = reset {
                        let mut asserted = vec![0u64; self.words];
                        self.reset_asserted(r, &mut asserted);
                        let rv = if r.value.first().copied().unwrap_or(0) & 1 == 1 { u64::MAX } else { 0 };
                        for k in 0..self.words {
                            cval[base + k] = (asserted[k] & rv) | (!asserted[k] & cval[base + k]);
                        }
                    }
                    cdst.push(*dst);
                }
            }
        }
        for (i, &dst) in cdst.iter().enumerate() {
            let d = dst * self.words;
            self.state[d..d + self.words].copy_from_slice(&cval[i * self.words..(i + 1) * self.words]);
        }
        self.work = work;
        self.commit_dst = cdst;
        self.commit_val = cval;
        // Re-clamp stuck-at faults over the freshly-committed registers, then let
        // the settle propagate them into the observable outputs.
        self.apply_forces();
        self.settle();
        if self.tog_on {
            self.accumulate_toggles();
        }
        if !self.asserts.is_empty() {
            self.check_assertions();
        }
        if self.cov_on {
            self.observe_coverage();
        }
        if self.misr_on {
            self.misr_step();
        }
        for id in 0..self.vcov.len() {
            self.observe_value_group(id);
        }
        self.tick_count += 1;
    }

    pub fn tick_many(&mut self, steps: usize) {
        for _ in 0..steps {
            self.tick();
        }
    }

    /// Start counting bit toggles (switching activity) for power/activity
    /// estimation. Transitions are measured on the observed (post-settle) state,
    /// against the state at the moment this is called — so the first instrumented
    /// tick counts toggles from here. Aggregate across lanes; O(signals·words) of
    /// added state, one `popcount` per signal-word per tick, zero readback.
    pub fn enable_toggle_counting(&mut self) {
        self.tog_prev = self.state.clone();
        self.tog_acc = vec![0u64; self.num_signals];
        self.tog_on = true;
    }
    /// Zero the accumulators and re-baseline the shadow to the current state
    /// (e.g. to measure a specific window after warm-up).
    pub fn reset_toggle_counts(&mut self) {
        self.tog_prev.copy_from_slice(&self.state);
        for a in &mut self.tog_acc {
            *a = 0;
        }
    }
    /// Total transitions of `sig` summed over all lanes and instrumented ticks.
    pub fn toggle_count(&self, sig: usize) -> u64 {
        self.tog_acc.get(sig).copied().unwrap_or(0)
    }
    /// Sum of all signals' toggle counts — the design's total switching activity.
    pub fn total_toggles(&self) -> u64 {
        self.tog_acc.iter().sum()
    }
    /// Accumulate this tick's per-signal toggles (`popcount` of `state ^ prev`
    /// across the lane words) and re-baseline the shadow. Disjoint field access
    /// (state read, prev read/write, acc write) — no aliasing.
    fn accumulate_toggles(&mut self) {
        let w = self.words;
        for sig in 0..self.num_signals {
            let base = sig * w;
            let mut t = 0u64;
            for k in 0..w {
                let d = self.state[base + k] ^ self.tog_prev[base + k];
                t += d.count_ones() as u64;
                self.tog_prev[base + k] = self.state[base + k];
            }
            self.tog_acc[sig] += t;
        }
    }

    /// Register an SVA-lite immediate assertion: `prop` must be TRUE every cycle
    /// in every lane. Checked after each tick's final settle; a violation sets a
    /// sticky per-lane flag and records the first violating cycle. Returns the
    /// assertion id. Moat-native: one bitwise pass over the property per tick, no
    /// per-cycle readback and no per-lane branching on the common (holds) path.
    pub fn add_assertion(&mut self, name: impl Into<String>, prop: AssertExpr) -> usize {
        let id = self.asserts.len();
        self.asserts.push(AssertState {
            name: name.into(),
            prop,
            fired: vec![0u64; self.words],
            first: vec![u64::MAX; self.lanes],
        });
        id
    }
    pub fn num_assertions(&self) -> usize {
        self.asserts.len()
    }
    pub fn assertion_name(&self, id: usize) -> &str {
        &self.asserts[id].name
    }
    /// Did assertion `id` ever fail in `lane`?
    pub fn assertion_fired(&self, id: usize, lane: usize) -> bool {
        let (w, b) = (lane / 64, lane % 64);
        (self.asserts[id].fired[w] >> b) & 1 == 1
    }
    /// The first cycle assertion `id` failed in `lane`, or `None` if it held.
    pub fn assertion_first_cycle(&self, id: usize, lane: usize) -> Option<u64> {
        let c = self.asserts[id].first[lane];
        (c != u64::MAX).then_some(c)
    }
    /// How many lanes ever violated assertion `id`.
    pub fn assertion_fail_lanes(&self, id: usize) -> usize {
        self.asserts[id].fired.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Valid-lane mask for lane-word `w` (padding lanes in the last partial word
    /// hold undefined state — mask them out so they can't raise false violations).
    fn lane_valid(&self, w: usize) -> u64 {
        let full = self.lanes / 64;
        if w < full {
            u64::MAX
        } else {
            let r = self.lanes % 64;
            if r == 0 {
                0
            } else {
                (1u64 << r) - 1
            }
        }
    }

    /// Evaluate an assertion property into `out` (per-lane bit = property holds).
    fn eval_assert(&self, e: &AssertExpr, out: &mut [u64]) {
        let w = self.words;
        match e {
            AssertExpr::Sig(s) => out.copy_from_slice(&self.state[s * w..s * w + w]),
            AssertExpr::Const(v) => out.fill(if *v { u64::MAX } else { 0 }),
            AssertExpr::Not(a) => {
                self.eval_assert(a, out);
                for x in out.iter_mut() {
                    *x = !*x;
                }
            }
            AssertExpr::And(a, b) => {
                self.eval_assert(a, out);
                let mut t = vec![0u64; w];
                self.eval_assert(b, &mut t);
                for k in 0..w {
                    out[k] &= t[k];
                }
            }
            AssertExpr::Or(a, b) => {
                self.eval_assert(a, out);
                let mut t = vec![0u64; w];
                self.eval_assert(b, &mut t);
                for k in 0..w {
                    out[k] |= t[k];
                }
            }
        }
    }

    fn check_assertions(&mut self) {
        let words = self.words;
        let cyc = self.tick_count;
        // Take the assertions out so the evaluator can borrow `self.state`.
        let mut asserts = std::mem::take(&mut self.asserts);
        let mut prop = vec![0u64; words];
        for a in &mut asserts {
            self.eval_assert(&a.prop, &mut prop);
            for k in 0..words {
                let viol = (!prop[k]) & self.lane_valid(k);
                let new = viol & !a.fired[k];
                a.fired[k] |= viol;
                if new != 0 {
                    let mut bits = new;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        let lane = k * 64 + b;
                        if lane < self.lanes {
                            a.first[lane] = cyc;
                        }
                        bits &= bits - 1;
                    }
                }
            }
        }
        self.asserts = asserts;
    }

    /// Start toggle-coverage tracking: for each net, record whether it is ever
    /// observed 0 and ever 1, over any lane and cycle. The current state seeds the
    /// observation (initial/reset values count as seen). A net is *toggle-covered*
    /// iff it took both values. Aggregate across lanes = the union of coverage over
    /// the whole stimulus batch, so more lanes close more coverage.
    pub fn enable_toggle_coverage(&mut self) {
        self.cov_seen0 = vec![false; self.num_signals];
        self.cov_seen1 = vec![false; self.num_signals];
        self.cov_on = true;
        self.observe_coverage();
    }
    /// Is `sig` toggle-covered (observed both 0 and 1)?
    pub fn signal_toggled(&self, sig: usize) -> bool {
        self.cov_seen0.get(sig).copied().unwrap_or(false) && self.cov_seen1.get(sig).copied().unwrap_or(false)
    }
    /// (covered nets, total nets) under toggle coverage.
    pub fn toggle_coverage(&self) -> (usize, usize) {
        let covered = (0..self.num_signals).filter(|&s| self.signal_toggled(s)).count();
        (covered, self.num_signals)
    }
    /// Net indices that never toggled (stuck at one value across the whole batch).
    pub fn uncovered_signals(&self) -> Vec<usize> {
        (0..self.num_signals).filter(|&s| !self.signal_toggled(s)).collect()
    }
    /// Fold this state into the seen-0 / seen-1 masks (one OR-reduction per signal
    /// over its lane words, masked to valid lanes).
    fn observe_coverage(&mut self) {
        let w = self.words;
        for sig in 0..self.num_signals {
            if self.cov_seen0[sig] && self.cov_seen1[sig] {
                continue; // already fully covered
            }
            let base = sig * w;
            for k in 0..w {
                let valid = self.lane_valid(k);
                let word = self.state[base + k];
                if word & valid != 0 {
                    self.cov_seen1[sig] = true;
                }
                if !word & valid != 0 {
                    self.cov_seen0[sig] = true;
                }
            }
        }
    }

    /// Start folding `observed` (≤ 64 signals) into a per-lane 64-bit MISR
    /// signature each cycle. Instead of comparing observed outputs every cycle
    /// (per-cycle readback), fold the whole observed lane×time stream into one word
    /// per lane and read it back ONCE: a signature mismatch means the streams
    /// diverged somewhere. The on-device detection primitive for scaling campaigns
    /// past readback. Aliasing (distinct streams → same signature) is ~2⁻⁶⁴.
    pub fn enable_misr(&mut self, observed: &[usize]) {
        self.misr_obs = observed.iter().copied().take(64).collect();
        self.misr_sig = vec![0u64; 64 * self.words];
        self.misr_on = true;
    }
    /// The 64-bit MISR signature accumulated for `lane`.
    pub fn misr_signature(&self, lane: usize) -> u64 {
        let (wd, b) = (lane / 64, lane % 64);
        let mut s = 0u64;
        for bit in 0..64 {
            s |= (((self.misr_sig[bit * self.words + wd] >> b) & 1) as u64) << bit;
        }
        s
    }
    /// One MISR step over all lanes: Galois LFSR ×x mod (x⁶⁴+x⁴+x³+x+1), with each
    /// observed signal `j` XORed into stage `j`. Bit-sliced, so it's lane-parallel.
    fn misr_step(&mut self) {
        const TAPS: [usize; 4] = [0, 1, 3, 4]; // reduction poly x^64+x^4+x^3+x+1
        let words = self.words;
        for w in 0..words {
            let carry = self.misr_sig[63 * words + w];
            // s <<= 1 in bit-index (stage b takes stage b-1); stage 0 clears.
            for b in (1..64).rev() {
                self.misr_sig[b * words + w] = self.misr_sig[(b - 1) * words + w];
            }
            self.misr_sig[w] = 0;
            // reduction: feedback carry into the tapped stages.
            for &t in &TAPS {
                self.misr_sig[t * words + w] ^= carry;
            }
            // multiple inputs: observed signal j → stage j.
            for (j, &s) in self.misr_obs.iter().enumerate() {
                self.misr_sig[j * words + w] ^= self.state[s * words + w];
            }
        }
    }

    /// Track value ("state") coverage of a signal group: which of the `2^|group|`
    /// values it took over any lane and cycle (bit `i` of the value = `group[i]`).
    /// For a narrow group — an FSM state register, a small enum, a mode field —
    /// this reports which states were reached and which are dead. Moat-native: each
    /// value bin is a pure bitwise match across the lane words (no per-lane
    /// extract), so cost is `2^k` bitwise ops, not per-lane branching — keep `k`
    /// small (≤ ~16; asserts ≤ 24). Returns the coverage-group id.
    pub fn enable_value_coverage(&mut self, group: &[usize]) -> usize {
        assert!(group.len() <= 24, "value-coverage group too wide: 2^{} bins", group.len());
        let id = self.vcov.len();
        self.vcov.push(ValueCovState { group: group.to_vec(), seen: vec![false; 1usize << group.len()] });
        self.observe_value_group(id);
        id
    }
    /// Was `value` ever taken by coverage group `id`?
    pub fn value_covered(&self, id: usize, value: u32) -> bool {
        self.vcov[id].seen.get(value as usize).copied().unwrap_or(false)
    }
    /// (values reached, total = 2^|group|) for coverage group `id`.
    pub fn value_coverage(&self, id: usize) -> (usize, usize) {
        let s = &self.vcov[id].seen;
        (s.iter().filter(|b| **b).count(), s.len())
    }
    /// The values coverage group `id` actually reached.
    pub fn covered_values(&self, id: usize) -> Vec<u32> {
        self.vcov[id].seen.iter().enumerate().filter(|(_, b)| **b).map(|(v, _)| v as u32).collect()
    }
    /// Fold this state into group `id`'s reached-value set: for each not-yet-seen
    /// value `v`, does any valid lane hold the group `== v` this cycle? Matched by
    /// `AND_i (v_i ? sig_i : ¬sig_i)` over the lane words — pure bitwise.
    fn observe_value_group(&mut self, id: usize) {
        let group = self.vcov[id].group.clone();
        let (k, words) = (group.len(), self.words);
        for v in 0..(1usize << k) {
            if self.vcov[id].seen[v] {
                continue;
            }
            let mut matched = false;
            for w in 0..words {
                let mut acc = self.lane_valid(w);
                if acc == 0 {
                    continue;
                }
                for (i, &sig) in group.iter().enumerate() {
                    let sw = self.state[sig * words + w];
                    acc &= if (v >> i) & 1 == 1 { sw } else { !sw };
                    if acc == 0 {
                        break;
                    }
                }
                if acc != 0 {
                    matched = true;
                    break;
                }
            }
            if matched {
                self.vcov[id].seen[v] = true;
            }
        }
    }

    pub fn signal_count(&self) -> usize {
        self.num_signals
    }
}

// ---------------------------------------------------------------------------
// Bit-parallel AOT: emit `uint64_t` bitwise C over a group loop and let clang
// -O3 auto-vectorize across groups (the SIMD win without hand-coding it).
// ---------------------------------------------------------------------------
#[cfg(feature = "aot")]
mod aot {
    use super::*;
    use std::fmt::Write as _;

    /// C operand reference for an instruction's value-id under `prefix`.
    fn opref(prefix: &str, v: PackedValueId) -> String {
        format!("{prefix}{}", v.0)
    }

    /// Target instruction count per emitted C function. clang's register
    /// allocator is superlinear in function size — the 11,735-cell picorv32
    /// netlist's ~50k-instr monolithic tick body took >45 CPU-min at -O3 and >15
    /// at -O1 (unfinished, killed). Packet-atomic chunks of this size keep every
    /// function small enough that compile time is linear in design size.
    const CHUNK_INSTRS: usize = 2_000;

    /// Split a block's packets into chunk ranges of ~CHUNK_INSTRS instructions.
    /// A boundary is only legal AFTER an effects-bearing packet: the machine
    /// lowerer memoizes expressions per SOURCE packet and a source packet's
    /// instrs (scheduled across several machine packets, effects on the last)
    /// may reference values from any of them — so value-ids can cross machine
    /// packets, but never cross an effects boundary. Chunking there keeps every
    /// cross-reference inside one function's local scope (validated below).
    fn chunk_packets(block: &PackedBlock) -> Vec<std::ops::Range<usize>> {
        let mut out = Vec::new();
        let (mut start, mut count) = (0usize, 0usize);
        for (i, pkt) in block.packets.iter().enumerate() {
            if count >= CHUNK_INSTRS && i > start && !block.packets[i - 1].effects.is_empty() {
                out.push(start..i);
                start = i;
                count = 0;
            }
            count += pkt.instrs.len();
        }
        if start < block.packets.len() || out.is_empty() {
            out.push(start..block.packets.len());
        }
        out
    }

    /// Every value reference must resolve within its own chunk (C locals don't
    /// cross function scopes). Returns the number of violations — must be 0.
    fn validate_chunking(block: &PackedBlock, chunks: &[std::ops::Range<usize>]) -> usize {
        use std::collections::HashMap;
        let mut pkt_chunk: Vec<usize> = vec![0; block.packets.len()];
        for (k, r) in chunks.iter().enumerate() {
            for p in r.clone() {
                pkt_chunk[p] = k;
            }
        }
        let mut def_chunk: HashMap<usize, usize> = HashMap::new();
        let mut bad = 0usize;
        for (pi, pkt) in block.packets.iter().enumerate() {
            let ck = pkt_chunk[pi];
            for instr in &pkt.instrs {
                use PackedInstrKind::*;
                let mut refs: Vec<usize> = Vec::new();
                match &instr.kind {
                    Not(a) => refs.push(a.0),
                    And(a, b) | Or(a, b) | Xor(a, b) => refs.extend([a.0, b.0]),
                    Mux { cond, then_value, else_value } => refs.extend([cond.0, then_value.0, else_value.0]),
                    _ => {}
                }
                for r in refs {
                    if def_chunk.get(&r).map(|d| *d != ck).unwrap_or(false) {
                        bad += 1;
                    }
                }
                def_chunk.insert(instr.dst.0, ck);
            }
            for eff in &pkt.effects {
                let v = match eff {
                    PackedEffect::StoreSignal { value, .. } => Some(value.0),
                    PackedEffect::CaptureReg { value, .. } => Some(value.0),
                    PackedEffect::MemoryWrite { .. } => None,
                };
                if let Some(v) = v {
                    if def_chunk.get(&v).map(|d| *d != ck).unwrap_or(false) {
                        bad += 1;
                    }
                }
            }
        }
        bad
    }

    fn instr_rhs(p: &str, instr: &crate::PackedInstr) -> String {
        use PackedInstrKind::*;
        match &instr.kind {
            Signal(s) => format!("s[{s}]"),
            Lit(w) => if w.first().copied().unwrap_or(0) & 1 == 1 { "~0ull".into() } else { "0ull".into() },
            Not(a) => format!("~{}", opref(p, *a)),
            And(a, b) => format!("({} & {})", opref(p, *a), opref(p, *b)),
            Or(a, b) => format!("({} | {})", opref(p, *a), opref(p, *b)),
            Xor(a, b) => format!("({} ^ {})", opref(p, *a), opref(p, *b)),
            Mux { cond, then_value, else_value } => {
                let (c, t, e) = (opref(p, *cond), opref(p, *then_value), opref(p, *else_value));
                format!("(({c} & {t}) | (~{c} & {e}))")
            }
            _ => "0ull".into(), // validated out in new()
        }
    }

    /// Emit one settle-chunk function: the group loop is INSIDE the chunk, so
    /// clang still auto-vectorizes across groups (the §4g.4b win) while the
    /// function stays small enough for linear-time register allocation.
    fn emit_settle_chunk(
        c: &mut String,
        name: &str,
        block: &PackedBlock,
        range: std::ops::Range<usize>,
        ns: usize,
        force: bool,
    ) {
        if force {
            writeln!(c, "void {name}(u64* restrict st, const u64* restrict fm0, const u64* restrict fv0, long ng){{").ok();
        } else {
            writeln!(c, "void {name}(u64* restrict st, long ng){{").ok();
        }
        c.push_str(" for(long g=0;g<ng;g++){\n");
        writeln!(c, "  u64* restrict s = st + g*{ns};").ok();
        if force {
            writeln!(c, "  const u64* restrict fm = fm0 + g*{ns};").ok();
            writeln!(c, "  const u64* restrict fv = fv0 + g*{ns};").ok();
        }
        for pkt in &block.packets[range] {
            for instr in &pkt.instrs {
                writeln!(c, "  u64 v{} = {};", instr.dst.0, instr_rhs("v", instr)).ok();
            }
            for eff in &pkt.effects {
                if let PackedEffect::StoreSignal { dst, value } = eff {
                    writeln!(c, "  s[{dst}] = v{};", value.0).ok();
                    if force {
                        writeln!(c, "  s[{dst}] = (s[{dst}] & ~fm[{dst}]) | (fm[{dst}] & fv[{dst}]);").ok();
                    }
                }
            }
        }
        c.push_str(" }\n}\n");
    }

    /// Emit one capture-chunk function: computes register next-states from the
    /// settled state and stages them into `nx[g*NCAPS + slot]` (all captures for
    /// all groups complete before any commit — the simultaneous-commit contract
    /// across chunk boundaries). Shared between the plain and force drivers.
    fn emit_capture_chunk(
        c: &mut String,
        name: &str,
        block: &PackedBlock,
        range: std::ops::Range<usize>,
        ns: usize,
        ncaps: usize,
        cap_slot: &std::collections::HashMap<usize, usize>,
    ) {
        writeln!(c, "void {name}(const u64* restrict st, u64* restrict nx, long ng){{").ok();
        c.push_str(" for(long g=0;g<ng;g++){\n");
        writeln!(c, "  const u64* restrict s = st + g*{ns};").ok();
        writeln!(c, "  u64* restrict x = nx + g*{ncaps};").ok();
        for pkt in &block.packets[range] {
            for instr in &pkt.instrs {
                writeln!(c, "  u64 v{} = {};", instr.dst.0, instr_rhs("v", instr)).ok();
            }
            for eff in &pkt.effects {
                if let PackedEffect::CaptureReg { dst, value, reset } = eff {
                    let v = format!("v{}", value.0);
                    let nv = match reset {
                        Some(r) => {
                            let asserted = match r.polarity {
                                ResetPolarity::ActiveLow => format!("(~s[{}])", r.signal),
                                _ => format!("s[{}]", r.signal),
                            };
                            let rv = if r.value.first().copied().unwrap_or(0) & 1 == 1 { "~0ull" } else { "0ull" };
                            format!("(({asserted} & {rv}) | (~{asserted} & {v}))")
                        }
                        None => v,
                    };
                    writeln!(c, "  x[{}] = {nv};", cap_slot[dst]).ok();
                }
            }
        }
        c.push_str(" }\n}\n");
    }

    /// Generate the PARTITIONED bit-parallel C as SEPARATE TRANSLATION UNITS: each
    /// settle/capture chunk is its own compilable `.c` (external-linkage function),
    /// and one driver TU forward-declares them and calls them in order from
    /// `tick_bp(st, nx, ng, nc)` / `tick_bp_force(st, fm, fv, nx, ng, nc)`
    /// (`nx` = groups*ncaps staging scratch, host-allocated). Splitting into TUs
    /// lets clang compile the chunks in PARALLEL and lets an unchanged chunk's
    /// object be CACHED across rebuilds (incremental compile). Same semantics as
    /// the single-file partitioned emission (settle, capture, commit, settle, with
    /// the interpreter's exact force-clamp points).
    pub fn generate_tus(machine: &PackedMachineProgram, num_signals: usize) -> Result<(Vec<String>, usize), ErrorReport> {
        let ns = num_signals;
        let comb = &machine.streams.comb;
        let next = &machine.streams.tick_next;
        // Dense capture-slot assignment (dst -> nx slot), in effect order.
        let mut cap_dsts: Vec<usize> = Vec::new();
        for pkt in &next.packets {
            for eff in &pkt.effects {
                if let PackedEffect::CaptureReg { dst, .. } = eff {
                    cap_dsts.push(*dst);
                }
            }
        }
        let cap_slot: std::collections::HashMap<usize, usize> =
            cap_dsts.iter().enumerate().map(|(i, d)| (*d, i)).collect();
        let ncaps = cap_dsts.len();

        let comb_chunks = chunk_packets(comb);
        let next_chunks = chunk_packets(next);
        let bad = validate_chunking(comb, &comb_chunks) + validate_chunking(next, &next_chunks);
        if bad != 0 {
            return Err(super::bp_err(format!(
                "partitioned AOT: {bad} value refs cross chunk boundaries (scheduler contract violated)"
            )));
        }

        let mut tus: Vec<String> = Vec::new();
        // One TU per comb chunk (holds both the plain and force settle functions —
        // they share the same packet range, so they change together anyway).
        for (k, r) in comb_chunks.iter().enumerate() {
            let mut c = String::from("typedef unsigned long long u64;\n");
            emit_settle_chunk(&mut c, &format!("c{k}"), comb, r.clone(), ns, false);
            emit_settle_chunk(&mut c, &format!("cf{k}"), comb, r.clone(), ns, true);
            tus.push(c);
        }
        // One TU per capture chunk.
        for (k, r) in next_chunks.iter().enumerate() {
            let mut c = String::from("typedef unsigned long long u64;\n");
            emit_capture_chunk(&mut c, &format!("n{k}"), next, r.clone(), ns, ncaps, &cap_slot);
            tus.push(c);
        }

        // Driver TU: forward-declare the chunk functions, define commit/commitf,
        // and the two tick entry points.
        let mut c = String::from("typedef unsigned long long u64;\n");
        for k in 0..comb_chunks.len() {
            writeln!(c, "void c{k}(u64* restrict, long);").ok();
            writeln!(c, "void cf{k}(u64* restrict, const u64* restrict, const u64* restrict, long);").ok();
        }
        for k in 0..next_chunks.len() {
            writeln!(c, "void n{k}(const u64* restrict, u64* restrict, long);").ok();
        }
        writeln!(c, "static void commit(u64* restrict st, const u64* restrict nx, long ng){{").ok();
        c.push_str(" for(long g=0;g<ng;g++){\n");
        writeln!(c, "  u64* restrict s = st + g*{ns}; const u64* restrict x = nx + g*{ncaps};").ok();
        for (i, dst) in cap_dsts.iter().enumerate() {
            writeln!(c, "  s[{dst}] = x[{i}];").ok();
        }
        c.push_str(" }\n}\n");
        writeln!(c, "static void commitf(u64* restrict st, const u64* restrict nx, const u64* restrict fm0, const u64* restrict fv0, long ng){{").ok();
        c.push_str(" for(long g=0;g<ng;g++){\n");
        writeln!(c, "  u64* restrict s = st + g*{ns}; const u64* restrict x = nx + g*{ncaps};").ok();
        writeln!(c, "  const u64* restrict fm = fm0 + g*{ns}; const u64* restrict fv = fv0 + g*{ns};").ok();
        for (i, dst) in cap_dsts.iter().enumerate() {
            writeln!(c, "  s[{dst}] = (x[{i}] & ~fm[{dst}]) | (fm[{dst}] & fv[{dst}]);").ok();
        }
        c.push_str(" }\n}\n");
        let settle_calls = |c: &mut String, force: bool| {
            for k in 0..comb_chunks.len() {
                if force {
                    writeln!(c, "  cf{k}(st, fm, fv, ng);").ok();
                } else {
                    writeln!(c, "  c{k}(st, ng);").ok();
                }
            }
        };
        writeln!(c, "void tick_bp(u64* restrict st, u64* restrict nx, long ng, long nc){{").ok();
        c.push_str(" for(long _c=0;_c<nc;_c++){\n");
        settle_calls(&mut c, false);
        for k in 0..next_chunks.len() {
            writeln!(c, "  n{k}(st, nx, ng);").ok();
        }
        c.push_str("  commit(st, nx, ng);\n");
        settle_calls(&mut c, false);
        c.push_str(" }\n}\n");
        writeln!(c, "void tick_bp_force(u64* restrict st, const u64* restrict fm, const u64* restrict fv, u64* restrict nx, long ng, long nc){{").ok();
        c.push_str(" for(long _c=0;_c<nc;_c++){\n");
        settle_calls(&mut c, true);
        for k in 0..next_chunks.len() {
            writeln!(c, "  n{k}(st, nx, ng);").ok();
        }
        c.push_str("  commitf(st, nx, fm, fv, ng);\n");
        settle_calls(&mut c, true);
        c.push_str(" }\n}\n");
        tus.push(c);

        Ok((tus, ncaps))
    }
}

/// An AOT-compiled bit-parallel gate-level simulator: emits `uint64_t` bitwise C
/// (one u64 word = 64 lanes), compiles with clang -O3 (auto-vectorizing the
/// group loop), and loads it. Same scope as [`BitParallelSimulator`].
#[cfg(feature = "aot")]
pub struct BitParallelAot {
    _lib: libloading::Library,
    tick_fn: extern "C" fn(*mut u64, *mut u64, i64, i64),
    tick_force_fn: extern "C" fn(*mut u64, *const u64, *const u64, *mut u64, i64, i64),
    state: Vec<u64>,
    /// Capture staging scratch (`groups * ncaps`), passed to the drivers so all
    /// register next-states are computed before any commit across chunk calls.
    nx: Vec<u64>,
    ncaps: usize,
    /// Per-lane stuck-at masks (group-major, parallel to `state`): where
    /// `force_mask` has a bit set, the signal is clamped to `force_val`'s bit
    /// after every comb store and register commit. Empty until `set_force`.
    force_mask: Vec<u64>,
    force_val: Vec<u64>,
    any_force: bool,
    num_signals: usize,
    groups: usize,
    lanes: usize,
}

#[cfg(feature = "aot")]
impl BitParallelAot {
    pub fn compile_lanes(machine: &PackedMachineProgram, lanes: usize) -> Result<Self, ErrorReport> {
        // Reuse the interpreter's scope validation (all 1-bit, gate-level, no mem).
        if !machine.streams.async_reset_comb.packets.is_empty() {
            return Err(bp_err("bit-parallel AOT does not support asynchronous resets"));
        }
        let initial = BitParallelSimulator::new(machine, 64)?;
        let num_signals = machine.source.signals.len();
        let groups = lanes.max(1).div_ceil(64);
        let (tus, ncaps) = aot::generate_tus(machine, num_signals)?;

        // RRTL_BP_CC_OPT overrides the optimization level (default -O3). Huge
        // netlists compile far faster at lower levels — the right trade for
        // correctness-mode runs; keep -O3 for throughput.
        let opt = std::env::var("RRTL_BP_CC_OPT").unwrap_or_else(|_| "-O3".into());
        let cc = std::env::var("CC").unwrap_or_else(|_| "clang".into());
        let hash = |s: &str| {
            let mut h = 0xcbf29ce484222325u64;
            for byte in s.as_bytes().iter().chain(opt.as_bytes()).chain(cc.as_bytes()) {
                h = (h ^ *byte as u64).wrapping_mul(0x100000001b3);
            }
            format!("{h:x}")
        };
        let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let dir = std::env::temp_dir();
        // Keep the reusable cache, but publish only completed objects and
        // libraries. Concurrent builds must never see a partially written file.
        let build = tempfile::tempdir().map_err(|e| bp_err(format!("build dir: {e}")))?;

        // Compile each TU to a content-addressed .o IN PARALLEL. An object whose
        // hash already exists on disk is reused (incremental: an unchanged chunk
        // never recompiles), so only edited/new chunks pay compile time.
        use rayon::prelude::*;
        let objs: Vec<Result<std::path::PathBuf, ErrorReport>> = tus
            .par_iter()
            .map(|src| {
                let h = hash(src);
                let opath = dir.join(format!("rrtl_bp_obj_{h}.o"));
                if opath.exists() {
                    return Ok(opath); // cache hit — skip clang entirely
                }
                let cpath = build.path().join(format!("{h}.c"));
                let staged = build.path().join(format!("{h}.o"));
                std::fs::write(&cpath, src).map_err(|e| bp_err(format!("write TU: {e}")))?;
                let out = std::process::Command::new(&cc)
                    .args([opt.as_str(), "-c", "-fPIC", "-o"])
                    .arg(&staged)
                    .arg(&cpath)
                    .output()
                    .map_err(|e| bp_err(format!("spawn {cc}: {e}")))?;
                if !out.status.success() {
                    return Err(bp_err(format!("{cc} {opt} -c failed: {}", String::from_utf8_lossy(&out.stderr))));
                }
                std::fs::rename(staged, &opath).map_err(|e| bp_err(format!("cache object: {e}")))?;
                Ok(opath)
            })
            .collect();
        let objs: Vec<std::path::PathBuf> = objs.into_iter().collect::<Result<_, _>>()?;

        // Link the objects into the dylib (cheap; named by the combined hash).
        let lib_stamp = hash(&objs.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>().join("|"));
        let libpath = dir.join(format!("librrtl_bp_{lib_stamp}.{ext}"));
        if !libpath.exists() {
            let staged = build.path().join(format!("lib.{ext}"));
            let out = std::process::Command::new(&cc)
                .args(["-shared", "-fPIC", "-o"])
                .arg(&staged)
                .args(&objs)
                .output()
                .map_err(|e| bp_err(format!("spawn {cc} (link): {e}")))?;
            if !out.status.success() {
                return Err(bp_err(format!("{cc} link failed: {}", String::from_utf8_lossy(&out.stderr))));
            }
            std::fs::rename(staged, &libpath).map_err(|e| bp_err(format!("cache library: {e}")))?;
        }
        let lib = unsafe { libloading::Library::new(&libpath) }.map_err(|e| bp_err(format!("dlopen: {e}")))?;
        let tick_fn = unsafe {
            let sym: libloading::Symbol<extern "C" fn(*mut u64, *mut u64, i64, i64)> =
                lib.get(b"tick_bp").map_err(|e| bp_err(format!("sym tick_bp: {e}")))?;
            *sym
        };
        let tick_force_fn = unsafe {
            let sym: libloading::Symbol<extern "C" fn(*mut u64, *const u64, *const u64, *mut u64, i64, i64)> =
                lib.get(b"tick_bp_force").map_err(|e| bp_err(format!("sym tick_bp_force: {e}")))?;
            *sym
        };
        let words = num_signals * groups;
        Ok(Self {
            _lib: lib,
            tick_fn,
            tick_force_fn,
            // The one-word interpreter layout is one group of compiled state.
            state: initial.state.repeat(groups),
            // ≥ groups words even when ncaps == 0 so the parallel group-chunk zip
            // never truncates (the C never reads nx in that case).
            nx: vec![0u64; (ncaps * groups).max(groups)],
            ncaps,
            force_mask: vec![0u64; words],
            force_val: vec![0u64; words],
            any_force: false,
            num_signals,
            groups,
            lanes: groups * 64,
        })
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }
    pub fn set_signal(&mut self, lane: usize, idx: usize, bit: bool) {
        let (g, sub) = (lane / 64, lane % 64);
        let slot = g * self.num_signals + idx;
        if bit {
            self.state[slot] |= 1u64 << sub;
        } else {
            self.state[slot] &= !(1u64 << sub);
        }
    }
    pub fn get_signal(&self, lane: usize, idx: usize) -> bool {
        let (g, sub) = (lane / 64, lane % 64);
        (self.state[g * self.num_signals + idx] >> sub) & 1 == 1
    }
    /// Inject a per-lane stuck-at fault: clamp `idx` in `lane` to `value` after
    /// every comb store and register commit (same semantics as the interpreter's
    /// `set_force`) — fault injection at AOT speed.
    pub fn set_force(&mut self, lane: usize, idx: usize, value: bool) {
        let (g, sub) = (lane / 64, lane % 64);
        let slot = g * self.num_signals + idx;
        self.force_mask[slot] |= 1u64 << sub;
        if value {
            self.force_val[slot] |= 1u64 << sub;
        } else {
            self.force_val[slot] &= !(1u64 << sub);
        }
        self.any_force = true;
    }
    pub fn clear_forces(&mut self) {
        self.force_mask.fill(0);
        self.force_val.fill(0);
        self.any_force = false;
    }
    pub fn tick(&mut self) {
        self.tick_many(1);
    }
    pub fn tick_many(&mut self, n: usize) {
        if self.any_force {
            (self.tick_force_fn)(
                self.state.as_mut_ptr(),
                self.force_mask.as_ptr(),
                self.force_val.as_ptr(),
                self.nx.as_mut_ptr(),
                self.groups as i64,
                n as i64,
            );
        } else {
            (self.tick_fn)(self.state.as_mut_ptr(), self.nx.as_mut_ptr(), self.groups as i64, n as i64);
        }
    }

    /// Multicore `tick_many`: the group-major state splits into disjoint
    /// group-ranges (groups are fully independent — no shared state, no sync),
    /// each advanced `n` cycles on its own core via rayon. The `tick_bp` fn is
    /// reentrant over its state pointer. ~linear core scaling.
    pub fn tick_many_parallel(&mut self, n: usize) {
        use rayon::prelude::*;
        let ns = self.num_signals;
        let ncaps = self.ncaps.max(1);
        // ~4 group-chunks per core for load balance; chunk on signal-slot boundary.
        let gpt = (self.groups / (rayon::current_num_threads() * 4)).max(1);
        if self.any_force {
            let f = self.tick_force_fn;
            self.state
                .par_chunks_mut(ns * gpt)
                .zip(self.nx.par_chunks_mut(ncaps * gpt))
                .zip(self.force_mask.par_chunks(ns * gpt))
                .zip(self.force_val.par_chunks(ns * gpt))
                .for_each(|(((chunk, nx), fm), fv)| {
                    let g = (chunk.len() / ns) as i64;
                    f(chunk.as_mut_ptr(), fm.as_ptr(), fv.as_ptr(), nx.as_mut_ptr(), g, n as i64);
                });
        } else {
            let f = self.tick_fn; // fn pointers are Send + Sync
            self.state.par_chunks_mut(ns * gpt).zip(self.nx.par_chunks_mut(ncaps * gpt)).for_each(|(chunk, nx)| {
                let g = (chunk.len() / ns) as i64;
                f(chunk.as_mut_ptr(), nx.as_mut_ptr(), g, n as i64);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lower_to_machine_program, lower_to_packed_program, SimdCpuSimulator};
    use rrtl_core::{compile, uint, Design};

    // A multi-level COMB-WIRE CHAIN feeding a register (w1 = a&b; w2 = w1^q;
    // q <= w2) — the shape a gate netlist produces. The settle must propagate
    // w1's store before w2 reads it, so bit-parallel must match the SIMD CPU.
    #[test]
    fn bitparallel_comb_wire_chain_matches_simd_cpu() {
        let mut design = Design::new();
        {
            let mut m = design.module("Chain");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(1));
            let b = m.input("b", uint(1));
            let q = m.reg("q", uint(1));
            let w1 = m.wire("w1", uint(1));
            let w2 = m.wire("w2", uint(1));
            m.clock(q, clk);
            m.assign(w1, a.value() & b.value());
            m.assign(w2, w1.value() ^ q.value());
            m.next(q, w2.value());
            let o = m.output("o", uint(1));
            m.assign(o, q.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Chain").unwrap();
        let machine = lower_to_machine_program(&program);
        let h = |n: &str| compiled.find_module("Chain").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
        let lanes = 100;
        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        let mut cpu = SimdCpuSimulator::new(program.clone(), lanes).unwrap();
        cpu.set_signal(h("clk"), &vec![1u128; lanes]).unwrap();
        for l in 0..lanes {
            bp.set_signal(program.signal_index(h("clk")).unwrap(), l, true);
            bp.set_signal(program.signal_index(h("a")).unwrap(), l, l % 2 == 0);
            bp.set_signal(program.signal_index(h("b")).unwrap(), l, l % 3 == 0);
        }
        cpu.set_signal(h("a"), &(0..lanes).map(|l| (l % 2 == 0) as u128).collect::<Vec<_>>()).unwrap();
        cpu.set_signal(h("b"), &(0..lanes).map(|l| (l % 3 == 0) as u128).collect::<Vec<_>>()).unwrap();
        for cyc in 0..16 {
            bp.tick();
            cpu.tick().unwrap();
            let cv = cpu.get_signal(h("o")).unwrap();
            for l in 0..lanes {
                assert_eq!(bp.get_signal(program.signal_index(h("o")).unwrap(), l), cv[l] & 1 == 1, "o@lane{l} cyc{cyc}");
            }
        }
    }

    // Aggregate toggle counting (activity/power) must equal an independent
    // per-lane, per-cycle recount via get_signal — validates the popcount
    // accumulation and the shadow-baseline bookkeeping.
    #[test]
    fn bitparallel_toggle_count_matches_recount() {
        let mut design = Design::new();
        {
            let mut m = design.module("G");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(1));
            let q = m.reg("q", uint(1));
            let w = m.wire("w", uint(1));
            m.clock(q, clk);
            m.assign(w, a.value() ^ q.value());
            m.next(q, w.value());
            let o = m.output("o", uint(1));
            m.assign(o, q.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "G").unwrap();
        let machine = lower_to_machine_program(&program);
        let h = |n: &str| compiled.find_module("G").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
        let idx = |n: &str| program.signal_index(h(n)).unwrap();
        let nsig = program.signals.len();
        let lanes = 70; // spans >1 word
        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        for l in 0..lanes {
            bp.set_signal(idx("clk"), l, true);
        }
        bp.enable_toggle_counting();
        // Independent recount baseline = state at enable time.
        let mut prev: Vec<Vec<bool>> = (0..nsig).map(|s| (0..lanes).map(|l| bp.get_signal(s, l)).collect()).collect();
        let mut recount = vec![0u64; nsig];
        for cyc in 0..40u64 {
            for l in 0..lanes {
                // per-lane changing input
                bp.set_signal(idx("a"), l, ((cyc as usize + l) % 3) == 0);
            }
            bp.tick();
            for s in 0..nsig {
                for l in 0..lanes {
                    let cur = bp.get_signal(s, l);
                    if cur != prev[s][l] {
                        recount[s] += 1;
                        prev[s][l] = cur;
                    }
                }
            }
        }
        for s in 0..nsig {
            assert_eq!(bp.toggle_count(s), recount[s], "toggle count mismatch on signal {s}");
        }
        assert_eq!(bp.total_toggles(), recount.iter().sum::<u64>());
        assert!(bp.total_toggles() > 0, "the design must toggle");
    }

    // Value (state) coverage: a one-hot FSM reaches its legal one-hot states and no
    // illegal state on a clean run; a stuck-at that breaks one-hotness drives it
    // into the illegal 0-state, which state coverage records.
    #[test]
    fn bitparallel_value_coverage_reaches_states_and_catches_illegal() {
        let mut design = Design::new();
        {
            let mut d = design.module("Lock");
            let clk = d.input("clk", uint(1));
            let btn = d.input("btn", uint(1));
            let s0 = d.reg("s0", uint(1));
            let s1 = d.reg("s1", uint(1));
            let s2 = d.reg("s2", uint(1));
            let s3 = d.reg("s3", uint(1));
            for r in [s0, s1, s2, s3] {
                d.clock(r, clk);
            }
            d.next(s0, (s0.value() & !btn.value()) | (s2.value() & !btn.value()));
            d.next(s1, (s0.value() & btn.value()) | (s1.value() & btn.value()));
            d.next(s2, s1.value() & !btn.value());
            d.next(s3, (s2.value() & btn.value()) | s3.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Lock").unwrap();
        let machine = lower_to_machine_program(&program);
        let idx = |n: &str| program.signal_index(compiled.find_module("Lock").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle).unwrap();
        let grp = [idx("s0"), idx("s1"), idx("s2"), idx("s3")];
        let seq = [true, false, true, true, false, true, false, false];
        let run = |fault: bool| -> (BitParallelSimulator, usize) {
            let lanes = 2;
            let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
            for l in 0..lanes {
                bp.set_signal(idx("clk"), l, true);
                bp.set_signal(idx("s0"), l, true);
            }
            if fault {
                bp.set_force(idx("s2"), 1, false);
            }
            let id = bp.enable_value_coverage(&grp);
            for &b in &seq {
                for l in 0..lanes {
                    bp.set_signal(idx("btn"), l, b);
                }
                bp.tick();
            }
            (bp, id)
        };
        let (bp, id) = run(false);
        for v in [1u32, 2, 4, 8] {
            assert!(bp.value_covered(id, v), "legal state {v} reached");
        }
        assert!(!bp.value_covered(id, 0), "clean run never reaches the illegal 0-state");
        let (cov, tot) = bp.value_coverage(id);
        assert_eq!(tot, 16);
        assert_eq!(cov, 4, "exactly the four legal one-hot states");
        let (bpf, idf) = run(true);
        assert!(bpf.value_covered(idf, 0), "the stuck-at drives the FSM into the illegal 0-state");
    }

    // MISR signature: identical-stimulus lanes get identical signatures; a lane
    // with a forced-divergent observed output gets a different one (fault detection
    // by signature). Also: the signature is deterministic across runs.
    #[test]
    fn bitparallel_misr_signature_detects_divergence() {
        let mut design = Design::new();
        {
            let mut m = design.module("G");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(1));
            let q = m.reg("q", uint(1));
            m.clock(q, clk);
            m.next(q, a.value() ^ q.value());
            let o = m.output("o", uint(1));
            m.assign(o, q.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "G").unwrap();
        let machine = lower_to_machine_program(&program);
        let idx = |n: &str| program.signal_index(compiled.find_module("G").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle).unwrap();
        let run = || -> BitParallelSimulator {
            let lanes = 3;
            let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
            for l in 0..lanes {
                bp.set_signal(idx("clk"), l, true);
            }
            bp.set_force(idx("q"), 2, true); // lane 2: q stuck-at-1 → o diverges
            bp.enable_misr(&[idx("o")]);
            for cyc in 0..12u64 {
                for l in 0..lanes {
                    bp.set_signal(idx("a"), l, cyc % 2 == 0); // SAME stimulus every lane
                }
                bp.tick();
            }
            bp
        };
        let bp = run();
        let (g, l1, l2) = (bp.misr_signature(0), bp.misr_signature(1), bp.misr_signature(2));
        assert_eq!(g, l1, "identical-stimulus lanes get identical signatures");
        assert_ne!(g, l2, "the stuck-output lane diverges → different signature");
        assert_ne!(g, 0, "signature is non-trivial");
        // Determinism across an independent run.
        assert_eq!(run().misr_signature(0), g, "signature is deterministic");
    }

    // Toggle coverage: a held-constant net (clk) is uncovered, a toggling net is
    // covered, and the aggregate seen-masks equal an independent recount.
    #[test]
    fn bitparallel_toggle_coverage_matches_recount() {
        let mut design = Design::new();
        {
            let mut m = design.module("G");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(1));
            let q = m.reg("q", uint(1));
            let w = m.wire("w", uint(1));
            m.clock(q, clk);
            m.assign(w, a.value() ^ q.value());
            m.next(q, w.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "G").unwrap();
        let machine = lower_to_machine_program(&program);
        let idx = |n: &str| program.signal_index(compiled.find_module("G").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle).unwrap();
        let nsig = program.signals.len();
        let lanes = 66;
        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        for l in 0..lanes {
            bp.set_signal(idx("clk"), l, true); // held high the whole run
        }
        bp.enable_toggle_coverage();
        let (mut r0, mut r1) = (vec![false; nsig], vec![false; nsig]);
        let obs = |bp: &BitParallelSimulator, r0: &mut [bool], r1: &mut [bool]| {
            for s in 0..nsig {
                for l in 0..lanes {
                    if bp.get_signal(s, l) {
                        r1[s] = true;
                    } else {
                        r0[s] = true;
                    }
                }
            }
        };
        obs(&bp, &mut r0, &mut r1);
        for cyc in 0..10u64 {
            for l in 0..lanes {
                bp.set_signal(idx("a"), l, ((cyc as usize + l) % 2) == 0);
            }
            bp.tick();
            obs(&bp, &mut r0, &mut r1);
        }
        for s in 0..nsig {
            assert_eq!(bp.signal_toggled(s), r0[s] && r1[s], "coverage mismatch on {s}");
        }
        assert!(!bp.signal_toggled(idx("clk")), "held-high clk never toggles");
        assert!(bp.signal_toggled(idx("q")), "q toggles");
        let (cov, tot) = bp.toggle_coverage();
        assert_eq!(tot, nsig);
        assert!(cov < nsig && cov > 0, "partial coverage (clk uncovered)");
        assert!(bp.uncovered_signals().contains(&idx("clk")));
    }

    // SVA-lite assertions: a one-hot property on an FSM must hold on golden lanes
    // and fire on a lane where a stuck-at fault breaks one-hotness, at the right
    // cycle — and a tautological control assertion must never fire.
    #[test]
    fn bitparallel_assertions_catch_a_fault() {
        let mut design = Design::new();
        {
            let mut d = design.module("Lock");
            let clk = d.input("clk", uint(1));
            let btn = d.input("btn", uint(1));
            let s0 = d.reg("s0", uint(1));
            let s1 = d.reg("s1", uint(1));
            let s2 = d.reg("s2", uint(1));
            let s3 = d.reg("s3", uint(1));
            for r in [s0, s1, s2, s3] {
                d.clock(r, clk);
            }
            d.next(s0, (s0.value() & !btn.value()) | (s2.value() & !btn.value()));
            d.next(s1, (s0.value() & btn.value()) | (s1.value() & btn.value()));
            d.next(s2, s1.value() & !btn.value());
            d.next(s3, (s2.value() & btn.value()) | s3.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Lock").unwrap();
        let machine = lower_to_machine_program(&program);
        let idx = |n: &str| program.signal_index(compiled.find_module("Lock").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle).unwrap();
        let (s0, s1, s2, s3) = (idx("s0"), idx("s1"), idx("s2"), idx("s3"));
        let lanes = 4;
        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        for l in 0..lanes {
            bp.set_signal(idx("clk"), l, true);
            bp.set_signal(s0, l, true);
        }
        bp.set_force(s2, 1, false); // lane 1 loses one-hotness at state 2
        let oh = bp.add_assertion("onehot", AssertExpr::onehot(&[s0, s1, s2, s3]));
        let ctrl = bp.add_assertion("taut", AssertExpr::implies(AssertExpr::sig(s3), AssertExpr::Const(true)));
        for (cyc, &b) in [true, false, true, true, false].iter().enumerate() {
            for l in 0..lanes {
                bp.set_signal(idx("btn"), l, b);
            }
            bp.tick();
            let _ = cyc;
        }
        assert!(!bp.assertion_fired(oh, 0), "golden lane 0 stays one-hot");
        assert!(bp.assertion_fired(oh, 1), "faulted lane 1 breaks one-hot");
        assert_eq!(bp.assertion_first_cycle(oh, 1), Some(1), "fails the cycle the FSM enters s2");
        assert_eq!(bp.assertion_fail_lanes(oh), 1, "only lane 1");
        assert_eq!(bp.assertion_fail_lanes(ctrl), 0, "tautology never fires");
    }

    // A stuck-at fault forced on a register must (a) clamp that register's
    // observable output every cycle and (b) leave an un-forced lane bit-exact vs
    // a control sim — the fault-injection primitive behind per-lane fault-sim.
    #[test]
    fn bitparallel_stuck_at_force_clamps_and_isolates_lanes() {
        let mut design = Design::new();
        {
            let mut m = design.module("Chain");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(1));
            let b = m.input("b", uint(1));
            let q = m.reg("q", uint(1));
            let w1 = m.wire("w1", uint(1));
            let w2 = m.wire("w2", uint(1));
            m.clock(q, clk);
            m.assign(w1, a.value() & b.value());
            m.assign(w2, w1.value() ^ q.value());
            m.next(q, w2.value());
            let o = m.output("o", uint(1));
            m.assign(o, q.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Chain").unwrap();
        let machine = lower_to_machine_program(&program);
        let h = |n: &str| compiled.find_module("Chain").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
        let idx = |n: &str| program.signal_index(h(n)).unwrap();
        let lanes = 3;
        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        let mut control = BitParallelSimulator::new(&machine, lanes).unwrap();
        // lane 1: q stuck-at-1; lane 2: q stuck-at-0; lane 0: golden.
        bp.set_force(idx("q"), 1, true);
        bp.set_force(idx("q"), 2, false);
        for l in 0..lanes {
            for sim in [&mut bp, &mut control] {
                sim.set_signal(idx("clk"), l, true);
                sim.set_signal(idx("a"), l, true);
                sim.set_signal(idx("b"), l, true);
            }
        }
        for cyc in 0..12 {
            bp.tick();
            control.tick();
            // Forced lanes are clamped at the observable output.
            assert!(bp.get_signal(idx("o"), 1), "stuck-at-1 not clamped @cyc{cyc}");
            assert!(!bp.get_signal(idx("o"), 2), "stuck-at-0 not clamped @cyc{cyc}");
            // The un-forced lane matches the control (fault isolation between lanes).
            assert_eq!(bp.get_signal(idx("o"), 0), control.get_signal(idx("o"), 0), "golden lane diverged @cyc{cyc}");
        }
        // With q held at 1 the fault must eventually diverge from the golden lane.
        assert_ne!(bp.get_signal(idx("o"), 1), bp.get_signal(idx("o"), 0));
    }

    // A small gate-level netlist (all 1-bit, NAND/NOR/XNOR) must match the SIMD
    // CPU engine on every output of every lane.
    #[test]
    fn bitparallel_matches_simd_cpu() {
        let mut design = Design::new();
        {
            let mut m = design.module("G");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(1));
            let b = m.input("b", uint(1));
            for c in 0..4 {
                let r = m.reg(format!("r{c}"), uint(1));
                m.clock(r, clk);
                let x = match c % 3 {
                    0 => !(r.value() & a.value()),
                    1 => !(r.value() | b.value()),
                    _ => !(r.value() ^ a.value()),
                };
                m.next(r, x);
                let o = m.output(format!("o{c}"), uint(1));
                m.assign(o, r);
            }
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "G").unwrap();
        let machine = lower_to_machine_program(&program);
        let h = |n: &str| compiled.find_module("G").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
        let lanes = 100; // spans two 64-bit words

        let mut bp = BitParallelSimulator::new(&machine, lanes).unwrap();
        let mut cpu = SimdCpuSimulator::new(program.clone(), lanes).unwrap();
        cpu.set_signal(h("clk"), &vec![1u128; lanes]).unwrap();
        for lane in 0..lanes {
            bp.set_signal(program.signal_index(h("a")).unwrap(), lane, lane % 2 == 0);
            bp.set_signal(program.signal_index(h("b")).unwrap(), lane, lane % 3 == 0);
        }
        cpu.set_signal(h("a"), &(0..lanes).map(|l| (l % 2 == 0) as u128).collect::<Vec<_>>()).unwrap();
        cpu.set_signal(h("b"), &(0..lanes).map(|l| (l % 3 == 0) as u128).collect::<Vec<_>>()).unwrap();

        for _ in 0..10 {
            bp.tick();
            cpu.tick().unwrap();
        }
        for c in 0..4 {
            let oi = program.signal_index(h(&format!("o{c}"))).unwrap();
            let cv = cpu.get_signal(h(&format!("o{c}"))).unwrap();
            for lane in 0..lanes {
                assert_eq!(bp.get_signal(oi, lane), cv[lane] & 1 == 1, "o{c}@lane{lane}");
            }
        }
    }

    // The bit-parallel AOT (clang -O3 uint64_t bitwise) must match the interpreter.
    #[cfg(feature = "aot")]
    #[test]
    fn bitparallel_aot_matches_interp() {
        let mut design = Design::new();
        {
            let mut m = design.module("G");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(1));
            let b = m.input("b", uint(1));
            for c in 0..5 {
                let r = m.reg(format!("r{c}"), uint(1));
                m.clock(r, clk);
                let x = match c % 3 {
                    0 => !(r.value() & a.value()),
                    1 => !(r.value() | b.value()),
                    _ => !(r.value() ^ a.value()),
                };
                m.next(r, x);
                let o = m.output(format!("o{c}"), uint(1));
                m.assign(o, r);
            }
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "G").unwrap();
        let machine = lower_to_machine_program(&program);
        let h = |n: &str| compiled.find_module("G").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
        let idx = |n: &str| program.signal_index(h(n)).unwrap();
        let lanes = 130;
        let mut interp = BitParallelSimulator::new(&machine, lanes).unwrap();
        let mut aotsim = super::BitParallelAot::compile_lanes(&machine, lanes).unwrap();
        for lane in 0..lanes {
            let (av, bv) = (lane % 2 == 0, lane % 3 == 0);
            interp.set_signal(idx("a"), lane, av);
            interp.set_signal(idx("b"), lane, bv);
            aotsim.set_signal(lane, idx("a"), av);
            aotsim.set_signal(lane, idx("b"), bv);
        }
        for _ in 0..10 {
            interp.tick();
            aotsim.tick();
        }
        for c in 0..5 {
            let oi = idx(&format!("o{c}"));
            for lane in 0..lanes {
                assert_eq!(interp.get_signal(oi, lane), aotsim.get_signal(lane, oi), "o{c}@{lane}");
            }
        }
    }

    // Stuck-at forces on the AOT engine must match the interpreter lane-for-lane:
    // register faults, comb-wire faults, and untouched golden lanes, through the
    // full comb-wire chain (the netlist shape). Also checks clear_forces returns
    // to the unforced fast path.
    #[cfg(feature = "aot")]
    #[test]
    fn bitparallel_aot_force_matches_interp() {
        let mut design = Design::new();
        {
            let mut m = design.module("Chain");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(1));
            let b = m.input("b", uint(1));
            let q = m.reg("q", uint(1));
            let w1 = m.wire("w1", uint(1));
            let w2 = m.wire("w2", uint(1));
            m.clock(q, clk);
            m.assign(w1, a.value() & b.value());
            m.assign(w2, w1.value() ^ q.value());
            m.next(q, w2.value());
            let o = m.output("o", uint(1));
            m.assign(o, q.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Chain").unwrap();
        let machine = lower_to_machine_program(&program);
        let h = |n: &str| compiled.find_module("Chain").unwrap().signals.iter().find(|s| s.name == n).unwrap().handle;
        let idx = |n: &str| program.signal_index(h(n)).unwrap();
        let lanes = 130; // spans >1 group so masks cross the group-major layout
        let mut interp = BitParallelSimulator::new(&machine, lanes).unwrap();
        let mut aotsim = super::BitParallelAot::compile_lanes(&machine, lanes).unwrap();
        for lane in 0..lanes {
            let (av, bv) = (lane % 2 == 0, lane % 3 != 0);
            interp.set_signal(idx("clk"), lane, true);
            interp.set_signal(idx("a"), lane, av);
            interp.set_signal(idx("b"), lane, bv);
            aotsim.set_signal(lane, idx("clk"), true);
            aotsim.set_signal(lane, idx("a"), av);
            aotsim.set_signal(lane, idx("b"), bv);
            // Fault plan: lane%4==1 → q stuck-at-1 (register), lane%4==2 → w1
            // stuck-at-0 (comb wire), lane%4==3 → q stuck-at-0; lane%4==0 golden.
            match lane % 4 {
                1 => {
                    interp.set_force(idx("q"), lane, true);
                    aotsim.set_force(lane, idx("q"), true);
                }
                2 => {
                    interp.set_force(idx("w1"), lane, false);
                    aotsim.set_force(lane, idx("w1"), false);
                }
                3 => {
                    interp.set_force(idx("q"), lane, false);
                    aotsim.set_force(lane, idx("q"), false);
                }
                _ => {}
            }
        }
        for cyc in 0..12 {
            interp.tick();
            aotsim.tick();
            for sig in ["o", "q", "w1", "w2"] {
                let si = idx(sig);
                for lane in 0..lanes {
                    assert_eq!(
                        interp.get_signal(si, lane),
                        aotsim.get_signal(lane, si),
                        "{sig}@lane{lane} cyc{cyc}"
                    );
                }
            }
        }
        // Forced lanes clamp at the output; a golden lane must still differ from a
        // stuck-at-1 lane at some point (faults are real, not no-ops).
        assert!(aotsim.get_signal(1, idx("q")), "q stuck-at-1 must hold");
        assert!(!aotsim.get_signal(3, idx("q")), "q stuck-at-0 must hold");
        // clear_forces returns to the unforced fast path and stays bit-exact.
        interp.clear_forces();
        aotsim.clear_forces();
        for cyc in 0..6 {
            interp.tick();
            aotsim.tick();
            for lane in 0..lanes {
                assert_eq!(interp.get_signal(idx("o"), lane), aotsim.get_signal(lane, idx("o")), "post-clear o@{lane} cyc{cyc}");
            }
        }
    }
}

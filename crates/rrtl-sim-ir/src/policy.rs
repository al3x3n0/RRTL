//! Backend-aware optimization policy.
//!
//! The individual optimization passes in this crate are intentionally small and
//! measurement-driven. This module is the conservative coordination layer: it
//! chooses which already-safe static rewrites to apply for a target backend,
//! records deferred workload-aware codegen choices, and returns a report that
//! examples/runtimes can print or inspect.

use crate::specialize::{rebalance_mux_chains_program, slot_allocate_program, specialize_program};
use crate::tabulate::tabulate_decode_program;
use crate::{
    analyze_backend_affinity, cone_of_influence, lower_to_machine_program, slice_present,
    BackendAffinityRecommendation, BackendAffinityReport, ErrorReport, PackedMachineProgram,
    PackedProgram,
};
use rrtl_ir::Diagnostic;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizationBackend {
    ScalarInterpreter,
    PackedCpu,
    SimdCpu,
    GpuInterpreter,
    ScalarJit,
    VectorJit,
    Aot,
    BitParallel,
    BitSlice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizationGoal {
    Conservative,
    BatchThroughput,
    SingleInstanceLatency,
    GpuThroughput,
    CompileTime,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizationPass {
    ObservabilitySlice,
    Specialize,
    DecodeTabulate,
    MuxRebalance,
    SlotAllocate,
    AotCaptureRegions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AotCaptureRegionPolicy {
    Disabled,
    /// Profile predicate behavior, then compile only structurally profitable
    /// shared-predicate capture regions.
    Profiled,
    /// Also benchmark residual local-control-flow composition and require the
    /// tuner's measured margin before selecting it.
    Tuned,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizationRequest {
    pub goal: OptimizationGoal,
    pub observed_signals: Vec<usize>,
    pub observed_memories: Vec<usize>,
}

impl OptimizationRequest {
    pub fn new(goal: OptimizationGoal) -> Self {
        Self {
            goal,
            observed_signals: Vec::new(),
            observed_memories: Vec::new(),
        }
    }

    pub fn observe_signals(mut self, signals: impl Into<Vec<usize>>) -> Self {
        self.observed_signals = signals.into();
        self
    }

    pub fn observe_memories(mut self, memories: impl Into<Vec<usize>>) -> Self {
        self.observed_memories = memories.into();
        self
    }

    fn has_observations(&self) -> bool {
        !self.observed_signals.is_empty() || !self.observed_memories.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizationPolicy {
    pub backend: OptimizationBackend,
    pub goal: OptimizationGoal,
    pub observed_signals: Vec<usize>,
    pub observed_memories: Vec<usize>,
    pub enable_observability_slice: bool,
    pub enable_specialize: bool,
    pub enable_decode_tabulate: bool,
    pub decode_key_max: u32,
    pub enable_mux_rebalance: bool,
    pub enable_slot_allocate: bool,
    pub aot_capture_regions: AotCaptureRegionPolicy,
}

impl OptimizationPolicy {
    pub fn for_backend_goal(backend: OptimizationBackend, goal: OptimizationGoal) -> Self {
        let latency = goal == OptimizationGoal::SingleInstanceLatency;
        Self {
            backend,
            goal,
            observed_signals: Vec::new(),
            observed_memories: Vec::new(),
            enable_observability_slice: false,
            enable_specialize: goal != OptimizationGoal::CompileTime,
            enable_decode_tabulate: latency && backend == OptimizationBackend::ScalarJit,
            decode_key_max: 16,
            enable_mux_rebalance: latency && backend == OptimizationBackend::ScalarJit,
            // Reusing slots trades fused operations for lower peak storage.
            // Opt in only when the design does not fit the available memory.
            enable_slot_allocate: false,
            aot_capture_regions: if latency && backend == OptimizationBackend::Aot {
                AotCaptureRegionPolicy::Profiled
            } else {
                AotCaptureRegionPolicy::Disabled
            },
        }
    }

    pub fn observe_signals(mut self, signals: impl Into<Vec<usize>>) -> Self {
        self.observed_signals = signals.into();
        self.enable_observability_slice = true;
        self
    }

    pub fn observe_memories(mut self, memories: impl Into<Vec<usize>>) -> Self {
        self.observed_memories = memories.into();
        self.enable_observability_slice = true;
        self
    }

    pub fn with_pass(mut self, pass: OptimizationPass, enabled: bool) -> Self {
        match pass {
            OptimizationPass::ObservabilitySlice => self.enable_observability_slice = enabled,
            OptimizationPass::Specialize => self.enable_specialize = enabled,
            OptimizationPass::DecodeTabulate => self.enable_decode_tabulate = enabled,
            OptimizationPass::MuxRebalance => self.enable_mux_rebalance = enabled,
            OptimizationPass::SlotAllocate => self.enable_slot_allocate = enabled,
            OptimizationPass::AotCaptureRegions => {
                self.aot_capture_regions = if enabled {
                    AotCaptureRegionPolicy::Profiled
                } else {
                    AotCaptureRegionPolicy::Disabled
                }
            }
        }
        self
    }

    pub fn with_aot_capture_regions(mut self, mode: AotCaptureRegionPolicy) -> Self {
        self.aot_capture_regions = mode;
        self
    }

    pub fn effective_aot_capture_regions(&self) -> AotCaptureRegionPolicy {
        if self.backend == OptimizationBackend::Aot
            && self.goal == OptimizationGoal::SingleInstanceLatency
        {
            self.aot_capture_regions
        } else {
            AotCaptureRegionPolicy::Disabled
        }
    }
}

impl Default for OptimizationPolicy {
    fn default() -> Self {
        Self::for_backend_goal(OptimizationBackend::SimdCpu, OptimizationGoal::Conservative)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OptimizationReport {
    pub steps: Vec<OptimizationStep>,
    pub advisories: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizationStep {
    pub pass: OptimizationPass,
    pub applied: bool,
    pub before: usize,
    pub after: usize,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryInitializer {
    pub memory: usize,
    pub values: std::sync::Arc<Vec<u128>>,
}

impl MemoryInitializer {
    pub fn validate_for_machine(&self, machine: &PackedMachineProgram) -> Result<(), ErrorReport> {
        let memory = machine.source.memories.get(self.memory).ok_or_else(|| {
            policy_error(format!(
                "memory initializer targets memory #{} but machine has {} memories",
                self.memory,
                machine.source.memories.len()
            ))
        })?;
        if self.values.len() != memory.depth {
            return Err(policy_error(format!(
                "memory initializer for `{}` has {} words, expected {}",
                memory.name,
                self.values.len(),
                memory.depth
            )));
        }
        if memory.data_layout.width > 128 {
            return Err(policy_error(format!(
                "memory initializer for `{}` targets {}-bit words; JIT state buffers support up to 128 bits",
                memory.name, memory.data_layout.width
            )));
        }
        Ok(())
    }

    pub fn jit_state_word_base(
        &self,
        machine: &PackedMachineProgram,
    ) -> Result<usize, ErrorReport> {
        self.validate_for_machine(machine)?;
        let prior_memory_slots: usize = machine
            .source
            .memories
            .iter()
            .take(self.memory)
            .map(|memory| memory.depth)
            .sum();
        Ok((machine.source.signals.len() + prior_memory_slots) * 2)
    }

    pub fn apply_to_jit_state_words(
        &self,
        machine: &PackedMachineProgram,
        state_words: &mut [i64],
    ) -> Result<(), ErrorReport> {
        let base = self.jit_state_word_base(machine)?;
        let end = base + self.values.len() * 2;
        if state_words.len() < end {
            return Err(policy_error(format!(
                "JIT state buffer has {} words, but memory initializer needs through word {}",
                state_words.len(),
                end
            )));
        }
        for (offset, &word) in self.values.iter().enumerate() {
            state_words[base + offset * 2] = word as u64 as i64;
            state_words[base + offset * 2 + 1] = (word >> 64) as u64 as i64;
        }
        Ok(())
    }

    #[cfg(feature = "jit")]
    pub fn apply_to_jit(
        &self,
        machine: &PackedMachineProgram,
        jit: &mut crate::jit::JitSimulator,
    ) -> Result<(), ErrorReport> {
        self.validate_for_machine(machine)?;
        jit.set_memory(self.memory, &self.values);
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedOptimizationResult {
    pub program: PackedProgram,
    pub report: OptimizationReport,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineOptimizationResult {
    pub machine: PackedMachineProgram,
    pub report: OptimizationReport,
    /// These images are also installed automatically by simulator constructors.
    /// This view is available for callers that supply their own raw JIT buffers.
    pub memory_initializers: Vec<MemoryInitializer>,
}

impl MachineOptimizationResult {
    pub fn validate_memory_initializers(&self) -> Result<(), ErrorReport> {
        for initializer in &self.memory_initializers {
            initializer.validate_for_machine(&self.machine)?;
        }
        Ok(())
    }

    pub fn apply_memory_initializers_to_jit_state_words(
        &self,
        state_words: &mut [i64],
    ) -> Result<(), ErrorReport> {
        for initializer in &self.memory_initializers {
            initializer.apply_to_jit_state_words(&self.machine, state_words)?;
        }
        Ok(())
    }

    #[cfg(feature = "jit")]
    pub fn apply_memory_initializers_to_jit(
        &self,
        jit: &mut crate::jit::JitSimulator,
    ) -> Result<(), ErrorReport> {
        for initializer in &self.memory_initializers {
            initializer.apply_to_jit(&self.machine, jit)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizationPolicyRecommendation {
    pub policy: OptimizationPolicy,
    pub backend_affinity: BackendAffinityReport,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecommendedOptimizationResult {
    pub recommendation: OptimizationPolicyRecommendation,
    pub packed: PackedOptimizationResult,
    pub machine: MachineOptimizationResult,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyOptimizationResult {
    pub policy: OptimizationPolicy,
    pub packed: PackedOptimizationResult,
    pub machine: MachineOptimizationResult,
}

pub fn recommend_optimization_policy(
    program: &PackedProgram,
    goal: OptimizationGoal,
) -> Result<OptimizationPolicyRecommendation, ErrorReport> {
    recommend_optimization_policy_for_request(program, &OptimizationRequest::new(goal))
}

pub fn recommend_optimization_policy_for_request(
    program: &PackedProgram,
    request: &OptimizationRequest,
) -> Result<OptimizationPolicyRecommendation, ErrorReport> {
    let analysis_program = if request.has_observations() {
        let (present_signals, present_memories) = cone_of_influence(
            program,
            &request.observed_signals,
            &request.observed_memories,
        );
        Some(slice_present(program, &present_signals, &present_memories)?.program)
    } else {
        None
    };
    let analyzed = analysis_program.as_ref().unwrap_or(program);
    let backend_affinity = analyze_backend_affinity(analyzed)?;
    let backend = match request.goal {
        OptimizationGoal::SingleInstanceLatency => OptimizationBackend::ScalarJit,
        OptimizationGoal::GpuThroughput => match backend_affinity.recommendation {
            BackendAffinityRecommendation::GpuBlocked => OptimizationBackend::SimdCpu,
            _ => OptimizationBackend::GpuInterpreter,
        },
        OptimizationGoal::BatchThroughput => match backend_affinity.recommendation {
            BackendAffinityRecommendation::SimdCpuCandidate => OptimizationBackend::SimdCpu,
            BackendAffinityRecommendation::MixedScalarSimdCandidate => {
                OptimizationBackend::VectorJit
            }
            BackendAffinityRecommendation::PackedCpuCandidate => OptimizationBackend::PackedCpu,
            BackendAffinityRecommendation::GpuBlocked
            | BackendAffinityRecommendation::ScalarPreferred => OptimizationBackend::PackedCpu,
        },
        OptimizationGoal::CompileTime => OptimizationBackend::PackedCpu,
        OptimizationGoal::Conservative => match backend_affinity.recommendation {
            BackendAffinityRecommendation::SimdCpuCandidate => OptimizationBackend::SimdCpu,
            BackendAffinityRecommendation::PackedCpuCandidate => OptimizationBackend::PackedCpu,
            _ => OptimizationBackend::PackedCpu,
        },
    };
    let mut policy = OptimizationPolicy::for_backend_goal(backend, request.goal);
    if request.has_observations() {
        policy.observed_signals = request.observed_signals.clone();
        policy.observed_memories = request.observed_memories.clone();
        policy.enable_observability_slice = true;
    }
    let mut reasons = backend_affinity.reasons.clone();
    if request.has_observations() {
        reasons.push(format!(
            "analyzed observed cone from {} signals and {} memories",
            request.observed_signals.len(),
            request.observed_memories.len()
        ));
    }
    reasons.push(format!(
        "selected {:?} policy for {:?} goal from {:?}",
        backend, request.goal, backend_affinity.recommendation
    ));
    Ok(OptimizationPolicyRecommendation {
        policy,
        backend_affinity,
        reasons,
    })
}

pub fn optimize_for_goal(
    program: &PackedProgram,
    goal: OptimizationGoal,
) -> Result<RecommendedOptimizationResult, ErrorReport> {
    optimize_with_request(program, &OptimizationRequest::new(goal))
}

pub fn optimize_with_request(
    program: &PackedProgram,
    request: &OptimizationRequest,
) -> Result<RecommendedOptimizationResult, ErrorReport> {
    let recommendation = recommend_optimization_policy_for_request(program, request)?;
    let applied = optimize_with_policy(program, &recommendation.policy)?;
    Ok(RecommendedOptimizationResult {
        recommendation,
        packed: applied.packed,
        machine: applied.machine,
    })
}

pub fn optimize_with_policy(
    program: &PackedProgram,
    policy: &OptimizationPolicy,
) -> Result<PolicyOptimizationResult, ErrorReport> {
    let packed = apply_packed_optimization_policy(program, policy)?;
    let machine_program = lower_to_machine_program(&packed.program);
    let machine = apply_machine_optimization_policy(&machine_program, policy);
    Ok(PolicyOptimizationResult {
        policy: policy.clone(),
        packed,
        machine,
    })
}

pub fn apply_packed_optimization_policy(
    program: &PackedProgram,
    policy: &OptimizationPolicy,
) -> Result<PackedOptimizationResult, ErrorReport> {
    let mut out = program.clone();
    let mut report = OptimizationReport::default();

    if policy.enable_observability_slice
        && (!policy.observed_signals.is_empty() || !policy.observed_memories.is_empty())
    {
        let before = count_packed_ops(&out);
        let (present_signals, present_memories) =
            cone_of_influence(&out, &policy.observed_signals, &policy.observed_memories);
        let kept_signals = present_signals.iter().filter(|&&x| x).count();
        let kept_memories = present_memories.iter().filter(|&&x| x).count();
        let slice = slice_present(&out, &present_signals, &present_memories)?;
        out = slice.program;
        let after = count_packed_ops(&out);
        report.steps.push(OptimizationStep {
            pass: OptimizationPass::ObservabilitySlice,
            applied: after < before,
            before,
            after,
            detail: format!(
                "kept {kept_signals}/{} signals and {kept_memories}/{} memories",
                program.signals.len(),
                program.memories.len()
            ),
        });
    }

    Ok(PackedOptimizationResult {
        program: out,
        report,
    })
}

pub fn apply_machine_optimization_policy(
    machine: &PackedMachineProgram,
    policy: &OptimizationPolicy,
) -> MachineOptimizationResult {
    let mut out = machine.clone();
    let mut report = OptimizationReport::default();
    let mut memory_initializers = Vec::new();

    if policy.aot_capture_regions != AotCaptureRegionPolicy::Disabled {
        let compatible = policy.effective_aot_capture_regions() != AotCaptureRegionPolicy::Disabled;
        report.advisories.push(if compatible {
            format!(
                "AOT {:?} capture-region selection is deferred to workload-aware codegen",
                policy.aot_capture_regions
            )
        } else {
            format!(
                "ignored AOT {:?} capture-region selection for {:?}/{:?}; capture regions are single-instance AOT codegen only",
                policy.aot_capture_regions, policy.backend, policy.goal
            )
        });
    }

    if policy.enable_specialize {
        let before = count_machine_instrs(&out);
        let (specialized, stats) = specialize_program(&out);
        out = specialized;
        let after = count_machine_instrs(&out);
        report.steps.push(OptimizationStep {
            pass: OptimizationPass::Specialize,
            applied: stats.instrs_removed() > 0,
            before,
            after,
            detail: format!(
                "{} folded, {} copies, {} dead",
                stats.folded, stats.copies, stats.dead
            ),
        });
    }

    if policy.enable_decode_tabulate {
        let before = count_machine_instrs(&out);
        let (tabulated, stats) = tabulate_decode_program(&out, policy.decode_key_max);
        if let Some(stats) = stats {
            memory_initializers.push(MemoryInitializer {
                memory: stats.rom_mem_index,
                values: stats.rom_data,
            });
            out = tabulated;
            let after = count_machine_instrs(&out);
            report.steps.push(OptimizationStep {
                pass: OptimizationPass::DecodeTabulate,
                applied: true,
                before,
                after,
                detail: format!(
                    "tabulated {} values with {} key bits into memory #{}",
                    stats.tabulated_flags,
                    stats.key_bits.len(),
                    stats.rom_mem_index
                ),
            });
        } else {
            report.steps.push(OptimizationStep {
                pass: OptimizationPass::DecodeTabulate,
                applied: false,
                before,
                after: before,
                detail: format!(
                    "no decode group found within {} key bits",
                    policy.decode_key_max
                ),
            });
        }
    }

    if policy.enable_mux_rebalance {
        let before = count_machine_instrs(&out);
        let (rebalanced, stats) = rebalance_mux_chains_program(&out);
        out = rebalanced;
        let after = count_machine_instrs(&out);
        report.steps.push(OptimizationStep {
            pass: OptimizationPass::MuxRebalance,
            applied: stats.chains > 0,
            before,
            after,
            detail: format!(
                "{} chains, deepest {}, {} ORs added",
                stats.chains, stats.deepest, stats.ors_added
            ),
        });
    }

    if policy.enable_slot_allocate {
        let before = count_machine_slots(&out);
        let (allocated, stats) = slot_allocate_program(&out);
        out = allocated;
        let after = count_machine_slots(&out);
        report.steps.push(OptimizationStep {
            pass: OptimizationPass::SlotAllocate,
            applied: stats.slots_after < stats.slots_before,
            before,
            after,
            detail: format!("max slots {} -> {}", stats.slots_before, stats.slots_after),
        });
    }

    MachineOptimizationResult {
        machine: out,
        report,
        memory_initializers,
    }
}

fn policy_error(message: impl Into<String>) -> ErrorReport {
    ErrorReport::new(vec![Diagnostic::new("E_SIM_IR_POLICY", message)])
}

fn count_packed_ops(program: &PackedProgram) -> usize {
    [
        &program.streams.async_reset_comb,
        &program.streams.comb,
        &program.streams.tick_next,
        &program.streams.tick_commit,
    ]
    .iter()
    .map(|stream| stream.iter().map(|packet| packet.ops.len()).sum::<usize>())
    .sum()
}

fn count_machine_instrs(machine: &PackedMachineProgram) -> usize {
    [
        &machine.streams.async_reset_comb,
        &machine.streams.comb,
        &machine.streams.tick_next,
        &machine.streams.tick_commit,
    ]
    .iter()
    .map(|block| {
        block
            .packets
            .iter()
            .map(|packet| packet.instrs.len())
            .sum::<usize>()
    })
    .sum()
}

fn count_machine_slots(machine: &PackedMachineProgram) -> usize {
    [
        &machine.streams.async_reset_comb,
        &machine.streams.comb,
        &machine.streams.tick_next,
        &machine.streams.tick_commit,
    ]
    .iter()
    .filter_map(|block| {
        block
            .packets
            .iter()
            .flat_map(|packet| packet.instrs.iter().map(|instr| instr.dst.0 + 1))
            .max()
    })
    .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lower_to_machine_program, lower_to_packed_program};
    use rrtl_core::{compile, Design};
    use rrtl_ir::{lit_u, mux, uint};

    #[test]
    fn policy_preset_enables_latency_passes_only_for_scalar_jit() {
        let jit = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::ScalarJit,
            OptimizationGoal::SingleInstanceLatency,
        );
        assert!(jit.enable_decode_tabulate);
        assert!(jit.enable_mux_rebalance);
        assert_eq!(
            jit.effective_aot_capture_regions(),
            AotCaptureRegionPolicy::Disabled
        );

        let vector = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::VectorJit,
            OptimizationGoal::BatchThroughput,
        );
        assert!(!vector.enable_decode_tabulate);
        assert!(!vector.enable_mux_rebalance);
        assert!(vector.enable_specialize);

        let aot = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::Aot,
            OptimizationGoal::SingleInstanceLatency,
        );
        assert_eq!(
            aot.effective_aot_capture_regions(),
            AotCaptureRegionPolicy::Profiled
        );
        assert_eq!(
            aot.clone()
                .with_aot_capture_regions(AotCaptureRegionPolicy::Tuned)
                .effective_aot_capture_regions(),
            AotCaptureRegionPolicy::Tuned
        );
        assert_eq!(
            OptimizationPolicy::for_backend_goal(
                OptimizationBackend::Aot,
                OptimizationGoal::BatchThroughput,
            )
            .with_pass(OptimizationPass::AotCaptureRegions, true)
            .effective_aot_capture_regions(),
            AotCaptureRegionPolicy::Disabled
        );
    }

    #[test]
    fn incompatible_capture_region_policy_is_reported_and_ignored() {
        let machine = decode_machine_program();
        let policy = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::VectorJit,
            OptimizationGoal::BatchThroughput,
        )
        .with_aot_capture_regions(AotCaptureRegionPolicy::Tuned);
        let result = apply_machine_optimization_policy(&machine, &policy);
        assert_eq!(
            policy.effective_aot_capture_regions(),
            AotCaptureRegionPolicy::Disabled
        );
        assert!(result.report.advisories.iter().any(|advisory| {
            advisory.contains("ignored AOT Tuned capture-region selection")
                && advisory.contains("single-instance AOT")
        }));
    }

    #[test]
    fn recommends_simd_policy_for_simple_batch_datapath() {
        let mut design = Design::new();
        {
            let mut m = design.module("Dp");
            let a = m.input("a", uint(32));
            let b = m.input("b", uint(32));
            let y = m.output("y", uint(32));
            m.assign(y, (a.value() + b.value()) ^ lit_u(0x55aa, 32));
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Dp").unwrap();

        let rec =
            recommend_optimization_policy(&program, OptimizationGoal::BatchThroughput).unwrap();
        assert_eq!(rec.policy.backend, OptimizationBackend::SimdCpu);
        assert!(rec.policy.enable_specialize);
        assert!(!rec.reasons.is_empty());
    }

    #[test]
    fn optimize_for_goal_runs_packed_and_machine_pipeline() {
        let mut design = Design::new();
        {
            let mut m = design.module("Dp");
            let clk = m.input("clk", uint(1));
            let a = m.input("a", uint(64));
            let q = m.reg("q", uint(64));
            m.clock(q, clk);
            m.next(q, a.value() * lit_u(640, 64));
            let y = m.output("y", uint(64));
            m.assign(y, q.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Dp").unwrap();

        let result = optimize_for_goal(&program, OptimizationGoal::BatchThroughput).unwrap();
        assert_eq!(
            result.recommendation.policy.goal,
            OptimizationGoal::BatchThroughput
        );
        // A sparse constant multiplier must stay a single packed operation.
        assert_eq!(result.packed.program, program);
        let gpu = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::GpuInterpreter,
            OptimizationGoal::GpuThroughput,
        );
        assert!(!gpu.enable_slot_allocate);
        assert!(
            gpu.clone()
                .with_pass(OptimizationPass::SlotAllocate, true)
                .enable_slot_allocate
        );
        let packed = apply_packed_optimization_policy(&program, &gpu).unwrap();
        assert_eq!(packed.program, program);
        assert!(result
            .machine
            .report
            .steps
            .iter()
            .any(|s| s.pass == OptimizationPass::Specialize));
    }

    #[test]
    fn optimize_with_policy_runs_explicit_pipeline() {
        let mut design = Design::new();
        let y;
        {
            let mut m = design.module("Explicit");
            let a = m.input("a", uint(32));
            y = m.output("y", uint(32));
            m.assign(y, a.value() + lit_u(0, 32));
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Explicit").unwrap();
        let y_idx = program.signal_index(y).unwrap();
        let policy = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::ScalarJit,
            OptimizationGoal::SingleInstanceLatency,
        )
        .observe_signals(vec![y_idx]);

        let result = optimize_with_policy(&program, &policy).unwrap();
        assert_eq!(result.policy, policy);
        assert!(result
            .packed
            .report
            .steps
            .iter()
            .any(|s| s.pass == OptimizationPass::ObservabilitySlice));
        assert!(result
            .machine
            .report
            .steps
            .iter()
            .any(|s| s.pass == OptimizationPass::Specialize));
    }

    #[test]
    fn optimize_with_request_applies_observability_slice() {
        let mut design = Design::new();
        let (a, b, y0);
        {
            let mut m = design.module("Obs");
            a = m.input("a", uint(32));
            b = m.input("b", uint(32));
            y0 = m.output("y0", uint(32));
            let y1 = m.output("y1", uint(32));
            m.assign(y0, a.value() + lit_u(1, 32));
            m.assign(y1, b.value() + lit_u(2, 32));
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Obs").unwrap();
        let y0_idx = program.signal_index(y0).unwrap();

        let request = OptimizationRequest::new(OptimizationGoal::SingleInstanceLatency)
            .observe_signals(vec![y0_idx]);
        let result = optimize_with_request(&program, &request).unwrap();
        assert!(result.recommendation.policy.enable_observability_slice);
        assert!(result
            .packed
            .report
            .steps
            .iter()
            .any(|s| s.pass == OptimizationPass::ObservabilitySlice && s.applied));
        assert!(result
            .packed
            .program
            .signals
            .iter()
            .any(|s| s.source == Some(a)));
        assert!(!result
            .packed
            .program
            .signals
            .iter()
            .any(|s| s.source == Some(b)));
    }

    #[test]
    fn packed_policy_applies_observability_slice() {
        let mut design = Design::new();
        let (a, b, y0);
        {
            let mut m = design.module("Top");
            a = m.input("a", uint(32));
            b = m.input("b", uint(32));
            let y1 = m.output("y1", uint(32));
            y0 = m.output("y0", uint(32));
            m.assign(y0, a.value() + lit_u(1, 32));
            m.assign(y1, b.value() * lit_u(7, 32));
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Top").unwrap();
        let y0_idx = program.signal_index(y0).unwrap();

        let policy = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::ScalarJit,
            OptimizationGoal::SingleInstanceLatency,
        )
        .observe_signals(vec![y0_idx]);
        let result = apply_packed_optimization_policy(&program, &policy).unwrap();

        assert!(result
            .report
            .steps
            .iter()
            .any(|s| { s.pass == OptimizationPass::ObservabilitySlice && s.applied }));
        assert!(result.program.signals.iter().any(|s| s.source == Some(a)));
        assert!(!result.program.signals.iter().any(|s| s.source == Some(b)));
        assert!(result.program.signals.iter().any(|s| s.source == Some(y0)));
        assert!(result.program.signal_index(a).is_some());
    }

    #[test]
    fn machine_policy_specializes_and_rebalances() {
        let mut design = Design::new();
        {
            let mut m = design.module("Chain");
            let clk = m.input("clk", uint(1));
            let base = m.input("base", uint(8));
            let mut expr = base.value();
            for i in (0..12).rev() {
                let c = m.input(&format!("c{i}"), uint(1));
                expr = mux(c.value(), lit_u(i as u128, 8), expr);
            }
            let q = m.reg("q", uint(8));
            m.clock(q, clk);
            m.next(q, expr + lit_u(0, 8));
            let o = m.output("o", uint(8));
            m.assign(o, q.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Chain").unwrap();
        let machine = lower_to_machine_program(&program);
        let policy = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::ScalarJit,
            OptimizationGoal::SingleInstanceLatency,
        )
        .with_pass(OptimizationPass::DecodeTabulate, false);

        let result = apply_machine_optimization_policy(&machine, &policy);
        assert!(result
            .report
            .steps
            .iter()
            .any(|s| s.pass == OptimizationPass::Specialize));
        assert!(result
            .report
            .steps
            .iter()
            .any(|s| { s.pass == OptimizationPass::MuxRebalance && s.applied }));
        assert!(result.memory_initializers.is_empty());
    }

    #[test]
    fn machine_policy_validates_decode_memory_initializers() {
        let machine = decode_machine_program();
        let policy = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::ScalarJit,
            OptimizationGoal::SingleInstanceLatency,
        )
        .with_pass(OptimizationPass::Specialize, false)
        .with_pass(OptimizationPass::MuxRebalance, false);

        let result = apply_machine_optimization_policy(&machine, &policy);
        assert!(result
            .report
            .steps
            .iter()
            .any(|s| { s.pass == OptimizationPass::DecodeTabulate && s.applied }));
        assert_eq!(result.memory_initializers.len(), 1);
        result.validate_memory_initializers().unwrap();
        assert_eq!(
            result.machine.source.initial.memory_images,
            result.memory_initializers
        );

        let initializer = &result.memory_initializers[0];
        let base = initializer.jit_state_word_base(&result.machine).unwrap();
        let total_memory_slots: usize = result
            .machine
            .source
            .memories
            .iter()
            .map(|memory| memory.depth)
            .sum();
        let mut state_words =
            vec![0i64; (result.machine.source.signals.len() + total_memory_slots) * 2];
        result
            .apply_memory_initializers_to_jit_state_words(&mut state_words)
            .unwrap();

        assert_eq!(
            state_words[base] as u64 as u128,
            initializer.values[0] as u64 as u128
        );
        assert_eq!(
            state_words[base + 1] as u64 as u128,
            initializer.values[0] >> 64
        );
    }

    #[test]
    fn memory_initializer_rejects_stale_shape() {
        let machine = decode_machine_program();
        let policy = OptimizationPolicy::for_backend_goal(
            OptimizationBackend::ScalarJit,
            OptimizationGoal::SingleInstanceLatency,
        )
        .with_pass(OptimizationPass::Specialize, false)
        .with_pass(OptimizationPass::MuxRebalance, false);
        let result = apply_machine_optimization_policy(&machine, &policy);
        let mut initializer = result.memory_initializers[0].clone();
        std::sync::Arc::make_mut(&mut initializer.values).pop();

        let err = initializer
            .validate_for_machine(&result.machine)
            .unwrap_err();
        assert!(err.to_string().contains("expected"));
    }

    fn decode_machine_program() -> PackedMachineProgram {
        let mut design = Design::new();
        {
            let mut m = design.module("Tab");
            let clk = m.input("clk", uint(1));
            let trig = m.input("trig", uint(1));
            let instr = m.input("instr", uint(8));

            let r1 = m.reg("r1", uint(1));
            let r2 = m.reg("r2", uint(1));
            let rd = m.reg("rd", uint(4));
            let acc = m.reg("acc", uint(8));
            for r in [r1, r2, rd, acc] {
                m.clock(r, clk);
            }
            m.next(
                r1,
                mux(
                    trig.value(),
                    instr.value().slice(0, 4).eq_expr(lit_u(1, 4)),
                    r1.value(),
                ),
            );
            m.next(
                r2,
                mux(
                    trig.value(),
                    instr.value().slice(0, 4).eq_expr(lit_u(2, 4)),
                    r2.value(),
                ),
            );
            m.next(rd, mux(trig.value(), instr.value().slice(0, 4), rd.value()));
            m.next(
                acc,
                acc.value() + r1.value().zext(8) + r2.value().zext(8) + rd.value().zext(8),
            );
            let o = m.output("o", uint(8));
            m.assign(o, acc.value());
        }
        let compiled = compile(&design).unwrap();
        let program = lower_to_packed_program(&compiled, "Tab").unwrap();
        lower_to_machine_program(&program)
    }
}

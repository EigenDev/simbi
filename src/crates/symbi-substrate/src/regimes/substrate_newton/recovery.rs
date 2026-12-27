// =============================================================================
// recovery.rs
//
// derive stage reads from the active recovery manifests.
// usage:
//   kernels.prepare_recovery(&sim, &mut plans, rounds)?;
// =============================================================================

use super::{AdiabaticSubstrateKernelSet, FieldStore, MemoryStorage, OrderedNumeric, Scalar};
use crate::regimes::gas_dye::Operation;
use crate::regimes::substrate_kernels::kernel_bindings;
use std::num::NonZeroUsize;
use symbi_exec::plan::{Choice, HostPlan, HostPlans};
use symbi_ir::{FieldRef, StateSlot};
use symbi_sim::stage::{FieldSet, PhaseKind};
use symbi_sim::stage_readiness::{Part, StageInput, Version};
use symbi_xpu::HostMemory;

pub(super) fn run<
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    const D: usize,
    const DOF: usize,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    plan: Option<&HostPlan<D>>,
) {
    let pre = sim
        .fields
        .prim
        .pre_field()
        .expect("Newtonian requires prim.pre");
    Operation::Recover { gamma }
        .launches(sim, plan)
        .run(sim, pre);
}

/// placement checks the reads of both possible schedules. the launch context
/// on a tile thread can select a different schedule from the planner's.
pub(super) fn inputs<
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    const D: usize,
    const DOF: usize,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    plan: Option<&HostPlan<D>>,
) -> Option<Vec<StageInput>> {
    let operation = Operation::Recover { gamma };
    let separate = operation.launches(sim, None);
    let candidate = plan
        .filter(|p| p.choice() == Choice::Fused)
        .map(|_| operation.candidate());
    let conserved = separate.names().chain(candidate).all(|name| {
        kernel_bindings(name).iter().all(|(field, written)| {
            *written
                || matches!(
                    field,
                    FieldRef::State {
                        slot: StateSlot::Cons,
                        ..
                    }
                )
        })
    });
    conserved.then(|| {
        vec![StageInput {
            field: FieldSet::CONS,
            part: Part::Interior,
            version: Version::AfterHook(PhaseKind::C2p),
            reach: 0,
        }]
    })
}

impl<Sc: Scalar + OrderedNumeric> AdiabaticSubstrateKernelSet<HostMemory, Sc, 2> {
    /// measure recovery on scratch fields once per host layout and policy.
    pub fn prepare_recovery(
        &mut self,
        sim: &FieldStore<2, 2, HostMemory, Sc>,
        plans: &mut HostPlans<2>,
        rounds: NonZeroUsize,
    ) -> symbi_xpu::Result<Choice> {
        Operation::Recover { gamma: self.gamma }.prepare(
            &mut self.recovery_plan,
            sim,
            plans,
            rounds,
        )
    }

    /// prepare the recovery issued as a concurrent tile task. the initial
    /// recovery and ordered stages keep the calling thread's own plan.
    pub fn prepare_tile_recovery(
        &mut self,
        sim: &FieldStore<2, 2, HostMemory, Sc>,
        plans: &mut HostPlans<2>,
        rounds: NonZeroUsize,
    ) -> symbi_xpu::Result<Choice> {
        let operation = Operation::Recover { gamma: self.gamma };
        let slot = &mut self.tile_recovery_plan;
        symbi_exec::policy::on_tile_thread(|| operation.prepare(slot, sim, plans, rounds))
    }
}

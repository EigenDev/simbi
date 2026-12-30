// =============================================================================
// post.rs
//
// apply operations that follow the stage sequence.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{FieldSet, FieldStore, KernelSet, MemoryStorage, prof, recover_primitives};

// =============================================================================
// the post-step recipe: the operators every driver applies once per step after the RK
// combination, in the method's order, each declaring what it reads and writes and whether
// it leaves the cut halos stale. one executor folds it; the driver supplies the execution
// context, which places each tile's work, combines a per-tile count, and refreshes the halos
// where the recipe says an operation invalidated them.
// =============================================================================

/// a post-step operator
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOp {
    /// the constant-nu or alpha viscous transport: reads the primitive velocity one cell into
    /// the halo and writes the interior momentum (and energy on an energy-carrying regime),
    /// so the primitives it leaves predate the conserved state until they are recovered
    Viscous,
    /// horizon excision: the fill sweeps read the rim's primitives, each writes the excised
    /// cells, and the rebuild recovers their conserved state; a neighbor's rim read needs the
    /// refreshed halo after every sweep and after the rebuild
    Excise,
}

/// whether the primitives must be recovered from the conserved state after an operation:
/// an operation that writes the conserved interior leaves the stored primitives inconsistent
/// with it, and the next reconstruction and the next checkpoint read the primitives
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recover {
    None,
    Primitives,
}

/// whether an operation leaves every tile's cut halo stale for the next reader: once after
/// it, or after every one of its passes. a refresh moves the primitives the tiles hold, so
/// it follows the recovery; an exchange of stale primitives satisfies nothing
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refresh {
    None,
    Halos,
    HalosPerPass,
}

pub struct StepPhase {
    pub name: &'static str,
    pub op: StepOp,
    pub reads: FieldSet,
    pub writes: FieldSet,
    pub recover: Recover,
    pub refresh: Refresh,
    /// the property a driver names when it refuses the operation
    pub property: &'static str,
}

impl StepPhase {
    /// whether the operation acts on `store` under `kernel` at all; a phase that does not act
    /// runs none of its recovery or refresh, so an inviscid, unexcised run is untouched
    pub fn applies<const D: usize, const DOF: usize, Mem, Sc, K>(
        &self,
        store: &FieldStore<D, DOF, Mem, Sc>,
        kernel: &K,
    ) -> bool
    where
        Mem: MemoryStorage,
        Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
        K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
    {
        match self.op {
            StepOp::Viscous => kernel.is_viscous(),
            StepOp::Excise => kernel.excise_pass_count(store) > 0,
        }
    }
}

/// the property of the first operator of the post-step recipe that acts on any of `stores`
/// under its kernel set, in the recipe's order, or `None` for a run the stages of a step
/// advance whole. a march that folds the stages alone asks this before its first step and
/// refuses the run by the property's name
pub fn post_step_demand<const D: usize, const DOF: usize, Mem, Sc, K>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    kernels: &[&K],
) -> Option<&'static str>
where
    Mem: MemoryStorage,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    POST_STEP_PIPELINE
        .iter()
        .find(|phase| (0..stores.len()).any(|kk| phase.applies(stores[kk], kernels[kk])))
        .map(|phase| phase.property)
}

/// the canonical post-step order. this list is the sequence; every driver folds it.
pub const POST_STEP_PIPELINE: &[StepPhase] = &[
    StepPhase {
        name: "viscous",
        op: StepOp::Viscous,
        reads: FieldSet::PRIM,
        writes: FieldSet::CONS,
        recover: Recover::Primitives,
        refresh: Refresh::Halos,
        property: "viscous transport",
    },
    StepPhase {
        name: "excise",
        op: StepOp::Excise,
        reads: FieldSet::PRIM,
        writes: FieldSet::CONS.or(FieldSet::PRIM),
        recover: Recover::None,
        refresh: Refresh::HalosPerPass,
        property: "horizon excision",
    },
];

/// a post-step operation that left an interior cell unrecoverable: the step was accepted, so
/// the driver ends the run coherently with the phase and the cell named rather than publish
/// the state
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostStepError {
    pub phase: &'static str,
    pub detail: String,
}

impl std::fmt::Display for PostStepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the {} pass left the accepted state unrecoverable: {}", self.phase, self.detail)
    }
}

/// the refresh of the cut halos a post-step operation asks for: after a phase's operation and
/// recovery, after excision sweep `pass`, or after the excision rebuild. a driver whose
/// exchanges are named points maps each to its own point
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshAt {
    Phase,
    ExciseSweep(usize),
    ExciseRebuild,
}

/// what a driver supplies under the post-step recipe: where each tile's work runs, how a
/// per-tile count is combined across every tile the step spans, and how the cut halos are
/// made current after an operation wrote its interior.
pub trait StepContext<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric = f64> {
    /// run `f` where tile `k` lives
    fn on_tile(&self, k: usize, f: &mut dyn FnMut());
    /// the largest of a per-tile count over every tile the step spans
    fn combine_max(&mut self, local: usize) -> usize;
    /// every tile's cut halo made current from its neighbors' interiors, for the refresh `at`
    fn refresh_halos(&mut self, stores: &[&FieldStore<D, DOF, Mem, Sc>], at: RefreshAt);
    /// the exact sums over every tile the step spans from the sums over this context's tiles,
    /// one for one, where this context holds them: the tiles of one process are the whole step,
    /// and a participant of a distributed step that leaves its sums with the one that books the
    /// receipts holds none
    fn combine_sums(&mut self, local: Vec<symbi_algebra::ExactSum>) -> Option<Vec<symbi_algebra::ExactSum>> {
        Some(local)
    }
}

/// the context of a step over one grid: the work runs in place, a count is its own maximum,
/// and a halo refresh is the grid's own physical fill, which the next stage runs anyway
pub struct SingleGridStep;

impl<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric> StepContext<D, DOF, Mem, Sc> for SingleGridStep {
    fn on_tile(&self, _k: usize, f: &mut dyn FnMut()) {
        f()
    }
    fn combine_max(&mut self, local: usize) -> usize {
        local
    }
    fn refresh_halos(&mut self, _stores: &[&FieldStore<D, DOF, Mem, Sc>], _at: RefreshAt) {}
}

/// fold the canonical post-step recipe over `stores`, `select` choosing the operators this
/// fold runs (a refined level runs the viscous transport on its finest levels alone)
pub fn fold_post_step<const D: usize, const DOF: usize, Mem, K, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    kernels: &[&K],
    dt: f64,
    cx: &mut impl StepContext<D, DOF, Mem, Sc>,
    select: impl Fn(StepOp) -> bool,
) -> Result<(), PostStepError>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_post_step_with(POST_STEP_PIPELINE, stores, kernels, dt, cx, select)
}

/// the excision at the end of an accepted stage: the post-step recipe's excision phase, the
/// same sweeps, rebuild and mask, folded through the driver's context so a tiled driver refreshes
/// its cut halos after every sweep and after the rebuild, then every tile's physical ghosts
/// refilled from the filled interior. the recovery writes its candidate primitives on a rejected
/// cell, so without this fill an excised cell rejected in this stage would carry that candidate
/// into the next stage's flux sweep; with it, every flux sweep and the first-order redo's stage
/// input read the vacuum floor across the excised region. the fill writes the live conserved and
/// primitive fields alone: the step-entry and stage-input snapshots keep their meaning, and the
/// staggered faces stay with the constrained transport. the sweep count is combined over every
/// tile the step spans, so a step with no excision region anywhere issues no call, and a tile
/// without one takes every refresh its neighbors take.
pub fn fold_stage_excision<const D: usize, const DOF: usize, Mem, K, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    kernels: &[&K],
    cx: &mut impl StepContext<D, DOF, Mem, Sc>,
) -> Result<(), PostStepError>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let local = (0..stores.len()).map(|k| kernels[k].excise_pass_count(stores[k])).max().unwrap_or(0);
    if cx.combine_max(local) == 0 {
        return Ok(());
    }
    fold_post_step(stores, kernels, 0.0, cx, |op| op == StepOp::Excise)?;
    for k in 0..stores.len() {
        cx.on_tile(k, &mut || prof("ghost_fill", || kernels[k].ghost_fill(stores[k])));
    }
    Ok(())
}

/// fold a post-step table over `stores`. a phase that acts on a tile runs its operation on
/// every tile, then, as the table declares, recovers every tile's interior primitives from
/// the conserved state and fills its physical ghosts, then refreshes the cut halos through
/// the context, in that order, so the halos the tiles exchange are the recovered primitives.
/// a recovery that leaves an interior cell unrecoverable ends the fold with the cell named.
pub fn fold_post_step_with<const D: usize, const DOF: usize, Mem, K, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric>(
    table: &[StepPhase],
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    kernels: &[&K],
    dt: f64,
    cx: &mut impl StepContext<D, DOF, Mem, Sc>,
    select: impl Fn(StepOp) -> bool,
) -> Result<(), PostStepError>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let n = stores.len();
    for phase in table {
        if !select(phase.op) {
            continue;
        }
        match phase.op {
            StepOp::Viscous => {
                if !(0..n).any(|k| phase.applies(stores[k], kernels[k])) {
                    continue;
                }
                // the operator's receipt: the wall torque and stress work it books, and its change of
                // total energy, kinetic energy and angular momentum over the domain
                let booking = crate::conservation_ledger::scope_is_open();
                // the integrals ahead of the operator: `Some` where the receipt is booked at all,
                // holding the whole grid's values on the participant that books them
                let before = if booking {
                    prof("receipts", || {
                        let before = match local_partition_sums(stores, kernels, cx) {
                            Some(sums) => Some(cx.combine_sums(vec![sums.energy, sums.kinetic, sums.angular_momentum]).map(|whole| partition_of(&whole))),
                            None if n == 1 => kernels[0].energy_partition(stores[0]).map(Some),
                            None => None,
                        };
                        // the wall totals accumulated before this application belong to no receipt
                        for k in 0..n {
                            kernels[k].take_viscous_wall_totals();
                            kernels[k].take_viscous_wall_rate_sums();
                        }
                        before
                    })
                } else {
                    None
                };
                for k in 0..n {
                    cx.on_tile(k, &mut || prof("viscous", || kernels[k].viscous(stores[k], dt)));
                }
                if let Some(before) = before {
                    prof("receipts", || {
                        let rounded: Vec<(f64, f64)> = kernels.iter().map(|k| k.take_viscous_wall_totals()).collect();
                        let rates = local_wall_rate_sums(kernels);
                        // the total an empty accumulation takes on from one application's rate
                        let total = |torque: &symbi_algebra::ExactSum, work: &symbi_algebra::ExactSum| (0.0 + torque.value() * dt, 0.0 + work.value() * dt);
                        // the integrals after the operator and the wall rates combine in one pass
                        let receipt = match local_partition_sums(stores, kernels, cx) {
                            Some(sums) => {
                                let mut local = vec![sums.energy, sums.kinetic, sums.angular_momentum];
                                local.extend(rates.into_iter().flat_map(|(torque, work)| [torque, work]));
                                cx.combine_sums(local).map(|whole| (partition_of(&whole), if whole.len() == 5 { total(&whole[3], &whole[4]) } else { rounded[0] }))
                            }
                            None => {
                                let after = kernels[0].energy_partition(stores[0]).expect("an energy partition before the operator and none after");
                                Some((after, rates.map_or(rounded[0], |(torque, work)| total(&torque, &work))))
                            }
                        };
                        if let (Some(before), Some((after, walls))) = (before, receipt) {
                            crate::conservation_ledger::record_viscous(&crate::conservation_ledger::ViscousReceipt {
                                torque_in: walls.0,
                                work_in: walls.1,
                                energy_change: after.energy - before.energy,
                                kinetic_change: after.kinetic - before.kinetic,
                                angular_momentum_change: after.angular_momentum - before.angular_momentum,
                            });
                        }
                    });
                }
                if phase.recover == Recover::Primitives {
                    recover_primitives(phase, stores, kernels, cx)?;
                }
                if phase.refresh != Refresh::None {
                    cx.refresh_halos(stores, RefreshAt::Phase);
                }
            }
            // the sweep count is combined over every tile the step spans, so a tile without an
            // excision region takes every refresh its neighbors take
            StepOp::Excise => {
                let local = (0..n).map(|k| kernels[k].excise_pass_count(stores[k])).max().unwrap_or(0);
                let passes = cx.combine_max(local);
                if passes == 0 {
                    continue;
                }
                for pass in 0..passes {
                    for k in 0..n {
                        cx.on_tile(k, &mut || kernels[k].excise_sweep(stores[k]));
                    }
                    if phase.refresh == Refresh::HalosPerPass {
                        cx.refresh_halos(stores, RefreshAt::ExciseSweep(pass));
                    }
                }
                for k in 0..n {
                    cx.on_tile(k, &mut || kernels[k].excise_finalize(stores[k]));
                }
                if phase.refresh != Refresh::None {
                    cx.refresh_halos(stores, RefreshAt::ExciseRebuild);
                }
            }
        }
    }
    Ok(())
}

/// the exact volume sums of total energy, kinetic energy and angular momentum over this context's
/// tiles, merged, where every kernel set keeps them
fn local_partition_sums<const D: usize, const DOF: usize, Mem, K, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    kernels: &[&K],
    cx: &mut impl StepContext<D, DOF, Mem, Sc>,
) -> Option<crate::substrate_seam::EnergyPartitionSums>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let mut merged: Option<crate::substrate_seam::EnergyPartitionSums> = None;
    for k in 0..stores.len() {
        let mut sums = None;
        cx.on_tile(k, &mut || sums = kernels[k].energy_partition_sums(stores[k]));
        match (sums?, &mut merged) {
            (part, Some(held)) => held.merge(&part),
            (part, None) => merged = Some(part),
        }
    }
    merged
}

/// the integrals three whole-grid sums round to, each once: total energy, kinetic energy and
/// angular momentum lead `whole`
fn partition_of(whole: &[symbi_algebra::ExactSum]) -> crate::substrate_seam::EnergyPartition {
    crate::substrate_seam::EnergyPartition { energy: whole[0].value(), kinetic: whole[1].value(), angular_momentum: whole[2].value() }
}

/// the exact torque and stress-work rate sums the viscous operator's last application passed
/// through the continued domain faces of this context's tiles, merged, where the kernel sets keep
/// them. every kernel set that keeps them holds them after each application, so every
/// participant of a step holds them or none does
fn local_wall_rate_sums<const D: usize, const DOF: usize, Mem, K, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric>(kernels: &[&K]) -> Option<(symbi_algebra::ExactSum, symbi_algebra::ExactSum)>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let mut merged: Option<(symbi_algebra::ExactSum, symbi_algebra::ExactSum)> = None;
    for kernel in kernels {
        if let Some((torque, work)) = kernel.take_viscous_wall_rate_sums() {
            match &mut merged {
                Some((held_torque, held_work)) => {
                    held_torque.merge(&torque);
                    held_work.merge(&work);
                }
                None => merged = Some((torque, work)),
            }
        }
    }
    merged
}

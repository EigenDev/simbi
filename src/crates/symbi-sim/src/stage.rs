// =============================================================================
// stage.rs
//
// execute the spans of the shared RK schedule on a field store. the schedule
// sets the phase order and the handoffs for operators run across several tiles.
//
// driver-specific structure enters only through `HookPoint` callbacks fired
// between phases with no field borrow held: the hierarchy accumulates its
// coarse/fine flux registers AfterFlux (sampling the high-order fluxes before
// fofc may splice them), removes a declared stationary target's discrete
// imbalance BeforeC2p, and re-prolongs coarse-fine ghosts BeforeGhostFill;
// the decomposed loop's halo exchange + second ghost fill happen outside the
// fold (after it, per stage), which is its documented sequence delta.
//
// usage:
//  fold_stage(sim, kernels,
//             StageArgs { dt, a0, ac, stage, n_stages, injection_weight, allow_elision, exit_fraction },
//             &mut |_hp: HookPoint| {});
// =============================================================================

mod execution;
pub(crate) use execution::raise_troubled_cell;
use execution::fold_span;

mod handoff;
pub(crate) use handoff::fold_sweeps_ahead;
pub use handoff::{
    fold_stage, fold_stage_through_mark, fold_stage_through_mark_from, fold_stage_through_emf,
    fold_stage_curl_through_mark, fold_stage_curl, fold_stage_after_curl_through_mark,
    fold_stage_from_correction, fold_flux_with_its_operands, fold_flux_with_its_operands_of,
    fold_fluxes_ahead, fold_stage_before_update, fold_updates_ahead, fold_stage_before_recovery,
    fold_recoveries_ahead,
};

mod post;
pub use post::{
    StepOp, Recover, Refresh, StepPhase, post_step_demand, POST_STEP_PIPELINE, PostStepError,
    RefreshAt, StepContext, SingleGridStep, fold_post_step, fold_stage_excision,
    fold_post_step_with,
};

use crate::driver::{prof, stage_tag};

use crate::state::{ConsFieldsGeneric, FieldStore};

use symbi_grid::Field;

use crate::substrate_seam::KernelSet;

use symbi_algebra::OrderedNumeric;

use symbi_carrier::Scalar;

use symbi_xpu::MemoryStorage;

pub use symbi_march::stage::{
    FieldSet, Gate, Phase, PhaseKind, POYNTING_PIPELINE, STAGE_PIPELINE, flux_operand_phases,
    flux_operand_unmet,
};

use symbi_march::stage::{StageExit, StageSpan, flux_leads_the_stage};

use crate::stage_readiness::dispatch_gates;

/// arms `workspace.stage_writes` for one stage and disarms it on drop, so the audit is scoped to
/// the stage pipeline rather than to the process. a caller that drives a substrate entry point
/// directly — a harness that seeds flux buffers by hand and then invokes one kernel — is outside
/// any stage, and "was this written earlier in the stage" has no meaning there.
#[cfg(debug_assertions)]
struct StageWriteAudit<'a, const D: usize, const DOF: usize, Mem, Sc>(
    &'a FieldStore<D, DOF, Mem, Sc>,
)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric;

#[cfg(debug_assertions)]
impl<'a, const D: usize, const DOF: usize, Mem, Sc> StageWriteAudit<'a, D, DOF, Mem, Sc>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    fn arm(sim: &'a FieldStore<D, DOF, Mem, Sc>) -> Self {
        *sim.workspace.stage_writes.lock().unwrap() = Some(Default::default());
        Self(sim)
    }

    /// take over the ledger a stage's first span left armed, so the second span's reads are
    /// checked against the first span's writes and the ledger disarms when the stage ends.
    fn resume(sim: &'a FieldStore<D, DOF, Mem, Sc>) -> Self {
        Self(sim)
    }
}

#[cfg(debug_assertions)]
impl<const D: usize, const DOF: usize, Mem, Sc> Drop for StageWriteAudit<'_, D, DOF, Mem, Sc>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    fn drop(&mut self) {
        *self.0.workspace.stage_writes.lock().unwrap() = None;
    }
}

/// driver-specific interleave points, fired with no field borrow held by the
/// fold itself (the callback receives nothing; drivers capture what they need
/// by shared reference — field writes go through interior mutability).
#[derive(Clone, Copy, PartialEq)]
pub enum HookPoint {
    /// after every flux direction, before efield: the hierarchy samples its
    /// coarse/fine flux registers here, on the high-order fluxes, before a
    /// fofc firing may splice them.
    AfterFlux,
    /// after chi_update, before ghost_fill: the hierarchy re-prolongs the
    /// coarse-fine ghost band at the time of the state entering the next stage.
    BeforeGhostFill,
    /// after ghost_fill: the hierarchy completes the ghost cells a refined level's physical fill
    /// leaves to its coarse-fine sides, where a periodic axis meets one.
    AfterGhostFill,
    /// after every source, before the conserved-to-primitive recovery: the last point at which
    /// the stage-final conserved state can still be adjusted and have the primitives, the
    /// admissibility redo, and the ghost band all follow from it. a well-balanced hierarchy
    /// removes its stationary target's discrete imbalance here.
    BeforeC2p,
}

pub use symbi_march::step::StageArgs;

/// the freeze count of one level that a tiled march agrees after every correction pass, so the FOFC
/// halt reads the level-wide streak a single grid reads: the consecutive substages that ended with a
/// freeze outside any excision region anywhere on the level. it advances on every executed
/// substage, a rejected attempt's included, and starts at zero in each session. every tile's kernel
/// holds the agreed count between passes, so a tile that freezes advances it to the level-wide
/// value and makes the halt and retry decisions there. `prior` is the count the tiles held before
/// the pass, `any_froze` whether any tile of the level, on any worker, left it with a nonzero count.
pub fn agreed_freeze_streak(prior: u32, any_froze: bool) -> u32 {
    if any_froze { prior + 1 } else { 0 }
}

#[must_use]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StageOutcome {
    Accepted,
    RetryStep,
}

/// a store folded through every phase before its conserved update (`fold_stage_before_update`):
/// the update is due on it, once. `fold_updates_ahead` takes it.
#[must_use = "a store folded up to its update is owed the update"]
#[derive(Debug)]
pub struct UpdateDue {
    store: usize,
}

/// a store whose conserved update was made apart (`fold_updates_ahead`): its stage resumes at
/// the phase after the update, once. `fold_stage_through_mark_from` or
/// `fold_stage_before_recovery` takes it.
#[must_use = "a store updated apart is owed the rest of its stage"]
#[derive(Debug)]
pub struct AfterUpdate {
    store: usize,
}

/// a store whose face fluxes of one stage were computed apart (`fold_fluxes_ahead`): the span
/// that opens its stage takes the fluxes as they stand, once, and runs the flux phase's remaining
/// acts at the flux phase's place. `fold_stage_before_update` or `fold_stage_through_mark_from`
/// takes it.
#[must_use = "a store fluxed apart is owed the rest of its stage"]
#[derive(Debug)]
pub struct FluxAhead {
    store: usize,
    pub(crate) edges: bool,
}

/// a store folded up to its recovery (`fold_stage_before_recovery`), the recovery phase's hook
/// and extrema behind it: the recovery is due on it, once. `fold_recoveries_ahead` takes it.
#[must_use = "a store folded up to its recovery is owed the recovery"]
#[derive(Debug)]
pub struct RecoveryDue {
    store: usize,
}

/// a store whose recovery was made apart (`fold_recoveries_ahead`): its stage resumes at the
/// phase after the recovery, once. `fold_stage_through_mark_from` takes it.
#[must_use = "a store recovered apart is owed the rest of its stage"]
#[derive(Debug)]
pub struct Recovered {
    store: usize,
}

/// the operator of a store's stage that was made apart, ahead of the span that folds the store
/// through its mark
#[must_use = "a store with an operator made apart is owed the rest of its stage"]
#[derive(Debug)]
pub enum MadeApart {
    Flux(FluxAhead),
    Update(AfterUpdate),
    Recovery(Recovered),
}

/// the identity a token carries of the store it was issued for
pub(crate) fn store_id<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>) -> usize
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    sim as *const FieldStore<D, DOF, Mem, Sc> as usize
}

/// every tile's interior primitives recovered from its conserved state and its physical
/// ghosts filled; an interior cell the recovery cannot land ends the fold
fn recover_primitives<const D: usize, const DOF: usize, Mem, K>(
    phase: &StepPhase,
    stores: &[&FieldStore<D, DOF, Mem, f64>],
    kernels: &[&K],
    cx: &mut impl StepContext<D, DOF, Mem>,
) -> Result<(), PostStepError>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, f64> + ?Sized,
{
    for k in 0..stores.len() {
        // the recovery and its status on the tile's own device: the kernel set's status reduction
        // follows the recovery on that device's queue, as the stage's acceptance does
        let mut code = 0u8;
        cx.on_tile(k, &mut || {
            prof("c2p", || kernels[k].c2p(stores[k]));
            code = kernels[k].recovery_status(stores[k]);
        });
        if code != 0 {
            // the failing cell, read on the tile's device after its queue drains; storage without
            // host access reports the status code alone
            let mut first = format!("code {code}, cell unavailable without host access");
            cx.on_tile(k, &mut || {
                if let Some((coord, cell_code)) = stores[k].host().and_then(crate::hydro_ops::first_c2p_error) {
                    first = format!("cell {coord:?} code {cell_code}");
                }
            });
            return Err(PostStepError { phase: phase.name, detail: format!("tile {k}, {first}") });
        }
        cx.on_tile(k, &mut || prof("ghost_fill", || kernels[k].ghost_fill(stores[k])));
    }
    Ok(())
}

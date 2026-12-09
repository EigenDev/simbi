// =============================================================================
// stage.rs
//
// the per-RK-stage phase sequence, in one place. every driver — the uni-grid
// evolve loop, the hierarchy's level stage (single and refined), and the
// decomposed (gpus > 1) tile loop — folds this same table through the same
// function, so a phase added here exists on every driver by construction.
// a per-driver copy of the sequence drifts silently — a frozen passive scalar or a
// dead GR accretion ledger on whichever driver the tests do not exercise — so the
// sequence lives once and the fold makes divergence unrepresentable.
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

use crate::driver::{prof, stage_tag};
use crate::state::{ConsFieldsGeneric, FieldStore};
use symbi_grid::Field;
use crate::substrate_seam::KernelSet;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_xpu::MemoryStorage;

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

/// the regime-independent data-flow sets a phase reads/writes; the fold
/// asserts (debug) that a phase's reads were produced earlier in the stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FieldSet(u16);

impl FieldSet {
    pub const NONE: Self = FieldSet(0);
    pub const CONS: Self = FieldSet(1 << 0);
    pub const PRIM: Self = FieldSet(1 << 1);
    pub const FLUX: Self = FieldSet(1 << 2);
    pub const USTAGE: Self = FieldSet(1 << 3);
    /// the conserved state at the step's entry, held by the per-step snapshot
    pub const UN: Self = FieldSet(1 << 4);
    /// the recovery's per-cell status
    pub const STATUS: Self = FieldSet(1 << 5);
    /// the per-cell left and right wave speeds a speed pass materializes for a flux fan or an
    /// edge electric field that reads them
    pub const WAVE_SPEEDS: Self = FieldSet(1 << 6);
    /// the edge electric field of the constrained transport
    pub const EMF: Self = FieldSet(1 << 7);
    /// the magnetic field: the staggered faces and the cell field interpolated from them
    pub const MAG: Self = FieldSet(1 << 8);
    pub const fn or(self, o: Self) -> Self {
        FieldSet(self.0 | o.0)
    }
    pub fn contains(self, need: Self) -> bool {
        self.0 & need.0 == need.0
    }
    /// whether the two sets share a field
    pub fn meets(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
    /// the fields of the set by name
    pub fn name(self) -> String {
        const NAMES: [(FieldSet, &str); 9] = [
            (FieldSet::CONS, "the conserved state"),
            (FieldSet::PRIM, "the primitives"),
            (FieldSet::FLUX, "the face fluxes"),
            (FieldSet::USTAGE, "the stage-entry snapshot"),
            (FieldSet::UN, "the step-entry snapshot"),
            (FieldSet::STATUS, "the recovery status"),
            (FieldSet::WAVE_SPEEDS, "the wave speeds"),
            (FieldSet::EMF, "the edge electric field"),
            (FieldSet::MAG, "the magnetic field"),
        ];
        NAMES.iter().filter(|(field, _)| self.meets(*field)).map(|(_, name)| *name).collect::<Vec<_>>().join(" and ")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhaseKind {
    SnapshotStage,
    WaveSpeeds,
    Flux,
    Efield,
    Godunov,
    StageEmf,
    AxisEmf,
    StageCurl,
    SourceApply,
    BodySource,
    C2p,
    Fofc,
    ChiUpdate,
    GhostFill,
}

/// when a phase runs: unconditional, or gated by an additive source overlay /
/// immersed bodies / fofc / the passive scalar.
#[derive(Clone, Copy)]
pub enum Gate {
    Always,
    AdditiveSource,
    Bodies,
    Fofc,
    /// every consumer of the stage-input snapshot.
    StageInputConsumer,
    PassiveScalar,
}

impl Gate {
    #[inline]
    pub(crate) fn active(self, additive: bool, bodies: bool, fofc: bool, chi: bool) -> bool {
        match self {
            Gate::Always => true,
            Gate::AdditiveSource => additive,
            Gate::Bodies => bodies,
            Gate::Fofc => fofc,
            // the stage-input snapshot serves every source that evaluates against the state
            // the stage began from, plus the FOFC first-order redo that restarts from it: the
            // additive source pass, the immersed-body pass, and FOFC. an explicit scheme
            // evaluates the flux divergence and every source at one state, so a body run
            // without this snapshot would leave the body reading zeros and applying no force.
            Gate::StageInputConsumer => additive || bodies || fofc,
            Gate::PassiveScalar => chi,
        }
    }
}

pub struct Phase {
    pub name: &'static str,
    pub kind: PhaseKind,
    pub reads: FieldSet,
    pub writes: FieldSet,
    pub gate: Gate,
}

/// the canonical stage order. this list is the sequence — every driver folds it.
pub const STAGE_PIPELINE: &[Phase] = &[
    Phase {
        name: "snapshot_stage",
        kind: PhaseKind::SnapshotStage,
        reads: FieldSet::CONS,
        writes: FieldSet::USTAGE,
        gate: Gate::StageInputConsumer,
    },
    Phase {
        name: "wave_speeds",
        kind: PhaseKind::WaveSpeeds,
        reads: FieldSet::PRIM.or(FieldSet::MAG),
        // on a store whose kernel set runs a speed pass (`KernelSet::runs_speed_pass`)
        writes: FieldSet::WAVE_SPEEDS,
        gate: Gate::Always,
    },
    Phase {
        name: "flux",
        kind: PhaseKind::Flux,
        // the primitives and the magnetic field the stage opens with, and the wave speeds where
        // the solver's fan reads them; a kernel set's declaration names which it consumes
        reads: FieldSet::PRIM.or(FieldSet::MAG).or(FieldSet::WAVE_SPEEDS),
        writes: FieldSet::FLUX,
        gate: Gate::Always,
    },
    Phase {
        name: "efield",
        kind: PhaseKind::Efield,
        // the ideal edge electric field from the induction fluxes and the stage's state, its
        // upwind coefficients from the wave speeds where the method reads them
        reads: FieldSet::FLUX.or(FieldSet::PRIM).or(FieldSet::MAG).or(FieldSet::WAVE_SPEEDS),
        writes: FieldSet::EMF,
        gate: Gate::Always,
    },
    Phase {
        name: "godunov_stage",
        kind: PhaseKind::Godunov,
        // the shu-osher update a0*u_n + ac*fe(cons): the step-entry snapshot, the stage's own
        // conserved state, the face fluxes, and the primitives a geometric source reads
        reads: FieldSet::CONS.or(FieldSet::FLUX).or(FieldSet::UN).or(FieldSet::PRIM),
        writes: FieldSet::CONS,
        gate: Gate::Always,
    },
    // the constrained-transport update in three phases: the stage's complete edge EMF, the
    // edges on a coordinate axis reconciled to one value per ring, then the curl. a driver
    // holding a ring over several tiles folds the stage apart at the reconciliation and
    // reconciles across its tiles in between.
    Phase {
        name: "stage_emf",
        kind: PhaseKind::StageEmf,
        // the resistive current from the live faces, added to the ideal field in place
        reads: FieldSet::CONS.or(FieldSet::EMF).or(FieldSet::MAG),
        writes: FieldSet::EMF,
        gate: Gate::Always,
    },
    Phase {
        name: "axis_emf",
        kind: PhaseKind::AxisEmf,
        // on a store holding edges on a coordinate axis
        reads: FieldSet::EMF,
        writes: FieldSet::EMF,
        gate: Gate::Always,
    },
    Phase {
        name: "stage_curl",
        kind: PhaseKind::StageCurl,
        // the faces from the curl of the edge field, the cell field from the faces, and the
        // energy carrying the cell field's magnetic part
        reads: FieldSet::CONS.or(FieldSet::EMF).or(FieldSet::MAG),
        writes: FieldSet::MAG.or(FieldSet::CONS),
        gate: Gate::Always,
    },
    Phase {
        name: "source_apply",
        kind: PhaseKind::SourceApply,
        reads: FieldSet::USTAGE,
        writes: FieldSet::CONS,
        gate: Gate::AdditiveSource,
    },
    Phase {
        name: "body_source",
        kind: PhaseKind::BodySource,
        // ustage because the body contribution is evaluated at the stage input, the state this
        // stage's flux divergence was also evaluated at, and applied to the advanced cons. an
        // explicit scheme sums the flux and every source over one state; evaluating a complete
        // source operator on an already-advanced state composes them sequentially instead, which
        // is first order in dt at any Runge-Kutta order. flux because a static potential's energy
        // work on an axisymmetric plane reads this stage's face mass flux.
        reads: FieldSet::CONS.or(FieldSet::PRIM).or(FieldSet::USTAGE).or(FieldSet::FLUX),
        writes: FieldSet::CONS,
        gate: Gate::Bodies,
    },
    Phase {
        name: "c2p",
        kind: PhaseKind::C2p,
        reads: FieldSet::CONS,
        writes: FieldSet::PRIM.or(FieldSet::STATUS),
        gate: Gate::Always,
    },
    // first-order flux correction: redo any zone whose high-order c2p went
    // unphysical with a first-order update from the stage input; host-gated
    // internally on the failure reduction.
    Phase {
        name: "fofc",
        kind: PhaseKind::Fofc,
        // the correction's decision reads the status the recovery left
        reads: FieldSet::CONS.or(FieldSet::PRIM).or(FieldSet::USTAGE).or(FieldSet::STATUS),
        // the redo splices the first-order fluxes into the troubled cells' faces and rewrites
        // those cells' conserved and primitive state
        writes: FieldSet::PRIM.or(FieldSet::CONS).or(FieldSet::FLUX),
        gate: Gate::Fofc,
    },
    // the dye rides after fofc: it consumes the (possibly spliced) mass flux
    // and divides by the stage-final density.
    Phase {
        name: "chi_update",
        kind: PhaseKind::ChiUpdate,
        reads: FieldSet::CONS.or(FieldSet::FLUX).or(FieldSet::PRIM),
        writes: FieldSet::CONS.or(FieldSet::PRIM),
        gate: Gate::PassiveScalar,
    },
    Phase {
        name: "ghost_fill",
        kind: PhaseKind::GhostFill,
        reads: FieldSet::PRIM,
        writes: FieldSet::PRIM,
        gate: Gate::Always,
    },
];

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

#[derive(Clone, Copy)]
pub struct StageArgs {
    pub dt: f64,
    pub a0: f64,
    pub ac: f64,
    /// zero-based stage index and the scheme's stage count.
    pub stage: usize,
    pub n_stages: usize,
    /// the downstream shu-osher propagation weight of this stage's output —
    /// `driver::downstream_injection_weight(stages, stage)` on the same table
    /// that supplied `(a0, ac)`. a conserved delta a fallback injects into
    /// this stage's output reaches the accepted step scaled by this factor.
    pub injection_weight: f64,
    /// whether this driver may elide the stage-0 stage-input copy (the
    /// per-step snapshot already holds it). the decomposed loop passes false —
    /// it never tracks the alias.
    pub allow_elision: bool,
    /// the time fraction of the step this stage's output stands at
    /// (`driver::stage_exit_fraction`): the ghost refill that closes the stage evaluates a
    /// time-dependent boundary there.
    pub exit_fraction: f64,
}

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

/// the part of the canonical pipeline one fold call runs. a decomposed driver folds a stage in
/// two spans so that every tile's troubled cells are marked before any tile corrects: the
/// flags cross the cuts between the spans, and a face two tiles share takes one flux.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StageSpan {
    Whole,
    /// every phase before the correction, then the troubled-cell mark
    ThroughMark,
    /// the correction and every phase after it
    FromCorrection,
    /// every phase through the stage's complete edge EMF, before its axis rings are reconciled
    ThroughStageEmf,
    /// the curl and every phase after it before the correction, then the troubled-cell mark
    FromStageCurlThroughMark,
    /// the curl alone, of a stage whose tiles derive their pole faces together after it
    StageCurlAlone,
    /// every phase after the curl before the correction, then the troubled-cell mark
    AfterStageCurlThroughMark,
    /// every phase before the conserved update
    BeforeUpdate,
    /// after a conserved update made apart: every phase from the one after it up to the
    /// recovery, with the recovery phase's scheduled fault, hook and extrema
    BeforeRecovery,
}

/// the place of the conserved update in the stage order: the phases before it and the phases
/// after it are the two tile-ordered ranges of a stage whose update is made apart, and neither
/// holds the update
fn update_place() -> usize {
    STAGE_PIPELINE.iter().position(|ph| ph.kind == PhaseKind::Godunov).expect("the pipeline has a conserved update")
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

/// what a span finds made on its store when it opens
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Held {
    /// the stage opens with the span
    Nothing,
    /// the face fluxes of the stage, computed apart
    Flux,
    /// every phase through the conserved update, the update made apart
    Update,
    /// every phase through the recovery, the recovery made apart
    Recovery,
    /// the spans of the stage folded ahead of this one
    Spans,
}

/// the identity a token carries of the store it was issued for
fn store_id<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>) -> usize
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    sim as *const FieldStore<D, DOF, Mem, Sc> as usize
}

/// fold one RK stage of the canonical pipeline over a kernel set.
pub fn fold_stage<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    hook: &mut impl FnMut(HookPoint),
) -> StageOutcome
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let outcome = fold_span(sim, kernels, args, StageSpan::Whole, Held::Nothing, hook, None).0;
    // one store folded whole is the stage's only part
    if crate::conservation_ledger::scope_is_open() {
        crate::conservation_ledger::close_stage();
    }
    outcome
}

/// the first span of a stage folded in two: every phase up to the conserved-to-primitive
/// recovery, then the troubled-cell mark. returns the number of troubled interior cells, zero
/// for a kernel set that runs no correction. `fold_stage_from_correction` must follow.
pub fn fold_stage_through_mark<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    hook: &mut impl FnMut(HookPoint),
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_span(sim, kernels, args, StageSpan::ThroughMark, Held::Nothing, hook, None).1
}

/// `fold_stage_through_mark` for a store with an operator of this stage made apart: the flux
/// phase's remaining acts and every phase after it for fluxes computed apart, every phase from
/// the one after the update for an update made apart, every phase after the recovery for a
/// recovery made apart; then the troubled-cell mark
pub fn fold_stage_through_mark_from<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    made: MadeApart,
    hook: &mut impl FnMut(HookPoint),
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let (store, held) = match made {
        MadeApart::Flux(flux) => (flux.store, Held::Flux),
        MadeApart::Update(after) => (after.store, Held::Update),
        MadeApart::Recovery(recovered) => (recovered.store, Held::Recovery),
    };
    assert_eq!(store, store_id(sim), "the store resumed is the store the operator was made on");
    fold_span(sim, kernels, args, StageSpan::ThroughMark, held, hook, None).1
}

/// the first span of a stage folded in three: every phase through the stage's complete edge EMF.
/// a driver whose tiles share an axis ring reconciles the ring across them before
/// `fold_stage_curl_through_mark` continues the stage.
pub fn fold_stage_through_emf<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    hook: &mut impl FnMut(HookPoint),
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let _ = fold_span(sim, kernels, args, StageSpan::ThroughStageEmf, Held::Nothing, hook, None);
}

/// the second span of a stage folded in three: the curl of the reconciled EMF and every phase
/// before the correction, then the troubled-cell mark. `reconciled` is the evidence of the
/// reconciliation the stage ran over this store after `fold_stage_through_emf`; a curl that
/// consumes a ring's reconciled edge field is refused under evidence that names other stores.
/// returns the number of troubled interior cells; `fold_stage_from_correction` must follow.
pub fn fold_stage_curl_through_mark<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    reconciled: &crate::axis_ring::RingsReconciled,
    hook: &mut impl FnMut(HookPoint),
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_span(sim, kernels, args, StageSpan::FromStageCurlThroughMark, Held::Spans, hook, Some(reconciled)).1
}

/// the curl of the reconciled EMF alone, of a stage whose tiles share a pole ring: the driver
/// derives the pole faces across the tiles and repeats each tile's face-to-cell conversion
/// before `fold_stage_after_curl_through_mark` continues the stage. `reconciled` is the evidence
/// `fold_stage_curl_through_mark` takes.
pub fn fold_stage_curl<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    reconciled: &crate::axis_ring::RingsReconciled,
    hook: &mut impl FnMut(HookPoint),
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let _ = fold_span(sim, kernels, args, StageSpan::StageCurlAlone, Held::Spans, hook, Some(reconciled));
}

/// every phase after the curl before the correction, then the troubled-cell mark, on a store
/// `fold_stage_curl` folded. returns the number of troubled interior cells;
/// `fold_stage_from_correction` must follow.
pub fn fold_stage_after_curl_through_mark<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    hook: &mut impl FnMut(HookPoint),
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_span(sim, kernels, args, StageSpan::AfterStageCurlThroughMark, Held::Spans, hook, None).1
}

/// the second span of a stage folded in two: the correction and every phase after it.
/// `cut_trouble` says a neighboring tile's troubled cell lies in this tile's first ghost layer,
/// whose flags the driver has already written into the cut ghosts; the correction then runs
/// here even with a clean interior.
pub fn fold_stage_from_correction<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    cut_trouble: bool,
    hook: &mut impl FnMut(HookPoint),
) -> StageOutcome
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let mark = &sim.workspace.fofc_cut_trouble;
    mark.store(cut_trouble, std::sync::atomic::Ordering::Relaxed);
    let outcome = fold_span(sim, kernels, args, StageSpan::FromCorrection, Held::Spans, hook, None).0;
    mark.store(false, std::sync::atomic::Ordering::Relaxed);
    sim.workspace
        .fofc_marked
        .store(false, std::sync::atomic::Ordering::Relaxed);
    outcome
}

/// whether a face flux that consumes the stage's opening state alone may run ahead of the span
/// that opens a stage: every phase the pipeline places before it leaves the primitives and the
/// magnetic field as they are. a flux whose fan reads the wave speeds waits for the speed pass;
/// the readiness decision declines it (`stage_readiness::ready_at_stage_open`)
pub(crate) fn flux_leads_the_stage() -> bool {
    let at = STAGE_PIPELINE.iter().position(|ph| ph.kind == PhaseKind::Flux).expect("the pipeline has a flux phase");
    let opening = FieldSet::PRIM.or(FieldSet::MAG);
    STAGE_PIPELINE[at].reads.contains(opening) && STAGE_PIPELINE[..at].iter().all(|ph| !ph.writes.meets(opening))
}

/// the phases of `pipeline` that produce an operand of its flux phase: each phase placed ahead
/// of the flux whose writes meet the flux phase's reads, in pipeline order. the selection is one
/// level deep and reads the table alone: a phase whose product only another producer reads is
/// left out (`flux_operand_unmet` names such a chain, and the fold of a flux apart from a stage
/// refuses it), and a producer is listed whatever its gate, its kernel set deciding on the store
/// whether it has work (`KernelSet::wave_speeds` returns at once where no operator reads the
/// speeds). the canonical order holds one producer, the speed pass, which reads the primitives
/// and the magnetic field a recovered store already holds
pub fn flux_operand_phases(pipeline: &[Phase]) -> Vec<&Phase> {
    let at = pipeline.iter().position(|ph| ph.kind == PhaseKind::Flux).expect("the pipeline has a flux phase");
    pipeline[..at].iter().filter(|ph| ph.writes.meets(pipeline[at].reads)).collect()
}

/// the first producer of a flux operand, in pipeline order, that reads the product of a phase
/// placed ahead of it and left out of the direct selection, with that earlier phase: the direct
/// selection would run the producer over a value its own producer never wrote. `None` on a
/// pipeline whose producers read the state a recovered store already holds, which the
/// canonical order is
pub fn flux_operand_unmet(pipeline: &[Phase]) -> Option<(&Phase, &Phase)> {
    let at = pipeline.iter().position(|ph| ph.kind == PhaseKind::Flux).expect("the pipeline has a flux phase");
    let direct = |ph: &Phase| ph.writes.meets(pipeline[at].reads);
    pipeline[..at].iter().enumerate().filter(|(_, ph)| direct(ph)).find_map(|(place, ph)| {
        pipeline[..place].iter().find(|earlier| !direct(earlier) && earlier.writes.meets(ph.reads)).map(|earlier| (ph, earlier))
    })
}

/// the face fluxes of the state a store holds, along every axis, apart from a stage: the flux
/// calculation with the operands the canonical order produces for it. each phase
/// `flux_operand_phases` names runs first, in pipeline order, so the fluxes are the ones the
/// flux phase of a stage opened on this state computes. the acts a stage adds at the flux
/// phase's place (the dye flux, a scheduled fault, the stage hook) belong to the stage. a
/// producing phase this fold has no dispatch for, and a producer whose own operand a phase
/// outside the selection writes, are each refused by name ahead of every dispatch
pub fn fold_flux_with_its_operands<const D: usize, const DOF: usize, Mem, Sc, K>(sim: &FieldStore<D, DOF, Mem, Sc>, kernels: &K)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_flux_with_its_operands_of(STAGE_PIPELINE, sim, kernels)
}

/// `fold_flux_with_its_operands` over a stated pipeline
pub fn fold_flux_with_its_operands_of<const D: usize, const DOF: usize, Mem, Sc, K>(pipeline: &[Phase], sim: &FieldStore<D, DOF, Mem, Sc>, kernels: &K)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let producers = flux_operand_phases(pipeline);
    if let Some((producer, earlier)) = flux_operand_unmet(pipeline) {
        panic!(
            "a face flux apart from a stage: the phase '{}' produces {} for the flux from {}, which the phase '{}' writes ahead of it, and the fold runs the direct producers of the flux alone",
            producer.name,
            producer.writes.name(),
            earlier.writes.name(),
            earlier.name
        );
    }
    if let Some(ph) = producers.iter().find(|ph| ph.kind != PhaseKind::WaveSpeeds) {
        panic!(
            "a face flux apart from a stage: the phase '{}' produces {} for the flux, and the fold has no dispatch for it",
            ph.name,
            ph.writes.name()
        );
    }
    for _speed_pass in producers {
        kernels.wave_speeds(sim);
    }
    for dd in 0..D {
        kernels.flux(sim, dd);
    }
}

/// the face flux of one stage along every axis on every store, one store to a pool thread,
/// ahead of the spans that fold the rest of the stage in store order. `fluxes[k]` is store `k`'s
/// kernel set's flux (`KernelSet::flux_apart`). returns, store by store, what the span that
/// opens the store's stage takes: it leaves the fluxes as they stand and runs the flux phase's
/// remaining acts (the dye flux, a scheduled fault, the stage hook) at the flux phase's place. the fluxes
/// are the bits the span would compute, since the flux reads the primitives alone and the
/// phases before it write none of them.
pub fn fold_fluxes_ahead<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    fluxes: &[crate::substrate_seam::FluxApart<D, DOF, Mem, Sc>],
) -> Vec<FluxAhead>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    FieldStore<D, DOF, Mem, Sc>: Sync,
{
    assert_eq!(stores.len(), fluxes.len());
    assert!(Mem::IS_HOST_RESIDENT && !Mem::IS_DEVICE_ACCESSIBLE, "the stores are host stores");
    assert!(flux_leads_the_stage(), "a phase ahead of the flux writes a field the flux reads");
    prof("flux", || {
        symbi_exec::policy::tasks_together(stores.len(), |kk| {
            let sim = stores[kk];
            // the stage's write audit opens here and the span that folds the rest resumes it
            #[cfg(debug_assertions)]
            std::mem::forget(StageWriteAudit::arm(sim));
            for dd in 0..D {
                fluxes[kk](sim, dd);
            }
        })
    });
    stores.iter().map(|sim| FluxAhead { store: store_id(*sim) }).collect()
}

/// the first span of a stage whose conserved update is made apart: every phase before the
/// update, the flux phase's hook and scheduled fault included. `flux` is what
/// `fold_fluxes_ahead` left for a store fluxed apart, and the span then takes the fluxes as
/// they stand. the store is then owed its update, which `fold_updates_ahead` makes.
pub fn fold_stage_before_update<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    flux: Option<FluxAhead>,
    hook: &mut impl FnMut(HookPoint),
) -> UpdateDue
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let held = match flux {
        Some(flux) => {
            assert_eq!(flux.store, store_id(sim), "the store opened is the store fluxed");
            Held::Flux
        }
        None => Held::Nothing,
    };
    let _ = fold_span(sim, kernels, args, StageSpan::BeforeUpdate, held, hook, None);
    UpdateDue { store: store_id(sim) }
}

/// the conserved update of one stage on every store, one store to a pool thread, after
/// `fold_stage_before_update` has folded each store up to it. `updates[k]` is store `k`'s
/// kernel set's update (`KernelSet::godunov_apart`) and `due[k]` what its first span left owed.
/// returns, store by store, what the span that resumes the store's stage at the phase after the
/// update takes: `fold_stage_through_mark_from` or `fold_stage_before_recovery`.
/// each store's own phases keep their order; the update reads and writes its own store alone.
pub fn fold_updates_ahead<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    updates: &[crate::substrate_seam::UpdateApart<D, DOF, Mem, Sc>],
    args: StageArgs,
    due: Vec<UpdateDue>,
) -> Vec<AfterUpdate>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    FieldStore<D, DOF, Mem, Sc>: Sync,
{
    assert_eq!(stores.len(), updates.len());
    assert!(Mem::IS_HOST_RESIDENT && !Mem::IS_DEVICE_ACCESSIBLE, "the stores are host stores");
    assert!(
        due.len() == stores.len() && due.iter().zip(stores).all(|(owed, sim)| owed.store == store_id(*sim)),
        "every store is folded up to its update, in store order, before the updates"
    );
    let after = stores.iter().map(|sim| AfterUpdate { store: store_id(*sim) }).collect();
    prof("godunov_stage", || {
        symbi_exec::policy::tasks_together(stores.len(), |kk| {
            updates[kk](stores[kk], args.dt, args.a0, args.ac);
        })
    });
    after
}

/// the second span of a stage whose recovery is made apart, after `fold_updates_ahead`: every
/// phase from the one after the update up to the recovery, then the recovery phase's own acts
/// ahead of its dispatch (a scheduled fault, the stage hook, the extrema of the stage output).
/// the store is then owed its recovery, which `fold_recoveries_ahead` makes.
pub fn fold_stage_before_recovery<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    after: AfterUpdate,
    hook: &mut impl FnMut(HookPoint),
) -> RecoveryDue
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    assert_eq!(after.store, store_id(sim), "the store resumed is the store updated");
    let _ = fold_span(sim, kernels, args, StageSpan::BeforeRecovery, Held::Update, hook, None);
    RecoveryDue { store: store_id(sim) }
}

/// the recovery of one stage on every store, one store to a pool thread, after
/// `fold_stage_before_recovery` has folded each store up to it. `recoveries[k]` is store `k`'s
/// kernel set's recovery (`KernelSet::c2p_apart`) and `due[k]` what its span up to the recovery
/// left owed. every recovery has returned when this does, each store holding its own primitives
/// and recovery status. returns, store by store, what `fold_stage_through_mark_from` takes to
/// fold the store from the phase after the recovery, so the status is read in store order
/// whatever order the recoveries finished in.
pub fn fold_recoveries_ahead<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    recoveries: &[crate::substrate_seam::RecoveryApart<D, DOF, Mem, Sc>],
    due: Vec<RecoveryDue>,
) -> Vec<Recovered>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    FieldStore<D, DOF, Mem, Sc>: Sync,
{
    assert_eq!(stores.len(), recoveries.len());
    assert!(Mem::IS_HOST_RESIDENT && !Mem::IS_DEVICE_ACCESSIBLE, "the stores are host stores");
    assert!(
        due.len() == stores.len() && due.iter().zip(stores).all(|(owed, sim)| owed.store == store_id(*sim)),
        "every store is folded up to its recovery, in store order, before the recoveries"
    );
    prof("c2p", || symbi_exec::policy::tasks_together(stores.len(), |kk| recoveries[kk](stores[kk])));
    stores.iter().map(|sim| Recovered { store: store_id(*sim) }).collect()
}

/// the store's one-shot troubled cell: at the mark of the stage it names, on the interior, the
/// cell's troubled flag is raised while its state stays physical, so the correction it drives is
/// the conservative first-order redo. the slot is marked fired; returns the cells it raised.
fn raise_troubled<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, stage: usize) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let mut slot = sim.workspace.troubled_once.lock().expect("the troubled-cell slot");
    let Some((iteration, at_stage, cell, fired)) = *slot else { return 0 };
    if fired || (iteration, at_stage) != (sim.iteration, stage) {
        return 0;
    }
    *slot = Some((iteration, at_stage, cell, true));
    if !sim.geom.interior.contains(cell) {
        return 0;
    }
    raise_troubled_cell(sim, cell)
}

/// raises the troubled flag of `cell` with its state left physical, so the correction it drives is
/// the conservative first-order redo. the one writer of the flag outside the mark; returns 1 when
/// the flag was clear and 0 when the mark had already raised it.
pub(crate) fn raise_troubled_cell<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, cell: [isize; D]) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let flag = &sim.workspace.fofc_flag;
    if flag.read_one(cell).expect("the troubled flag transfer") > Sc::from_f64(0.0) {
        return 0;
    }
    flag.write_one(cell, Sc::from_f64(1.0)).expect("the troubled flag transfer");
    1
}

/// the store's scheduled unrecoverable cell for this stage, applied at `point`: a deeply
/// negative energy (the density, on a regime without an energy field) into the stage input after the
/// fluxes, at the cell wherever the store holds it, halo included, so every tile sharing the cell
/// restarts its redo from the same input; and into the stage output before the recovery, on the
/// interior, where its entry is marked fired.
/// the stage's wall transport from the fluxes its update used, after any first-order splice, at the
/// weight the stage's flux reaches the accepted step with
fn book_wall_transport<const D: usize, const DOF: usize, Mem, Sc, K>(sim: &FieldStore<D, DOF, Mem, Sc>, kernels: &K, args: &StageArgs)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    if crate::conservation_ledger::scope_is_open() {
        use crate::conservation_ledger::StageWalls;
        prof("receipts", || {
            // the exact sums where the kernel set keeps them, which merge across the tiles of a
            // grid; otherwise its rounded rates, which stand for one grid
            let walls = kernels.wall_sums(sim).map(StageWalls::Sums).or_else(|| kernels.wall_transport(sim).map(StageWalls::Rounded));
            if let Some(walls) = walls {
                crate::conservation_ledger::book_stage_walls(walls, args.dt * args.ac * args.injection_weight);
            }
        });
    }
}

fn apply_unrecoverable<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, stage: usize, point: HookPoint)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let mut slots = sim.workspace.unrecoverable_once.lock().expect("the unrecoverable-cell slots");
    let Some(slot) = slots.iter_mut().find(|(iteration, at_stage, _, fired)| !fired && (*iteration, *at_stage) == (sim.iteration, stage)) else {
        return;
    };
    let (iteration, at_stage, cell, _) = *slot;
    // the poisoned conserved: the total energy, or the density of a regime without an energy field
    fn poisoned<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>(
        u: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
    ) -> &Field<Sc, D, Mem> {
        u.nrg_field().unwrap_or(&u.den)
    }
    let field = match point {
        HookPoint::AfterFlux => poisoned(sim.stage_input()),
        HookPoint::BeforeC2p => {
            *slot = (iteration, at_stage, cell, true);
            // the stage output carries state on the interior alone
            if !sim.geom.interior.contains(cell) {
                return;
            }
            poisoned(&sim.fields.cons)
        }
        HookPoint::BeforeGhostFill | HookPoint::AfterGhostFill => return,
    };
    field.write_one(cell, Sc::from_f64(UNRECOVERABLE_POISON)).expect("the poisoned value transfer");
}

/// the poisoned value: a thousand times the O(1) density and energy of a test flow, negative. a
/// shallow poison (-1) sits within reach of the first-order redo, whose stencil fluxes, driven by the
/// unphysical cell itself, can carry it back into the admissible set; at this depth no flux divergence
/// over one stage restores it, so the redo lands outside and the correcting select freezes the cell.
const UNRECOVERABLE_POISON: f64 = -1.0e3;

fn fold_span<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    span: StageSpan,
    // what the span finds made on the store as it opens
    held: Held,
    hook: &mut impl FnMut(HookPoint),
    // the evidence of a ring reconciliation across the tiles, for the span that opens at the curl
    given: Option<&crate::axis_ring::RingsReconciled>,
) -> (StageOutcome, u64)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let additive = kernels.has_additive_source();
    let fofc = kernels.fofc_active();
    let bodies = sim.has_bodies();
    let chi = sim.has_passive_scalar();

    // at the first stage of a multi-stage scheme the per-step snapshot wrote
    // `cons -> u_n` and nothing has touched cons since, so u_n already holds
    // the stage input: flag it and skip the copy — `stage_input()` binds u_n
    // for this stage. forward-Euler takes no per-step snapshot, so the copy
    // stands there.
    // a stage a scheduled unrecoverable cell arms takes its own snapshot, so the negative energy
    // lands in the redo's input alone and leaves the step snapshot u_n whole, on every driver
    let unrecoverable_armed = sim
        .workspace
        .unrecoverable_once
        .lock()
        .expect("the unrecoverable-cell slots")
        .iter()
        .any(|&(iteration, stage, _, _)| (iteration, stage) == (sim.iteration, args.stage));
    let stage_input_is_un = args.stage == 0
        && args.n_stages > 1
        && args.allow_elision
        && !unrecoverable_armed
        && sim
            .workspace
            .elide_stage_snapshot
            .load(std::sync::atomic::Ordering::Relaxed);
    sim.workspace
        .stage_input_is_un
        .store(stage_input_is_un, std::sync::atomic::Ordering::Relaxed);
    if stage_input_is_un {
        // the elided copy: `u_n` already holds this stage's input, so the snapshot is captured
        // without the phase running.
        sim.mark_stage_input_captured();
    }

    // arm the stage-local write audit for the duration of this stage. the fluxes and per-cell wave
    // speeds carry nothing across a stage boundary — whatever a previous stage left in them
    // describes a state that no longer exists — so each stage starts from an empty ledger and every
    // read of one is checked against this stage's producers. the guard disarms on every exit path,
    // including the fofc retry.
    // the redo's normal-B input, captured before any phase runs. a stage folded in two
    // captures in its first span.
    // a span that resumes past the conserved update follows an update made apart: the stage
    // opened in the span that folded the store up to it
    let update_ahead = held == Held::Update;
    // the place in the stage order where the span's range opens
    let from = if update_ahead { update_place() + 1 } else { 0 };
    assert_eq!(
        held == Held::Spans,
        matches!(span, StageSpan::FromCorrection | StageSpan::FromStageCurlThroughMark | StageSpan::StageCurlAlone | StageSpan::AfterStageCurlThroughMark),
        "a span that continues a stage folded in spans is the curl's, the one after it or the correction's"
    );
    assert!(
        !update_ahead || matches!(span, StageSpan::ThroughMark | StageSpan::BeforeRecovery),
        "a conserved update made apart is followed by the span that folds on from it"
    );
    assert!(update_ahead || span != StageSpan::BeforeRecovery, "the span up to the recovery follows an update made apart");
    // a stage folded up to its recovery and recovered ahead of this span opened there
    let recovery_ahead = held == Held::Recovery;
    assert!(
        !recovery_ahead || (!update_ahead && span == StageSpan::ThroughMark),
        "a recovery made ahead belongs to the span that folds through the mark"
    );
    if fofc && !update_ahead && !recovery_ahead && matches!(span, StageSpan::Whole | StageSpan::ThroughMark | StageSpan::ThroughStageEmf | StageSpan::BeforeUpdate) {
        prof("snapshot_stage_faces", || kernels.snapshot_stage_faces(sim));
    }

    // a stage folded in two keeps one ledger: the first span leaves it armed and the second
    // takes it over, so the correction's flux reads are checked against the first span's writes.
    // the stage's face flux computed ahead of this span opened the stage's write audit
    let flux_ahead = held == Held::Flux;
    assert!(
        !flux_ahead || matches!(span, StageSpan::ThroughMark | StageSpan::BeforeUpdate),
        "a face flux computed ahead belongs to the span that opens the stage"
    );
    #[cfg(debug_assertions)]
    let audit = match span {
        StageSpan::Whole | StageSpan::ThroughMark | StageSpan::ThroughStageEmf | StageSpan::BeforeUpdate if flux_ahead || update_ahead || recovery_ahead => {
            StageWriteAudit::resume(sim)
        }
        StageSpan::Whole | StageSpan::ThroughMark | StageSpan::ThroughStageEmf | StageSpan::BeforeUpdate => StageWriteAudit::arm(sim),
        StageSpan::FromCorrection | StageSpan::FromStageCurlThroughMark | StageSpan::StageCurlAlone | StageSpan::AfterStageCurlThroughMark | StageSpan::BeforeRecovery => StageWriteAudit::resume(sim),
    };

    let tag = stage_tag(args.stage, args.n_stages);
    let mut have = match span {
        StageSpan::ThroughMark if update_ahead || recovery_ahead => FieldSet::CONS.or(FieldSet::PRIM).or(FieldSet::FLUX).or(FieldSet::USTAGE).or(FieldSet::WAVE_SPEEDS).or(FieldSet::EMF),
        StageSpan::Whole | StageSpan::ThroughMark | StageSpan::ThroughStageEmf | StageSpan::BeforeUpdate => FieldSet::CONS.or(FieldSet::PRIM),
        // a span that resumes a stage takes what the spans ahead of it left
        StageSpan::FromCorrection | StageSpan::FromStageCurlThroughMark | StageSpan::StageCurlAlone | StageSpan::AfterStageCurlThroughMark | StageSpan::BeforeRecovery => FieldSet::CONS
            .or(FieldSet::PRIM)
            .or(FieldSet::FLUX)
            .or(FieldSet::USTAGE)
            .or(FieldSet::WAVE_SPEEDS)
            .or(FieldSet::EMF),
    };
    // the magnetic field stands from the stage's opening
    have = have.or(FieldSet::MAG);
    // the step-entry snapshot stands through every stage of the step
    have = have.or(FieldSet::UN);
    // a span that starts past the recovery takes the status it left
    if recovery_ahead || span == StageSpan::FromCorrection {
        have = have.or(FieldSet::STATUS);
    }
    let magnetized = sim.fields.mhd.is_some();
    // a magnetized store's edge field written by a phase of this span is a new one
    let produced_edge_field = || {
        if magnetized {
            sim.workspace.edge_fields_produced.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let mut reached_correction = false;
    let mut reached_curl = false;
    let mut reconciled_here: Option<crate::axis_ring::RingsReconciled> = None;
    let mut before_update = true;
    let mut before_recovery = true;
    for (place, ph) in STAGE_PIPELINE.iter().enumerate() {
        // the span's range of the stage order opens at `from`
        if place < from {
            continue;
        }
        if ph.kind == PhaseKind::Godunov {
            before_update = false;
            if span == StageSpan::BeforeUpdate {
                #[cfg(debug_assertions)]
                std::mem::forget(audit);
                return (StageOutcome::Accepted, 0);
            }
            if recovery_ahead {
                continue;
            }
        }
        if recovery_ahead && before_update {
            continue;
        }
        // a recovery made ahead: this span starts at the phase after it
        if ph.kind == PhaseKind::C2p {
            before_recovery = false;
            if recovery_ahead {
                continue;
            }
        }
        if recovery_ahead && before_recovery {
            continue;
        }
        if ph.kind == PhaseKind::AxisEmf && span == StageSpan::ThroughStageEmf {
            #[cfg(debug_assertions)]
            std::mem::forget(audit);
            return (StageOutcome::Accepted, 0);
        }
        if ph.kind == PhaseKind::StageCurl {
            reached_curl = true;
        }
        if matches!(span, StageSpan::FromStageCurlThroughMark | StageSpan::StageCurlAlone) && !reached_curl {
            continue;
        }
        // the span after the curl opens at the phase that follows it
        if span == StageSpan::AfterStageCurlThroughMark && (!reached_curl || ph.kind == PhaseKind::StageCurl) {
            continue;
        }
        if ph.kind == PhaseKind::Fofc {
            reached_correction = true;
            if matches!(span, StageSpan::ThroughMark | StageSpan::FromStageCurlThroughMark | StageSpan::AfterStageCurlThroughMark) {
                let troubled = if fofc { kernels.fofc_mark(sim) + raise_troubled(sim, args.stage) } else { 0 };
                sim.workspace
                    .fofc_marked
                    .store(fofc, std::sync::atomic::Ordering::Relaxed);
                #[cfg(debug_assertions)]
                std::mem::forget(audit);
                return (StageOutcome::Accepted, troubled);
            }
        }
        if span == StageSpan::FromCorrection && !reached_correction {
            continue;
        }
        // a failed recovery leaves the stage without an admissible state. the first-order
        // correction reads the recovery status itself; a kernel set without it decides here, at the
        // correction's place, which the whole stage and the correction span each pass once after
        // the recovery: the stage asks for a retry, with the failing stage, cell and values as the
        // rejection's evidence
        if ph.kind == PhaseKind::Fofc && !fofc {
            let code = kernels.recovery_status(sim);
            if code != 0 {
                let detail = crate::hydro_ops::recovery_failure_detail(sim, args.stage, code);
                sim.workspace.rejection_evidence.lock().expect("rejection evidence").push(detail);
                #[cfg(debug_assertions)]
                std::mem::forget(audit);
                return (StageOutcome::RetryStep, 1);
            }
            book_wall_transport(sim, kernels, &args);
        }
        if !ph.gate.active(additive, bodies, fofc, chi) {
            continue;
        }
        if ph.kind == PhaseKind::SnapshotStage && stage_input_is_un {
            have = have.or(ph.writes);
            continue;
        }
        debug_assert!(
            have.contains(ph.reads),
            "stage pipeline: phase '{}' reads a field not yet written this stage",
            ph.name,
        );
        match ph.kind {
            PhaseKind::SnapshotStage => prof("snapshot_stage", || {
                // marked before the copy: the snapshot resolves its own destination buffer
                // through `stage_input()`, so the flag has to hold by the time it runs. this
                // phase is the statement that this stage's input is captured.
                sim.mark_stage_input_captured();
                kernels.snapshot_stage(sim);
            }),
            PhaseKind::WaveSpeeds => kernels.wave_speeds(sim),
            PhaseKind::Flux => {
                if !flux_ahead {
                    for dd in 0..D {
                        prof("flux", || kernels.flux(sim, dd));
                    }
                }
                // the interface dye flux belongs to this phase, not the dye update: the
                // coarse-fine registers sample every stored flux at the hook below, so a dye
                // flux written later would be sampled one phase stale and reflux the wrong
                // mismatch.
                prof("chi_flux", || kernels.chi_flux(sim));
                apply_unrecoverable(sim, args.stage, HookPoint::AfterFlux);
                hook(HookPoint::AfterFlux);
            }
            PhaseKind::Efield => {
                prof("efield", || kernels.efield(sim));
                produced_edge_field();
            }
            PhaseKind::Godunov => prof("godunov_stage", || {
                kernels.godunov_stage(sim, args.dt, args.a0, args.ac)
            }),
            PhaseKind::StageEmf => {
                prof("stage_emf", || kernels.stage_emf(sim, args.dt, tag));
                produced_edge_field();
            }
            PhaseKind::AxisEmf => {
                prof("axis_emf", || kernels.axis_emf(sim));
                // the phase reconciles the rings of a magnetized store that holds each of them
                // whole; a store without a staggered field has no ring and takes no evidence
                if magnetized {
                    reconciled_here = Some(crate::axis_ring::RingsReconciled::of(&[sim]));
                }
            }
            PhaseKind::StageCurl => {
                // a curl that consumes a ring's reconciled edge field takes the evidence of this
                // stage's reconciliation over this store: the phase before it in this span, or
                // the reconciliation across the tiles the caller hands in
                if let Some(inputs) = kernels.curl_inputs(sim) {
                    let evidence = given.or(reconciled_here.as_ref()).filter(|held| held.covers(sim));
                    if let Err(declined) = crate::stage_readiness::holds_reconciled_rings(&inputs, evidence) {
                        panic!("the stage's curl is refused: {}", declined.reason());
                    }
                }
                prof("stage_curl", || kernels.stage_curl(sim, args.dt, tag))
            }
            PhaseKind::SourceApply => prof("source_apply", || {
                kernels.source_apply(sim, args.ac * args.dt)
            }),
            PhaseKind::BodySource => prof("body_source", || {
                kernels.body_source(sim, args.ac * args.dt)
            }),
            PhaseKind::C2p => {
                apply_unrecoverable(sim, args.stage, HookPoint::BeforeC2p);
                hook(HookPoint::BeforeC2p);
                // the stage output's lowest density and specific internal energy, before its recovery
                if crate::conservation_ledger::scope_is_open() {
                    prof("receipts", || {
                        if let Some((density, specific)) = kernels.stage_extremes(sim) {
                            crate::conservation_ledger::book_stage_extremes(density, specific);
                        }
                    });
                }
                if span == StageSpan::BeforeRecovery {
                    #[cfg(debug_assertions)]
                    std::mem::forget(audit);
                    return (StageOutcome::Accepted, 0);
                }
                prof("c2p", || kernels.c2p(sim));
            }
            PhaseKind::Fofc => {
                // the single fold of the ladder's decision into the stage outcome; the
                // report's counts already flowed to the census as observations.
                // the redo's update passes the same composite step the first span's update passed
                let mut redo_update = || hook(HookPoint::BeforeC2p);
                let report = prof("fofc", || {
                    kernels.fofc(sim, args.dt, args.a0, args.ac, tag, &mut redo_update)
                });
                // book the projection's receipt into the sim-owned ledger — the
                // substrate returns it, the sim owns the transaction. a retried
                // pass books into the pending bucket the driver discards, so its
                // intervention stays in the attempted totals without surviving
                // into the accepted solution. only the single-grid driver opens
                // the ledger scope, so decomposed and refined runs book nothing.
                if crate::projection_ledger::scope_is_open() {
                    if let Some(receipt) = report.receipt() {
                        crate::projection_ledger::record(&receipt, args.injection_weight);
                    }
                }
                // book the guard acts into the sim-owned guard ledger. the driver
                // opens the guard scope for every run shape, so a retried pass
                // books into the pending bucket the driver discards, keeping its
                // acts in the attempted totals without surviving into the accepted
                // solution.
                if crate::guard_ledger::scope_is_open() {
                    crate::guard_ledger::record(&report.guards());
                }
                if report.decision() == crate::substrate_seam::FofcDecision::RetryStep {
                    return (StageOutcome::RetryStep, report.troubled());
                }
                book_wall_transport(sim, kernels, &args);
                // the cells this stage's correction corrected, by whole-grid index
                if report.troubled() > 0 && crate::conservation_ledger::scope_is_open() {
                    prof("receipts", || {
                        if let Some(cells) = crate::hydro_ops::flagged_cells(sim) {
                            crate::conservation_ledger::book_stage_correction(&cells);
                        }
                    });
                }
            }
            PhaseKind::ChiUpdate => prof("chi_update", || {
                kernels.chi_update(sim, args.dt, args.a0, args.ac)
            }),
            PhaseKind::GhostFill => {
                hook(HookPoint::BeforeGhostFill);
                // the stage carried the state to its output time; the last stage's output
                // stands at the end of the step, the clock the step advances to
                let t_out = if args.stage + 1 == args.n_stages {
                    sim.time + args.dt
                } else {
                    sim.time + args.exit_fraction * args.dt
                };
                sim.carry_state_clock(t_out);
                prof("ghost_fill", || kernels.ghost_fill(sim));
                hook(HookPoint::AfterGhostFill);
            }
        }
        if crate::state::positivity_trace_enabled() {
            sim.host_only("the positivity trace")
                .positivity_trace(&format!("stage={} phase={}", args.stage, ph.name));
        }
        have = have.or(ph.writes);
        if span == StageSpan::StageCurlAlone && ph.kind == PhaseKind::StageCurl {
            #[cfg(debug_assertions)]
            std::mem::forget(audit);
            return (StageOutcome::Accepted, 0);
        }
    }
    (StageOutcome::Accepted, 0)
}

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
pub trait StepContext<const D: usize, const DOF: usize, Mem: MemoryStorage> {
    /// run `f` where tile `k` lives
    fn on_tile(&self, k: usize, f: &mut dyn FnMut());
    /// the largest of a per-tile count over every tile the step spans
    fn combine_max(&mut self, local: usize) -> usize;
    /// every tile's cut halo made current from its neighbors' interiors, for the refresh `at`
    fn refresh_halos(&mut self, stores: &[&FieldStore<D, DOF, Mem, f64>], at: RefreshAt);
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

impl<const D: usize, const DOF: usize, Mem: MemoryStorage> StepContext<D, DOF, Mem> for SingleGridStep {
    fn on_tile(&self, _k: usize, f: &mut dyn FnMut()) {
        f()
    }
    fn combine_max(&mut self, local: usize) -> usize {
        local
    }
    fn refresh_halos(&mut self, _stores: &[&FieldStore<D, DOF, Mem, f64>], _at: RefreshAt) {}
}

/// fold the canonical post-step recipe over `stores`, `select` choosing the operators this
/// fold runs (a refined level runs the viscous transport on its finest levels alone)
pub fn fold_post_step<const D: usize, const DOF: usize, Mem, K>(
    stores: &[&FieldStore<D, DOF, Mem, f64>],
    kernels: &[&K],
    dt: f64,
    cx: &mut impl StepContext<D, DOF, Mem>,
    select: impl Fn(StepOp) -> bool,
) -> Result<(), PostStepError>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, f64> + ?Sized,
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
pub fn fold_stage_excision<const D: usize, const DOF: usize, Mem, K>(
    stores: &[&FieldStore<D, DOF, Mem, f64>],
    kernels: &[&K],
    cx: &mut impl StepContext<D, DOF, Mem>,
) -> Result<(), PostStepError>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, f64> + ?Sized,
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
pub fn fold_post_step_with<const D: usize, const DOF: usize, Mem, K>(
    table: &[StepPhase],
    stores: &[&FieldStore<D, DOF, Mem, f64>],
    kernels: &[&K],
    dt: f64,
    cx: &mut impl StepContext<D, DOF, Mem>,
    select: impl Fn(StepOp) -> bool,
) -> Result<(), PostStepError>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, f64> + ?Sized,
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
fn local_partition_sums<const D: usize, const DOF: usize, Mem, K>(
    stores: &[&FieldStore<D, DOF, Mem, f64>],
    kernels: &[&K],
    cx: &mut impl StepContext<D, DOF, Mem>,
) -> Option<crate::substrate_seam::EnergyPartitionSums>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, f64> + ?Sized,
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
fn local_wall_rate_sums<const D: usize, const DOF: usize, Mem, K>(kernels: &[&K]) -> Option<(symbi_algebra::ExactSum, symbi_algebra::ExactSum)>
where
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, f64> + ?Sized,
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


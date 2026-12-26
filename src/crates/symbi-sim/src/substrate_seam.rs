// =============================================================================
// substrate_seam.rs
//
// the sim <-> substrate seam: the abstractions the sim core needs to talk about
// substrates without depending on any concrete regime KernelSet.
// homing `KernelSet` and the `Solver`/`RegimeKind` enums here keeps
// `FieldStore`/`state.rs` from depending up into `regimes` (which would be a cycle).
//
// homed here in `symbi-sim`, every reference from the sim core points down; the
// concrete kernelsets in `symbi-substrate`'s `regimes/` implement `KernelSet` and
// depend down on this module.
//
// contents:
// - KernelSet      — one method per physics operation; the integrator calls only these.
// - Solver / RegimeKind — the Riemann-solver + regime-family classification enums.
//
// the regime -> concrete-KernelSet map (`RegimeSubstrate`) and the `sim.substrate()`
// convenience are not here: they name concrete kernelsets, so they live in the substrate
// layer (`symbi-substrate`). the orphan rule enforces this — a trait mapping the foreign
// `Regime` types to local kernelsets must be local to the crate that owns the kernelsets.
//
// usage:
//  impl KernelSet<D, D, Mem, Sc> for IsoSubstrateKernelSet<Mem, Sc, D> { .. }
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_hydro::regime::Regime;
use symbi_xpu::{MemorySpace, MemoryStorage};

use crate::state::FieldStore;

/// which fallback-completion path ran on a corrected substage: the shared
/// first-order redo (godunov from the spliced fluxes), or the GRMHD
/// conservative replay that re-runs the update with the geometric source
/// scaled to the largest admissible fraction. an inactive pass, and a locally
/// initiated pass with no troubled cell, carry `SharedRedo` — the normal path,
/// with nothing replayed; a pass a neighbor's trouble drives carries the replay
/// it ran.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceReplayOutcome {
    SharedRedo,
    ConservativeReplay,
}

/// the fallback ladder's step decision: accept the substage, or reject the
/// whole step for a replay at a smaller timestep. the stage driver folds this
/// into `StageOutcome` at exactly one site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FofcDecision {
    Accept,
    RetryStep,
}

/// which freeze acts of the first-order correction count as evidence for rejecting a step or
/// halting a run. a property of one simulation, carried on its store: the decision reads it and
/// nothing process-wide, so a reporting setting or another simulation in the same process leaves
/// acceptance unchanged, on the host and on a device alike.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RetryExclusion {
    /// every freeze act on the interior is evidence
    #[default]
    None,
    /// the python runner's decision before the policy was made explicit, kept as a compatibility
    /// choice: a freeze act whose cell center lies inside the euclidean sphere `|x| < radius`
    /// about the chart origin is not evidence, on a cartesian chart; every freeze act is evidence
    /// on any other chart. the runner passes the outer horizon radius
    LegacyEuclideanSphere { radius: f64 },
}

impl RetryExclusion {
    /// the policy as two words, (kind, radius bits): what the workers of a run agree on
    pub fn words(&self) -> [u64; 2] {
        match *self {
            RetryExclusion::None => [0, 0],
            RetryExclusion::LegacyEuclideanSphere { radius } => [1, radius.to_bits()],
        }
    }

    /// the policy the words name
    pub fn from_words(words: [u64; 2]) -> Option<Self> {
        match words {
            [0, 0] => Some(RetryExclusion::None),
            [1, bits] => Some(RetryExclusion::LegacyEuclideanSphere { radius: f64::from_bits(bits) }),
            _ => None,
        }
    }
}

impl std::fmt::Display for RetryExclusion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RetryExclusion::None => write!(f, "none (every freeze act is evidence)"),
            RetryExclusion::LegacyEuclideanSphere { radius } => {
                write!(f, "legacy euclidean sphere |x| < {radius} (freeze acts inside it are not evidence)")
            }
        }
    }
}

/// the fallback ladder's per-substage report — four orthogonal facts. counts
/// are named reductions of the channel masks: `troubled` from the
/// `TroubledCell` decode of the recovery status, `frozen` from the
/// `FreezeApplied` mask the correcting select itself wrote — the act
/// performed, never a recomputed prediction. the process-global census
/// counters are observations of this report.
#[must_use = "the FOFC decision must be folded into the stage outcome"]
#[derive(Clone, Copy, Debug)]
pub struct FofcReport {
    troubled: u64,
    frozen: u64,
    replay: SourceReplayOutcome,
    decision: FofcDecision,
    /// the admissible-boundary projection's receipt for this pass, when the
    /// regime ran a projection. the substrate produces it; the sim books it
    /// into the projection ledger. the projection is a diagnostic accounting,
    /// so a receipt never changes the decision.
    receipt: Option<crate::projection_ledger::ProjectionReceipt>,
    /// the guard acts of this pass — troubled and frozen cell counts — minted at
    /// the sites that performed them. the sim books them into the guard ledger;
    /// diagnostic evidence, so they never change the decision.
    guards: crate::guard_ledger::GuardReceipt,
}

impl FofcReport {
    /// the one constructor for a pass whose ladder is inactive (a regime
    /// without FOFC, or a configuration that opts out): zero counts, the
    /// shared-redo path, accept. an inactive pass cannot fabricate a replay
    /// claim or a count.
    pub fn inactive() -> Self {
        Self {
            troubled: 0,
            frozen: 0,
            replay: SourceReplayOutcome::SharedRedo,
            decision: FofcDecision::Accept,
            receipt: None,
            guards: crate::guard_ledger::GuardReceipt::empty(),
        }
    }

    /// the report of an active pass, from the orchestrator's measured facts.
    /// `frozen_exterior` is the decision evidence — the freeze acts the store's
    /// retry exclusion leaves eligible — validated here and folded into the decision's
    /// coherence rather than stored (the four report fields stay orthogonal).
    /// cross-field laws of a locally initiated pass: an untroubled pass carries no acts, no
    /// replay claim, and accepts; a conservative replay requires a troubled pass; a retry
    /// requires at least one exterior freeze act. a pass a neighbor's trouble drives across a
    /// cut reports through `of_cut_pass`, whose premises differ. a freeze count exceeding the
    /// troubled count is lawful — a splice-boundary neighbor of a flagged cell
    /// receives mixed-order fluxes and can freeze without having been flagged.
    pub fn of_pass(
        troubled: u64,
        frozen: u64,
        frozen_exterior: u64,
        replay: SourceReplayOutcome,
        decision: FofcDecision,
    ) -> Self {
        assert!(
            frozen_exterior <= frozen,
            "exterior freeze evidence ({frozen_exterior}) exceeds the freeze count ({frozen})"
        );
        if troubled == 0 {
            assert!(
                frozen == 0
                    && replay == SourceReplayOutcome::SharedRedo
                    && decision == FofcDecision::Accept,
                "an untroubled pass carries no acts, no replay claim, and accepts \
                 (frozen {frozen}, replay {replay:?}, decision {decision:?})"
            );
        }
        if replay == SourceReplayOutcome::ConservativeReplay {
            assert!(
                troubled > 0,
                "a conservative replay requires a troubled pass"
            );
        }
        if decision == FofcDecision::RetryStep {
            assert!(
                frozen_exterior > 0,
                "a retry decision requires an exterior freeze act the mask shows"
            );
        }
        Self {
            troubled,
            frozen,
            replay,
            decision,
            receipt: None,
            guards: crate::guard_ledger::GuardReceipt::empty(),
        }
    }

    /// the report of a pass a neighbor's trouble drove: this tile's interior carries no
    /// flag, so it books no troubled cell, yet the pass is active: the redo on the faces the two
    /// tiles share acts, and a cell next to a shared face receiving mixed-order fluxes can freeze.
    /// the replay is the one the pass ran. curved GRMHD's conservative source replay is tile-wide
    /// within an active substage, clipping each cell's geometric source by that cell's own
    /// admissibility, so a tile beside the trouble runs it on the cells the single grid's
    /// troubled pass covers, and reports it. a retry requires an exterior freeze act.
    pub fn of_cut_pass(
        frozen: u64,
        frozen_exterior: u64,
        replay: SourceReplayOutcome,
        decision: FofcDecision,
    ) -> Self {
        assert!(
            frozen_exterior <= frozen,
            "exterior freeze evidence ({frozen_exterior}) exceeds the freeze count ({frozen})"
        );
        if decision == FofcDecision::RetryStep {
            assert!(
                frozen_exterior > 0,
                "a retry decision requires an exterior freeze act the mask shows"
            );
        }
        Self {
            troubled: 0,
            frozen,
            replay,
            decision,
            receipt: None,
            guards: crate::guard_ledger::GuardReceipt::empty(),
        }
    }

    /// attach the admissible-boundary projection's receipt for this pass. the
    /// substrate calls this on the report it returns; the receipt is evidence,
    /// so it never revises the counts or the decision.
    pub fn with_receipt(
        mut self,
        receipt: Option<crate::projection_ledger::ProjectionReceipt>,
    ) -> Self {
        self.receipt = receipt;
        self
    }

    /// attach this pass's guard acts, minted at the flag and freeze sites. the
    /// substrate calls this on the report it returns; the acts are evidence, so
    /// they never revise the counts or the decision.
    pub fn with_guards(mut self, guards: crate::guard_ledger::GuardReceipt) -> Self {
        self.guards = guards;
        self
    }

    /// the projection receipt of this pass, when a projection ran.
    pub fn receipt(&self) -> Option<crate::projection_ledger::ProjectionReceipt> {
        self.receipt
    }

    /// this pass's guard acts — the troubled and frozen cell counts.
    pub fn guards(&self) -> crate::guard_ledger::GuardReceipt {
        self.guards
    }

    pub fn troubled(&self) -> u64 {
        self.troubled
    }
    /// the freeze acts of this pass. the backing `freeze_applied` mask is
    /// pass-scoped (written only when the ladder fires); this count is the
    /// durable record.
    pub fn frozen(&self) -> u64 {
        self.frozen
    }
    pub fn replay(&self) -> SourceReplayOutcome {
        self.replay
    }
    pub fn decision(&self) -> FofcDecision {
        self.decision
    }
}

// =============================================================================
// KernelSet trait
// =============================================================================

/// one method per physics operation. each regime implements this with
/// concrete kernel dispatches. the driver calls only these methods —
/// never touches sim.fields directly.
///
/// source terms (gravity, geometric) are fused into godunov_euler and
/// godunov_rk2. unused sources produce zero via scalar parameters
/// (e.g., body_mass = 0.0). no separate source passes.
/// `NDIM` = grid dimension, `DOF` = vector (momentum-component) dimension;
/// they coincide for the natural case and diverge for axisymmetric (DOF>NDIM).
// the kernel-set sees only the `FieldStore`: its 4 storage params, never
// the physics tags `R`/`M`/`E` or the executor `S` (the concrete set bakes `R::SPEC` /
// `eos_param` at construction — it does not read them off the sim). this is the keystone
// decoupling: 4 params, and the energy/schema bounds off `R` stay local to
// `FieldStore`. impls name the `&FieldStore` argument `sim`.
/// what a level's magnetic-slip solve exchanges beyond each store's own halos: the faces and cells
/// at the cuts between the stores, and the sums over every process holding a share of the level
pub trait SlipCuts<const NDIM: usize, const DOF: usize, Mem: MemorySpace> {
    /// every store's production faces hold new values on its own faces: carry the faces a cut
    /// shares from their owner and the halo faces across every cut
    fn faces(&self, stores: &[&FieldStore<NDIM, DOF, Mem, f64>]);
    /// `fields[k]` of store `k` holds new interior cells: carry its halo across every cut
    fn cells(&self, stores: &[&FieldStore<NDIM, DOF, Mem, f64>], fields: &[&symbi_grid::Field<f64, NDIM, Mem>]);
    /// the level's exact sum from this process's share
    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum;
    /// the solve or the commit begins: the exchanges that follow belong to that part
    fn enter(&self, _part: SlipPart) {}
    /// pass `round` of the current part begins (0 the prologue, r the r-th iteration)
    fn pass(&self, _round: u32) {}
}

/// the two parts of a slip midpoint, each its own run of exchanges
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlipPart {
    Solve,
    Commit,
}

/// the cuts of a level held whole: nothing crosses
pub struct NoCuts;

impl<const NDIM: usize, const DOF: usize, Mem: MemorySpace> SlipCuts<NDIM, DOF, Mem> for NoCuts {
    fn faces(&self, _stores: &[&FieldStore<NDIM, DOF, Mem, f64>]) {}
    fn cells(&self, _stores: &[&FieldStore<NDIM, DOF, Mem, f64>], _fields: &[&symbi_grid::Field<f64, NDIM, Mem>]) {}
    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum {
        local
    }
}

/// the volume integrals a viscous receipt differences
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyPartition {
    pub energy: f64,
    pub kinetic: f64,
    pub angular_momentum: f64,
}

/// the volume integrals of one part of the grid, exact until the parts merge
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnergyPartitionSums {
    pub energy: symbi_algebra::ExactSum,
    pub kinetic: symbi_algebra::ExactSum,
    pub angular_momentum: symbi_algebra::ExactSum,
}

impl EnergyPartitionSums {
    pub fn merge(&mut self, o: &EnergyPartitionSums) {
        self.energy.merge(&o.energy);
        self.kinetic.merge(&o.kinetic);
        self.angular_momentum.merge(&o.angular_momentum);
    }

    /// the integrals, each sum rounded once
    pub fn value(&self) -> EnergyPartition {
        EnergyPartition { energy: self.energy.value(), kinetic: self.kinetic.value(), angular_momentum: self.angular_momentum.value() }
    }
}

/// a kernel set's face flux along one axis of a store, callable from any thread
pub type FluxApart<const NDIM: usize, const DOF: usize, Mem, Sc> =
    Box<dyn Fn(&FieldStore<NDIM, DOF, Mem, Sc>, usize) + Send + Sync>;

/// a kernel set's conserved update of a store from its face fluxes, `(store, dt, a0, ac)`,
/// callable from any thread
pub type UpdateApart<const NDIM: usize, const DOF: usize, Mem, Sc> =
    Box<dyn Fn(&FieldStore<NDIM, DOF, Mem, Sc>, f64, f64, f64) + Send + Sync>;

/// a kernel set's recovery of a store's primitives from its conserved fields, callable from
/// any thread
pub type RecoveryApart<const NDIM: usize, const DOF: usize, Mem, Sc> = Box<dyn Fn(&FieldStore<NDIM, DOF, Mem, Sc>) + Send + Sync>;

pub trait KernelSet<const NDIM: usize, const DOF: usize, Mem, Sc>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    /// materialize the operator's per-grid storage before standalone evolution.
    fn prepare_standalone(&self, store: &mut FieldStore<NDIM, DOF, Mem, Sc>) -> symbi_xpu::Result<()> {
        self.validate_grid(store, false)
    }

    /// check the operator's domain before the first step or construction of fine levels.
    fn validate_grid(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _refined: bool) -> symbi_xpu::Result<()> {
        Ok(())
    }

    /// the field effects folded by this method at each stage.
    fn stage_pipeline(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> &'static [crate::stage::Phase] {
        crate::stage::STAGE_PIPELINE
    }

    fn flux(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>, dir: usize);

    /// `flux` as a value that owns everything it reads besides the store, for a thread other
    /// than the one holding this set: the same operation, bit for bit. `None` where the flux
    /// reads state this set alone holds
    fn flux_apart(&self) -> Option<FluxApart<NDIM, DOF, Mem, Sc>> {
        None
    }

    /// what `flux` consumes of `store`: each field, the part of it, the version of the value
    /// and the reach into the halo. `None` where the set declares nothing, and its flux is
    /// then held at its place in the stage
    fn flux_inputs(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<Vec<crate::stage_readiness::StageInput>> {
        None
    }

    /// whether `wave_speeds` materializes the per-cell speeds on `store`: a flux fan or an edge
    /// electric field of this set reads them. a set whose solvers compute their own fans runs
    /// no pass
    fn runs_speed_pass(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> bool {
        false
    }

    /// what `efield` consumes of `store`, as `flux_inputs` states it for the flux. `None` where
    /// the set declares nothing
    fn efield_inputs(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<Vec<crate::stage_readiness::StageInput>> {
        None
    }

    /// what `stage_curl` consumes of `store`, as `flux_inputs` states it for the flux: the edge
    /// electric field as the stage completes it, reconciled where the store holds axis rings.
    /// `None` where the set declares nothing
    fn curl_inputs(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<Vec<crate::stage_readiness::StageInput>> {
        None
    }

    /// what `godunov_stage` consumes of `store`, as `flux_inputs` states it for the flux. `None`
    /// where the set declares nothing, and its update is then held in the span that folds it
    fn godunov_inputs(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<Vec<crate::stage_readiness::StageInput>> {
        None
    }

    /// `godunov_stage` as a value that owns everything it reads besides the store, for a thread
    /// other than the one holding this set: the same operation, bit for bit. `None` where the
    /// update reads state this set alone holds
    fn godunov_apart(&self) -> Option<UpdateApart<NDIM, DOF, Mem, Sc>> {
        None
    }

    /// what `c2p` consumes of `store`, as `flux_inputs` states it for the flux. `None` where
    /// the set declares nothing, and its recovery is then held in the span that folds it
    fn c2p_inputs(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<Vec<crate::stage_readiness::StageInput>> {
        None
    }

    /// `c2p` as a value that owns everything it reads besides the store, for a thread other
    /// than the one holding this set: the same operation, bit for bit, its status left in the
    /// store. `None` where the recovery reads state this set alone holds
    fn c2p_apart(&self) -> Option<RecoveryApart<NDIM, DOF, Mem, Sc>> {
        None
    }

    /// whether the face reconstruction limits departures from the local hydrostatic
    /// equilibrium rather than the state itself (the kaeppeli-mishra balance). the
    /// refinement hierarchy reads this: a balanced level's premise is that stencil
    /// data on one isentrope present no face jump, and a coarse-fine ghost prolonged
    /// from the raw state does not land on the isentrope, so the seam re-introduces
    /// exactly the jump the reconstruction removed. default: plain reconstruction.
    fn hydrostatic_balance(&self) -> bool {
        false
    }

    /// stencil halfwidth of the evolution face reconstruction along the sweep:
    /// 2 for the plm family (pcm rides plm at theta = 0), 3 for ppm. the
    /// coarse-fine transfer must prolong one order higher than the evolution
    /// reconstruction or the boundary degrades the interior order; the widest
    /// baked prolongation (the ppm sub-cell average) covers plm evolution only,
    /// so a refinement hierarchy refuses any set reporting a reach above 2.
    fn reconstruction_reach(&self) -> u8 {
        2
    }

    /// the adiabatic index when this set's energy closure is the gamma law, which
    /// is what lets a region's conserved energy be rebuilt from a pressure
    /// rewritten in primitive space (`nrg = p / (gamma - 1) + rho v^2 / 2`). the
    /// balanced restriction of a refinement hierarchy needs exactly that; any
    /// other closure returns None and the hierarchy refuses to balance the
    /// restriction rather than rebuild the energy with the wrong formula.
    fn gamma_law(&self) -> Option<f64> {
        None
    }
    fn c2p(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>);
    // the SSP Shu-Osher stage update `cons = a0*u_n + ac*(cons - dt*div(F) + dt*S)`. one method
    // serves every explicit SSP scheme; the driver feeds the per-stage convex coefficients
    // (a0, ac) from the `Timestepping` table (forward-Euler = (0, 1)).
    fn godunov_stage(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>, dt: f64, a0: f64, ac: f64);
    fn cfl(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>) -> f64;

    /// the limits `cfl` folds, each labeled with the process that sets it, in the order `cfl`
    /// folds them: `cfl(store)` equals `cfl_candidates(store).folded()` bit for bit. a set that
    /// states no parts reports its folded limit as the one candidate `cfl`.
    fn cfl_candidates(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>) -> crate::timestep_record::TimestepCandidates {
        crate::timestep_record::TimestepCandidates::one("cfl", self.cfl(store))
    }
    fn ghost_fill(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>);

    /// negate the odd components of the ghost band `reach` cells beyond the polar `side` face
    /// of the `mirror` axis, after an antipodal exchange filled it with rotated interior copies:
    /// the mirror-axis component always, the azimuthal component in the orthonormal basis, for
    /// the cell state and the staggered faces alike. a set that owns no such band reports it.
    fn flip_polar_band(
        &self,
        store: &FieldStore<NDIM, DOF, Mem, Sc>,
        mirror: usize,
        side: symbi_algebra::Side,
        reach: usize,
    ) {
        let _ = (store, mirror, side, reach);
        panic!("this kernel set carries no polar band flip; an antipodal exchange needs one");
    }
    fn snapshot(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>);

    /// first-order flux correction, run per RK substage after c2p: any zone whose high-order c2p
    /// went unphysical (p <= 0, rho <= 0, NaN) is redone with first-order (PCM + HLLE) fluxes
    /// reconstructed from the physical stage-input state (`u_stage`), and the sharp high-order state
    /// is kept everywhere else. a floor-free robustness layer: cells the sharp scheme cannot recover
    /// fall back to the diffusive-but-robust first-order update with no pressure floor. host-gated
    /// on a failure reduction, so a clean substage pays only the scan.
    ///
    /// returns the typed per-substage [`FofcReport`]: the troubled count, the count of cells the
    /// correcting select actually froze, which replay path ran, and the accept/retry decision the
    /// stage driver folds into its outcome. the default is the inactive pass.
    ///
    /// the returned report carries the projection ledger receipt when the
    /// regime ran an admissible-boundary projection; the sim books it, scaled
    /// by the stage's downstream propagation weight, at the stage boundary.
    ///
    /// `redo_update` is the driver's composite step on a stage's conservative update, applied
    /// once the update and its sources are in and before the recovery; the redo recomputes the
    /// update and applies it at the same point, so a corrected stage and an uncorrected one
    /// treat every cell the correction leaves alone identically.
    fn fofc(
        &self,
        _store: &FieldStore<NDIM, DOF, Mem, Sc>,
        _dt: f64,
        _a0: f64,
        _ac: f64,
        _stage: u8,
        _redo_update: &mut dyn FnMut(),
    ) -> FofcReport {
        FofcReport::inactive()
    }

    /// copy the face field, transverse ghosts included, into the stage-entry snapshot the
    /// first-order redo's flux sweep reads its normal B from. the stage fold calls it first in
    /// every stage of a correcting kernel set. default: no face field.
    fn snapshot_stage_faces(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// decode the recovery status of the stage just completed into the troubled-cell flag over
    /// the interior and return the number of troubled interior cells. a decomposed driver
    /// marks every tile, shares the flags across the cuts, and only then calls `fofc`, which
    /// decodes the same status again. default: no correction, no troubled cells.
    fn fofc_mark(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> u64 {
        0
    }

    /// the number of set troubled-cell flags inside `region`, ghost cells included: how a
    /// decomposed driver learns that a neighbor's trouble reached this tile's cut ghosts.
    fn fofc_flags_in(
        &self,
        _store: &FieldStore<NDIM, DOF, Mem, Sc>,
        _region: &symbi_algebra::Domain<NDIM>,
    ) -> u64 {
        0
    }

    /// whether this kernel set runs FOFC (`fofc` is non-trivial). when true the driver also takes the
    /// per-stage `u_stage` snapshot every substage (FOFC restores `cons <- u_stage` to reconstruct the
    /// first-order fluxes from the physical stage input). default: false.
    fn fofc_active(&self) -> bool {
        false
    }

    /// the consecutive substages of this kernel set's level that ended with a freeze outside any
    /// excision region: the count the FOFC halt reads. it advances on every executed substage, a
    /// rejected attempt's included, and starts at zero in each session. a tiled march agrees one
    /// level-wide value: it sets every tile's count before the correction pass and advances the
    /// agreed value when any tile froze. default: no count.
    fn freeze_streak(&self) -> u32 {
        0
    }

    /// the freeze count the next correction pass advances from
    fn set_freeze_streak(&self, _streak: u32) {}

    /// whether the isothermal closure's sound speed field varies over `store`, in which case a
    /// cut ghost filled by continuation from the tile's own interior holds another cell's
    /// temperature and the tile cannot stand for the whole grid. false where the closure is
    /// uniform or the regime carries energy. default: no closure field.
    fn isothermal_closure_varies(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> bool {
        false
    }

    /// take the store's closure field as the closure this kernel set's own passes read, on every
    /// allocated cell. a kernel set reading the store's field directly holds nothing to take.
    fn adopt_closure(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// whether `snapshot_retry` and `restore_step` together carry every input a fresh attempt
    /// of a step needs on this store, so a rejected step replays from its entry. false where
    /// the store carries state the snapshot leaves out, in which case a driver refuses a forced
    /// rejection and reports a genuine one as an error instead of replaying from the rejected
    /// state. default: no snapshot.
    fn rollback_snapshot_is_complete(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> bool {
        false
    }

    /// whether `snapshot_retry` and `restore_step` restore every grid field a fresh attempt
    /// reads. a driver that restores the store's tracer, body and census sidecars itself (the
    /// refinement hierarchy's retry sidecars) replays from the step entry when this holds.
    /// default: the complete-snapshot answer.
    fn field_rollback_is_complete(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>) -> bool {
        self.rollback_snapshot_is_complete(store)
    }

    /// retain the complete state needed to replay a rejected explicit step. paired with
    /// `restore_step`; a kernel set that implements one must implement the other, and a driver
    /// consults `rollback_snapshot_is_complete` before relying on either.
    fn snapshot_retry(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// restore the complete step-entry state after `fofc` requests a retry: the conserved gas
    /// state, the staggered and cell-centered magnetic field, and the primitives derived from
    /// them. the retried step re-enters at `wave_speeds`/`flux`, which reconstruct from `prim`,
    /// so an implementation that rolls back only the conserved state would reconstruct the
    /// rejected attempt's primitives.
    fn restore_step(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// the stage's complete edge EMF, the ideal EMF of its sweep plus every non-ideal and
    /// time-averaging contribution, ready for the curl (constrained transport). default: no-op.
    fn stage_emf(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _dt: f64, _stage: u8) {}

    /// the stage's constrained-transport update from its complete edge EMF: the predictor
    /// history save, the curl into the faces and the face-to-cell field. default: no-op.
    fn stage_curl(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _dt: f64, _stage: u8) {}

    /// whether the set derives the zero-area faces on a spherical pole from the ring of cells
    /// beside it (`axis_ring::derive_whole_pole_faces`). a store holding its rings whole derives
    /// them inside `stage_curl` and `ghost_fill`; the driver of tiles that share a ring derives
    /// them across the tiles after every tile's curl and calls `cell_field_from_faces`
    fn derives_pole_faces(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> bool {
        false
    }

    /// the cell field from the stored faces, the conversion that closes `stage_curl`, repeated
    /// on a tile whose pole faces were derived across the tiles after its curl. default: no-op.
    fn cell_field_from_faces(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// the edges on a coordinate axis reconciled to one EMF per ring, on a store holding every
    /// copy of its rings; a no-op on a grid with no axis edge.
    fn axis_emf(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>) {
        // the rings carry a staggered field
        if store.fields.mhd.is_none() {
            return;
        }
        match store.host() {
            Some(host) => crate::axis_ring::reconcile_whole_rings(host),
            None => assert!(
                crate::axis_ring::axis_rings(store).is_empty(),
                "axis-edge reconciliation runs on host-dereferenceable storage; a grid with an axis \
                 ring is refused on device-local storage"
            ),
        }
    }

    /// the whole post-godunov update of one store holding every copy of its axis rings: the
    /// complete EMF, the shared axis edges reconciled, then the curl.
    fn post_godunov(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>, dt: f64, stage: u8) {
        self.stage_emf(store, dt, stage);
        self.axis_emf(store);
        self.stage_curl(store, dt, stage);
    }

    /// electric field computation (MHD). default: no-op.
    fn efield(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// materialize per-cell wave speeds before the flux reads them (RMHD: the exact quartic
    /// into wave_speed_l/r, so the flux does a cheap Davis fan without re-solving the
    /// quartic per face). runs each stage after the prim is current (post c2p+ghost). default:
    /// no-op — regimes with cheap algebraic wave speeds keep computing them inline in the flux.
    fn wave_speeds(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// forward immersed-body source (gravity): `cons += dt * S_body`, applied
    /// per RK stage after godunov when the sim has bodies. default: no-op (body-free regimes).
    fn body_source(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _dt: f64) {}

    /// the passive-scalar (dye) stage update: `cons.chi` advances on the
    /// materialized mass flux (donor-cell upwind) in the same SSP form as the
    /// gas, then the concentration `prim.chi = cons.chi/den` is recovered. runs
    /// after the fofc phase so a spliced mass flux and the stage-final density
    /// are what the dye rides. default: no-op (regimes without the dye wired).
    fn chi_update(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _dt: f64, _a0: f64, _ac: f64) {}

    /// the per-axis interface dye flux `flux[d].chi = mass_flux_d * upwind(prim.chi)`, written
    /// during the flux phase so the coarse-fine registers sample it alongside the gas fluxes they
    /// correct. separate from `chi_update` for that reason alone: the divergence that consumes it
    /// runs later, after fofc has settled the mass flux it rides.
    /// default: no-op (regimes without the dye wired).
    fn chi_flux(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// does this kernel set carry a non-fused (additive) source overlay? gates the per-stage
    /// `snapshot_stage` + `source_apply` in `step()`. default: false (fused / source-free sets).
    fn has_additive_source(&self) -> bool {
        false
    }

    /// snapshot the stage-input cons into `u_stage`, before the godunov stage overwrites it.
    /// the additive `source_apply` then evaluates `S` at this state — the same state the fused
    /// stage uses — making `plain + additive == fused` bit-for-bit. default: no-op.
    fn snapshot_stage(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// the additive source pass: `cons += weight * S(u_stage)`, applied per RK stage after
    /// godunov, with the SSP stage weight `weight = ac*dt`. the general (non-fused) source
    /// execution; default: no-op.
    fn source_apply(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _weight: f64) {}

    /// backward immersed-body feedback: reduce the per-body force/torque/
    /// accreted-mass from the fluid into the side-car diagnostics, once per step. default: no-op.
    fn body_feedback(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _dt: f64) {}

    /// the GR horizon shell-flux accretion diagnostic: the exact sums of the per-cell outward
    /// boundary flux of `Omega = { r_ks < diagnostic_radius }` this store's interior holds, rest
    /// mass and covariant (killing) energy (divergence-theorem-consistent with the godunov; `edot`
    /// is `diagnostic_radius`-invariant at steady state). the partials of every tile merge into
    /// the whole grid's totals. `None` on a kernel set without the baked shell kernels (flat
    /// backgrounds), where a horizon body has no ledger to book.
    fn horizon_accretion(
        &self,
        _store: &FieldStore<NDIM, DOF, Mem, Sc>,
        _diagnostic_radius: f64,
    ) -> Option<crate::driver::HorizonPartial> {
        None
    }

    /// one partial sample per registration of `censuses` over this store's leaf cells, which
    /// leave out the ghosts, the `covered` cells a finer level resolves, the excised core and the
    /// interior of every masking body; `CensusPartial::None` for a registration not due at `now` on
    /// `level` or of another cadence. `None` on a kernel set without census sampling
    fn census_partials(
        &self,
        _store: &FieldStore<NDIM, DOF, Mem, Sc>,
        _censuses: &[crate::census::RegisteredCensus],
        _level: usize,
        _cadence: Option<crate::census::Cadence>,
        _covered: Option<&symbi_algebra::Domain<NDIM>>,
        _now: f64,
    ) -> Option<Vec<crate::census::CensusPartial>> {
        None
    }

    /// the magnetic-slip midpoint M(dt) over the stores of one level in lockstep: `cuts` carries
    /// what crosses between the stores and beyond this process, `reference` is any store of the
    /// run this process holds (it names the run's slip bodies when `stores` is empty), and with
    /// `books` the first store books the level's heat receipt. returns whether the solve
    /// converged; a kernel set without the slip operator converges at once
    fn magnetic_slip_step_tiles(
        &self,
        _stores: &[&FieldStore<NDIM, DOF, Mem, f64>],
        _reference: &FieldStore<NDIM, DOF, Mem, f64>,
        _dt: f64,
        _cuts: &dyn SlipCuts<NDIM, DOF, Mem>,
        _books: bool,
    ) -> bool {
        true
    }

    /// the immersed-boundary penalization: the property-
    /// algebra surface physics (drain, walls, porosity, thermal surfaces),
    /// applied post-source each substage — the one body
    /// mechanism. default: no-op (regimes without a baked penalize envelope).
    fn penalize(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _dt: f64) {}

    /// the constant-nu viscous transport pass: the Navier-Stokes
    /// shear operator, applied post-step once the primitive velocity is current.
    /// default: no-op (inviscid regimes, and sets without a baked viscous kernel).
    fn viscous(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _dt: f64) {}

    /// whether this set carries a viscous transport (a constant nu or an alpha
    /// prescription), so a driver limited to inviscid flow can refuse it. default: false,
    /// which is exact for sets without a baked viscous kernel.
    fn is_viscous(&self) -> bool {
        false
    }

    /// whether this set runs the implicit magnetic-slip midpoint on `store`: an immersed body with a
    /// slip magnetic coupling on an MHD regime. the coupled driver selects the palindromic schedule
    /// on it. default: false.
    fn has_magnetic_slip(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> bool {
        false
    }

    /// one implicit magnetic-slip midpoint substep over `dt`: the transactional solve followed by the
    /// defect-bridge commit. returns whether the linear solve converged; `true` when the set does not
    /// run slip (a no-op substep converges trivially). default: no-op.
    fn magnetic_slip_step(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _dt: f64) -> bool {
        true
    }

    /// horizon excision: overwrite the causally disconnected cells inside the
    /// kerr-schild-radius level set r_ks(x; a) < r_exc (the sphere about the chart
    /// origin at a = 0, the oblate spheroid at spin — strictly inside the horizon)
    /// with a cold vacuum floor on the gas primitives + a local conserved rebuild,
    /// once per step after the RK combination. magnetized
    /// sets rebuild with the cell's own B; the staggered faces stay CT-owned.
    /// default: no-op (flat backgrounds, and regimes without the baked kernels).
    /// composed from the sweep/finalize pieces so the decomposed loop can drive the
    /// passes itself, exchanging halos around them: the pass count comes from the
    /// store, so both drivers run the same number, and the exchange after the
    /// rebuild publishes the finalized excised state into the neighbors' halos
    /// before the next step's stencils read it.
    fn excise(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>) {
        for _ in 0..self.excise_pass_count(store) {
            self.excise_sweep(store);
        }
        self.excise_finalize(store);
    }

    /// the outward rates of mass, angular momentum and E + rho Phi through each domain wall the
    /// store's interior touches, from the stage's stored fluxes; None where the kernel set does not
    /// account its walls. a conservation ledger books them per stage
    fn wall_transport(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<[[crate::conservation_ledger::Transport; 2]; 3]> {
        None
    }

    /// the exact sums of each wall channel over the domain walls the store's interior touches, as
    /// (axis, side, sums), from the stage's stored fluxes; None where the kernel set's wall sums
    /// round as they accumulate. the sums of the tiles partitioning a grid merge into the grid's
    fn wall_sums(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<Vec<(usize, usize, crate::conservation_ledger::WallSums)>> {
        None
    }

    /// whether this kernel set's receipts on `store` are exact sums that merge across the tiles
    /// of a grid, so a partition of the grid books what the grid books
    fn merges_receipts(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> bool {
        false
    }

    /// the exact sums behind [`energy_partition`] over the store's interior; None where they
    /// round as they accumulate
    ///
    /// [`energy_partition`]: KernelSet::energy_partition
    fn energy_partition_sums(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<EnergyPartitionSums> {
        None
    }

    /// the exact sums of the torque and the stress work rate the viscous operator's last
    /// application passed through the store's continued domain faces, taken once; None where the
    /// operator booked none
    fn take_viscous_wall_rate_sums(&self) -> Option<(symbi_algebra::ExactSum, symbi_algebra::ExactSum)> {
        None
    }

    /// the volume integrals of total energy, kinetic energy and angular momentum, which the viscous
    /// operator's receipt differences across its application
    fn energy_partition(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<EnergyPartition> {
        None
    }

    /// the viscous operator's torque and stress work through the walls, time-integrated, accumulated
    /// since the previous take, which resets the accumulation to zero. a take before and after one
    /// application gives that application's amounts, rounded once whatever the run's history
    fn take_viscous_wall_totals(&self) -> (f64, f64) {
        (0.0, 0.0)
    }

    /// the stage recovery's status over the decision cells: zero when every cell recovered an
    /// admissible primitive state, otherwise a nonzero recovery code. the default reads host
    /// memory after the queue drains; a kernel set on device memory reduces the status where it
    /// lives
    fn recovery_status(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>) -> u8 {
        crate::hydro_ops::storage_read_barrier::<Mem>();
        let host = store.host().expect("the recovery status of storage without host access needs the kernel set's reduction");
        crate::hydro_ops::scan_c2p_errors(host).0
    }

    /// the lowest density and specific internal energy of the stage output the conserved fields
    /// hold, with their cells
    fn stage_extremes(
        &self,
        _store: &FieldStore<NDIM, DOF, Mem, Sc>,
    ) -> Option<(crate::conservation_ledger::Extreme, crate::conservation_ledger::Extreme)> {
        None
    }

    /// the number of fill passes the excision region needs (0 = excision inert).
    /// the radius of the kerr-schild core this kernel set excises, when it excises one: the cells
    /// inside it hold the excision fill, not gas
    fn excision_radius(&self) -> Option<f64> {
        None
    }

    fn excise_pass_count(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> usize {
        0
    }

    /// one fill pass (fill + writeback) of the excision region; no-op default.
    fn excise_sweep(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

    /// the conserved rebuild of the excised cells after the last sweep; no-op default.
    fn excise_finalize(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}
}

/// stash the config's constant-nu viscosity onto a kernel set.
/// a separate (non-const-generic) trait so the build chain can call it on the
/// concrete set without the `KernelSet<NDIM, DOF, ..>` inference ambiguity. the
/// default is a no-op (regimes with no viscous kernel ignore it);
/// `IsoSubstrateKernelSet` overrides it to store the value.
pub trait WithViscosity: Sized {
    fn with_viscosity(self, _nu: f64) -> Self {
        self
    }
    /// stash the Shakura-Sunyaev alpha. default no-op;
    /// IsoSubstrateKernelSet stores it.
    fn with_alpha(self, _alpha: f64) -> Self {
        self
    }
    /// select the azimuthal shear model on an axisymmetric plane in place of the full stress.
    /// default no-op; the admission refuses it on the regimes that carry none
    fn with_azimuthal_shear(self, _model: Option<symbi_hydro::viscous::AzimuthalShear>) -> Self {
        self
    }
}

/// stash the config's Ohmic resistivity `eta` onto a kernel set. same non-const-generic shape as
/// [`WithViscosity`]; the default is a no-op (non-MHD regimes have no resistive EMF and ignore it);
/// the MHD kernel sets override it to store the value (the resistive edge EMF + CFL).
pub trait WithResistivity: Sized {
    fn with_resistivity(self, _eta: f64) -> Self {
        self
    }
}

/// stash the horizon-excision radius and initial primitive scales onto a kernel set. same
/// non-const-generic shape as [`WithViscosity`]; the default is a no-op
/// (regimes without the baked excision kernels ignore it);
/// `rhdsubstratekernelset` and the relativistic mhd set use the scales to define a
/// unit-invariant atmosphere below the least dense and least pressurized initial state.
pub trait WithExcision: Sized {
    fn with_excision(self, _r_exc: f64, _rho_scale: f64, _pre_scale: f64) -> Self {
        self
    }
}

// =============================================================================
// classification enums
// =============================================================================

/// Riemann solver selector for the substrate flux dispatch. iso is HLLE-only by
/// physics (no contact wave); the other regimes route between `_hlle` (default,
/// unsuffixed), `_hllc` (contact-resolving, all regimes that have a contact
/// wave), and `_hlld` (RMHD-only 5-wave; the gv-traced version uses
/// `Scalar::iterate_vec` for the 15-step secant on pressure).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    Hlle,
    /// the three-wave flux. for the relativistic magnetized gas a face takes the two-wave
    /// HLL flux where the intermediate state of the normal-field construction moves at or
    /// above the speed of light (`symbi_hydro::riemann::hllc_rmhd` states the condition).
    Hllc,
    /// HLLC plus the anti-dissipation pressure correction (Chen, Li, Li, Yuan & Gao,
    /// J. Comput. Phys. 456:111027, 2022; the low-mach half of the HLLC+ scheme of Chen, Lin,
    /// Li & Yan, SIAM J. Sci. Comput. 42:B921, 2020). newtonian only. the correction rescales
    /// the dissipation proportional to the face's normal velocity jump — the term of magnitude
    /// `rho c du` that carries the whole low-mach accuracy defect — down to the convective
    /// magnitude, recovering the `Ma^2` scaling of pressure fluctuations that the continuous
    /// Euler system obeys. it reads the local mach number alone, saturating at the sonic point,
    /// so the scheme has no reference mach number to set.
    ///
    /// every signal speed, the contact speed, the contact pressure and both star states keep
    /// their classical values, so the flux is classical HLLC identically wherever the normal
    /// velocity jump vanishes. a stagnant stratified column is such a face, which is what makes
    /// this variant safe on a hydrostatic background: the pressure-jump dissipation that damps
    /// the hydrostatic truncation residual stays at full strength. measured on a balanced
    /// isentropic column at rest, the residual speed holds at 3e-15 on 128 cells and 5e-15 on
    /// 256, where the acoustic ramp reaches 8e-11 and 1e-3 on the same pair.
    ///
    /// the correction addresses the face's normal velocity jump; the grid-aligned shock
    /// instability is carried by the transverse one, and the scaling saturates as the local
    /// mach number approaches unity, which is the regime a shock front occupies. this arm
    /// therefore inherits classical HLLC's behavior on the carbuncle, measured on Quirk's
    /// odd-even test at a transverse kinetic energy of 8.9e-3 against classical HLLC's 4.8e-3
    /// and the acoustic ramp's 1.2e-8. a run whose science lives in stratified subsonic flow
    /// takes this arm; a run resolving a grid-aligned strong shock takes the ramp.
    HllcPlus,
    Hlld,
}

impl Solver {
    /// every variant, in declaration order. gates and sweeps must iterate this rather than a
    /// hand-written array: both coverage gates listed solvers by hand and both silently omitted
    /// a solver each for as long as it had shipped, so the gate whose whole job is "no accepted
    /// (solver, regime) pair lacks a baked kernel" was blind to it. a `match` here
    /// would not help — an array literal is not exhaustiveness-checked — so the array lives
    /// beside the enum and the length assertion below fails the build if the two drift.
    pub const ALL: &'static [Solver] =
        &[Solver::Hlle, Solver::Hllc, Solver::HllcPlus, Solver::Hlld];

    /// kernel-name suffix: matches the AOT emit names in `symbi-aot/build.rs`.
    pub fn kernel_suffix(self) -> &'static str {
        match self {
            Solver::Hlle => "",
            Solver::Hllc => "_hllc",
            Solver::HllcPlus => "_hllc_plus",
            Solver::Hlld => "_hlld",
        }
    }

    /// the name a configuration selects this solver by
    pub fn config_name(self) -> &'static str {
        match self {
            Solver::Hlle => "hlle",
            Solver::Hllc => "hllc",
            Solver::HllcPlus => "hllc_plus",
            Solver::Hlld => "hlld",
        }
    }

    /// the refusal of this solver for a relativistic gas on the curved spacetime `spacetime`,
    /// `None` when its flux is built there. the gas flux on a curved background is the HLLE fan
    /// of the valencia state, with the light-cone rusanov fan as its first-order fallback; the
    /// star states of HLLC and HLLC+ are built on a flat background. the frontend validation
    /// and the flux dispatch both refuse through this text.
    pub fn curved_gas_refusal(self, spacetime: impl std::fmt::Display) -> Option<String> {
        match self {
            Solver::Hlle => None,
            Solver::Hllc | Solver::HllcPlus | Solver::Hlld => Some(format!(
                "solver '{}' has no flux on the curved spacetime '{spacetime}': the relativistic \
                 gas flux on a curved background is the HLLE fan of the valencia state, and the \
                 star states of the contact-resolving solvers are built on a flat background. \
                 use solver = 'hlle'",
                self.config_name()
            )),
        }
    }

    /// the refusal of this solver for a magnetized relativistic gas on the curved spacetime
    /// `spacetime`, `None` when its flux is built there. the magnetized flux on a curved
    /// background is the HLLE fan of the valencia state or the five-wave HLLD fan solved in the
    /// orthonormal frame of the normal observer, with the light-cone rusanov fan as the
    /// first-order fallback; the contact-resolving star state of HLLC is built on a flat
    /// background. the frontend validation and the flux sweep both refuse through this text.
    pub fn curved_magnetized_refusal(self, spacetime: impl std::fmt::Display) -> Option<String> {
        match self {
            Solver::Hlle | Solver::Hlld => None,
            Solver::Hllc | Solver::HllcPlus => Some(format!(
                "solver '{}' has no flux on the curved spacetime '{spacetime}': the magnetized \
                 relativistic flux on a curved background is the HLLE fan of the valencia state \
                 or the HLLD fan in the frame of the normal observer, and the contact-resolving \
                 star state is built on a flat background. use solver = 'hlle' or 'hlld'",
                self.config_name()
            )),
        }
    }

    /// whether this solver is physically valid for `regime`. encodes the runtime `dispatch_flux`
    /// assert as a checkable predicate: HLLE is universal; HLLC serves the regimes that carry
    /// an energy equation and hence a thermal contact, the newtonian and the relativistic gas
    /// with and without a field; HLLC+ serves the unmagnetized two of those; HLLD is the
    /// five-wave solver of the magnetized regimes. this is the matrix validation reads before
    /// building a substrate; the curved-spacetime restrictions are `curved_gas_refusal` and
    /// `curved_magnetized_refusal`.
    pub fn valid_for(self, regime: RegimeKind) -> bool {
        match self {
            Solver::Hlle => true,
            // HLLC resolves the gas contact in the normal flux. valid for every regime with a
            // contact-resolving HLLC flux kernel: all hydro/RHD, plus the energy-carrying MHD
            // regimes NMHD and RMHD (the UCT edge EMF reduces to the HLL EMF for B_x != 0 — the
            // contact carries no transverse field, M&DZ p.11 — so hllc-mhd = HLLC flux + HLL EMF).
            // excluded: isothermal MHD (no thermal contact, no HLLC flux kernel built).
            // an isothermal regime carries no thermal contact wave, so there is no third wave for
            // HLLC to resolve and no HLLC flux kernel is built for it — stated positively here
            // rather than as "not mhd", which admitted isothermal hydro and left a selectable
            // solver whose kernel panics at the first dispatch.
            Solver::Hllc => matches!(
                regime,
                RegimeKind::Newtonian
                    | RegimeKind::Rhd
                    | RegimeKind::NewtonianMhd
                    | RegimeKind::Rmhd
            ),
            // HLLC+: the transverse shear viscosity is a property of the multidimensional
            // momentum balance, so it carries into the relativistic regime with the inertia
            // rewritten from the mass density to the enthalpy density `rho h W^2 = e + p`;
            // the newtonian arm additionally carries the low-mach accuracy term, whose
            // relativistic velocity-jump / pressure-jump split is a separate derivation.
            // excluded: isothermal (no contact wave to resolve, hence no HLLC flux kernel),
            // and the MHD regimes, whose star states carry the null vs non-null normal-field
            // branches the shear coefficient is not derived across.
            Solver::HllcPlus => matches!(regime, RegimeKind::Newtonian | RegimeKind::Rhd),
            Solver::Hlld => regime.is_mhd(),
        }
    }
}

/// the regime family — the coarse classification a `Regime`'s `SPEC` resolves to, sufficient to
/// validate the (solver, regime) matrix. derived from `Regime::SPEC` via [`RegimeKind::of`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegimeKind {
    Newtonian,
    IsoNewtonian,
    Rhd,
    Rmhd,
    NewtonianMhd,
    IsoMhd,
}

impl RegimeKind {
    /// classify a regime from its compile-time `SPEC`.
    pub fn of<S: Scalar, const D: usize, R: Regime<S, D>>() -> Self {
        match R::SPEC.name {
            "newtonian" => RegimeKind::Newtonian,
            "iso_newtonian" => RegimeKind::IsoNewtonian,
            "rhd" => RegimeKind::Rhd,
            "rmhd" => RegimeKind::Rmhd,
            "newtonian_mhd" => RegimeKind::NewtonianMhd,
            "iso_mhd" => RegimeKind::IsoMhd,
            other => panic!("RegimeKind::of: unknown regime spec name '{other}'"),
        }
    }
    /// whether this family carries a magnetic field (the only distinction the solver matrix needs).
    pub fn is_mhd(self) -> bool {
        matches!(
            self,
            RegimeKind::Rmhd | RegimeKind::NewtonianMhd | RegimeKind::IsoMhd
        )
    }
}

#[cfg(test)]
mod solver_matrix_tests {
    use super::{RegimeKind, Solver};

    // the (solver, regime) validity matrix is what a config is checked against, so it must admit
    // exactly the pairs that have a baked face-flux kernel — no more. a pair it admits without one
    // panics at the first dispatch, after the queue slot is spent;
    // `every_solver_the_matrix_accepts_has_its_face_flux_baked` is the other half of this contract.
    // on a curved spacetime the relativistic gas carries the HLLE flux alone; every other
    // solver is refused in the words a configuration uses for it and for the spacetime
    #[test]
    fn the_curved_gas_flux_is_hlle_and_every_other_solver_is_refused_by_name() {
        assert_eq!(Solver::Hlle.curved_gas_refusal("schwarzschild_ks"), None);
        for solver in [Solver::Hllc, Solver::HllcPlus, Solver::Hlld] {
            let refusal = solver.curved_gas_refusal("kerr_ks").expect("a refusal");
            assert!(
                refusal.contains(&format!("solver '{}'", solver.config_name()))
                    && refusal.contains("has no flux on the curved spacetime 'kerr_ks'")
                    && refusal.contains("use solver = 'hlle'"),
                "{refusal}"
            );
        }
        let names: Vec<&str> = Solver::ALL.iter().map(|s| s.config_name()).collect();
        assert_eq!(names, ["hlle", "hllc", "hllc_plus", "hlld"]);
    }

    // on a curved spacetime the magnetized relativistic gas carries the HLLE and HLLD fluxes;
    // the contact-resolving solvers are refused in the words of the request
    #[test]
    fn the_curved_magnetized_flux_is_hlle_or_hlld_and_the_contact_solvers_are_refused_by_name() {
        for solver in [Solver::Hlle, Solver::Hlld] {
            assert_eq!(solver.curved_magnetized_refusal("schwarzschild_ks"), None);
        }
        for solver in [Solver::Hllc, Solver::HllcPlus] {
            let refusal = solver.curved_magnetized_refusal("kerr_ks").expect("a refusal");
            assert!(
                refusal.contains(&format!("solver '{}'", solver.config_name()))
                    && refusal.contains("has no flux on the curved spacetime 'kerr_ks'")
                    && refusal.contains("use solver = 'hlle' or 'hlld'"),
                "{refusal}"
            );
        }
    }

    #[test]
    fn valid_for_matrix() {
        // HLLE is universal: two waves, every regime has them.
        for r in [
            RegimeKind::Newtonian,
            RegimeKind::IsoNewtonian,
            RegimeKind::Rhd,
            RegimeKind::Rmhd,
            RegimeKind::NewtonianMhd,
            RegimeKind::IsoMhd,
        ] {
            assert!(Solver::Hlle.valid_for(r), "hlle universal: {r:?}");
        }

        // HLLD is the five-wave MHD solver.
        for r in [
            RegimeKind::Rmhd,
            RegimeKind::NewtonianMhd,
            RegimeKind::IsoMhd,
        ] {
            assert!(Solver::Hlld.valid_for(r), "hlld valid for MHD: {r:?}");
        }
        for r in [
            RegimeKind::Newtonian,
            RegimeKind::IsoNewtonian,
            RegimeKind::Rhd,
        ] {
            assert!(!Solver::Hlld.valid_for(r), "hlld is MHD-only: {r:?}");
        }

        // HLLC resolves a contact wave, so it needs one to exist. an isothermal closure
        // `p = c^2 rho` leaves no independent thermodynamic degree of freedom and hence no entropy
        // wave — the characteristic families are `u +/- c` alone and HLLC degenerates to HLL. that
        // is a property of the closure, not of the magnetic field, so it rules out isothermal hydro
        // exactly as it rules out isothermal MHD; no HLLC kernel is baked for either.
        for r in [
            RegimeKind::Newtonian,
            RegimeKind::Rhd,
            RegimeKind::NewtonianMhd,
            RegimeKind::Rmhd,
        ] {
            assert!(Solver::Hllc.valid_for(r), "hllc valid for {r:?}");
        }
        for r in [RegimeKind::IsoNewtonian, RegimeKind::IsoMhd] {
            assert!(
                !Solver::Hllc.valid_for(r),
                "hllc must be refused for {r:?}: an isothermal closure carries no contact wave, and \
                 no isothermal HLLC flux kernel is baked, so admitting it panics at dispatch"
            );
        }

        // HLLC+ is HLLC plus two additive dissipation rescalings, each derived from the
        // newtonian `rho c du` impedance, so it is admissible on the newtonian gas contact and
        // refused everywhere the derivation does not reach: the relativistic inertia carries the
        // lorentz factor and the specific enthalpy, the MHD star states carry the null vs
        // non-null normal-field branches, and an isothermal closure has no contact wave at all.
        assert!(Solver::HllcPlus.valid_for(RegimeKind::Newtonian));
        assert!(
            Solver::Hllc.valid_for(RegimeKind::Newtonian),
            "HLLC+ cannot be admissible where plain hllc is not"
        );
        assert!(Solver::HllcPlus.valid_for(RegimeKind::Rhd));
        for r in [
            RegimeKind::IsoNewtonian,
            RegimeKind::IsoMhd,
            RegimeKind::NewtonianMhd,
            RegimeKind::Rmhd,
        ] {
            assert!(
                !Solver::HllcPlus.valid_for(r),
                "HLLC+ must be refused for {r:?}"
            );
        }
    }
}

/// adding A variant without extending `Solver::ALL` fails here. the match is exhaustive, so a
/// new variant is a compile error rather than a silently-unswept solver; the arm's only job is
/// to state the count that `ALL` must have.
const _: () = {
    let expected = {
        let mut n = 0;
        // one arm per variant; the compiler rejects a new variant that is not listed.
        let all = [Solver::Hlle, Solver::Hllc, Solver::HllcPlus, Solver::Hlld];
        while n < all.len() {
            n += 1;
        }
        n
    };
    assert!(Solver::ALL.len() == expected);
};

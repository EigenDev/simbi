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

mod correction;
pub use correction::{SourceReplayOutcome, FofcDecision, RetryExclusion, FofcReport};

mod slip;
pub use slip::{SlipCuts, SlipPart, NoCuts};

mod solvers;
pub use solvers::{WithViscosity, WithResistivity, WithExcision, Solver, RegimeKind};

use symbi_algebra::OrderedNumeric;

use symbi_carrier::Scalar;

use symbi_hydro::regime::Regime;

use symbi_xpu::{MemorySpace, MemoryStorage};

use crate::state::FieldStore;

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

/// two disjoint sweeps over a fixed tile. the interior sweep reads recovered
/// cells alone. the boundary sweep completes every face after halo refresh.
pub struct SplitFlux<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric> {
    pub interior: FluxApart<D, DOF, Mem, Sc>,
    pub boundary: FluxApart<D, DOF, Mem, Sc>,
}

/// disjoint edge EMFs computed after the corresponding face sweeps.
/// the interior closure reads only local cells and faces. the boundary
/// closure completes every edge after the last sweep direction.
/// when the edge law consumes cell wave speeds, the same closures
/// produce them on the tile interior and its ghost cells, respectively.
pub struct SplitEdges<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric> {
    pub interior: Box<dyn Fn(&FieldStore<D, DOF, Mem, Sc>) + Send + Sync>,
    pub boundary: Box<dyn Fn(&FieldStore<D, DOF, Mem, Sc>) + Send + Sync>,
}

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
    /// bind the storage selected by the kernel set on each root, tile and child.
    fn bind_grid(&self, _store: &mut FieldStore<NDIM, DOF, Mem, Sc>) -> symbi_xpu::Result<()> {
        Ok(())
    }

    /// materialize the operator's per-grid storage before standalone evolution.
    fn prepare_standalone(&self, store: &mut FieldStore<NDIM, DOF, Mem, Sc>) -> symbi_xpu::Result<()> {
        self.bind_grid(store)?;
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

    /// bind the store's sweep for a thread other than the one holding this set.
    /// the callable owns its parameters and requires the same tile layout at execution.
    fn flux_apart(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<FluxApart<NDIM, DOF, Mem, Sc>> {
        None
    }

    /// bind the two sweeps when the opening primitives and the tile geometry
    /// determine every face operand throughout a halo exchange.
    fn split_flux(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<SplitFlux<NDIM, DOF, Mem, Sc>> {
        None
    }

    /// bind edge windows to the same tile and stencil as `split_flux`.
    fn split_efield(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) -> Option<SplitEdges<NDIM, DOF, Mem, Sc>> {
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

    /// fold the instantaneous edge field into the step's EMF integral.
    fn stage_emf(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _args: crate::stage::StageArgs) {}

    /// curl the reconciled integral from step entry and interpolate the cell field.
    fn stage_curl(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>, _args: crate::stage::StageArgs) {}

    /// retain the accepted integral for the next stage, including any corrected edges.
    fn save_stage_emf(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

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
    fn post_godunov(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>, args: crate::stage::StageArgs) {
        self.stage_emf(store, args);
        self.axis_emf(store);
        self.stage_curl(store, args);
        if args.stage + 1 < args.n_stages {
            self.save_stage_emf(store);
        }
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

    /// capture the conserved state for additive sources and first-order corrections.
    /// an explicit snapshot supersedes any alias of the step-entry buffer.
    fn snapshot_stage(&self, store: &FieldStore<NDIM, DOF, Mem, Sc>) {
        self.copy_stage_input(store);
        store.workspace.stage_input_is_un.store(false, std::sync::atomic::Ordering::Relaxed);
        store.mark_stage_input_captured();
    }

    /// copy the current fields to the stage bank on the execution stream.
    /// kernel sets with a snapshot phase supply the copy.
    fn copy_stage_input(&self, _store: &FieldStore<NDIM, DOF, Mem, Sc>) {}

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
        _stores: &[&FieldStore<NDIM, DOF, Mem, Sc>],
        _reference: &FieldStore<NDIM, DOF, Mem, Sc>,
        _dt: f64,
        _cuts: &dyn SlipCuts<NDIM, DOF, Mem, Sc>,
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

#[cfg(test)]
mod solver_matrix_tests;

// =============================================================================
// workspace.rs
//
// Runge-Kutta stages and their scratch fields. the driver marks which
// snapshot holds the stage input for gas and magnetic updates.
//
// usage:
//   let input = store.stage_input();
//   let faces = store.flux_normal_faces(dir);
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::{DefaultMemory, MemoryStorage};

use super::{ConsFieldsGeneric, FieldStore, PrimFieldsGeneric};
use crate::timestep_record::StageCondition;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Timestepping {
    Euler,
    Rk2,
    Rk3,
}

/// grid properties that determine the available CT integrators.
#[derive(Clone, Copy)]
pub struct CtGrid {
    pub dimensions: usize,
    pub flat_cartesian: bool,
    pub device: bool,
    /// storage eligibility at allocation, resolved energy method at dispatch.
    pub poynting_energy_flux: bool,
}

impl CtGrid {
    /// the ideal-gas parameter enters through a double-precision constructor
    /// or through the grid EOS, which stores it in field precision.
    pub fn poynting_gamma<Sc: Scalar>(gamma: f64) -> bool {
        gamma == 4.0 / 3.0 || gamma == Sc::from_f64(4.0 / 3.0).to_f64()
    }

    pub(crate) fn of<const D: usize, Sc: Scalar + OrderedNumeric, Mem: symbi_xpu::MemorySpace>(
        metric: &impl symbi_geometry::Metric<Sc, D>,
        eos: &impl symbi_hydro::eos::Eos<Sc>,
    ) -> Self {
        Self {
            dimensions: D,
            flat_cartesian: metric.geometry() == symbi_geometry::Geometry::Cartesian
                && metric.spacetime() == symbi_geometry::Spacetime::Minkowski,
            device: Mem::IS_DEVICE_ACCESSIBLE,
            poynting_energy_flux: Self::poynting_gamma::<Sc>(eos.gamma_for_ops()),
        }
    }
}

impl Timestepping {
    /// relativistic RK3 uses the stage-local electromagnetic work on every face.
    pub fn requires_poynting(self, regime: &symbi_hydro::RegimeSpec) -> bool {
        self == Self::Rk3 && regime.is_mhd && regime.is_relativistic
    }

    pub fn validate_for(self, regime: &symbi_hydro::RegimeSpec, grid: CtGrid) -> Result<(), super::ConfigError> {
        self.validate_ct(regime, grid, false)
    }

    // managed storage for the explicit coupled predictor has a stricter
    // solver and boundary check when the kernel set binds to the state.
    pub(super) fn validate_storage<Mem: symbi_xpu::MemoryStorage>(
        self,
        regime: &symbi_hydro::RegimeSpec,
        grid: CtGrid,
    ) -> Result<(), super::ConfigError> {
        let coupled = cfg!(all(feature = "gpu", feature = "coupled-device"))
            && Mem::IS_DEVICE_ACCESSIBLE
            && Mem::IS_HOST_ACCESSIBLE;
        self.validate_ct(regime, grid, coupled)
    }

    fn validate_ct(
        self,
        regime: &symbi_hydro::RegimeSpec,
        grid: CtGrid,
        coupled: bool,
    ) -> Result<(), super::ConfigError> {
        let predictor = coupled && grid.dimensions == 2 && self.requires_poynting(regime);
        if self == Self::Rk3 && regime.is_mhd
            && (!matches!(grid.dimensions, 2 | 3)
                || !grid.flat_cartesian
                || (grid.device && !predictor)
                || (self.requires_poynting(regime) && !grid.poynting_energy_flux))
        {
            return Err(super::ConfigError::Rk3ConstrainedTransport);
        }
        Ok(())
    }

    /// a standalone stage using explicit step and stage snapshots.
    pub fn stage_args(self, index: usize, dt: f64) -> crate::stage::StageArgs {
        use crate::driver::{StageStorage, StepPlan};
        StepPlan::new(self.stages(), StageStorage::Separate).stage(index, dt).args
    }

    /// the explicit SSP scheme as Shu-Osher convex coefficients: one `(a0, ac)` row per stage,
    /// where stage `i` updates `cons = a0*u_n + ac*(cons - dt*div(F) + dt*S)`. forward-Euler is
    /// the single row `(0, 1)`; SSP-RK2 (Heun) is the predictor `(0,1)` + the trapezoidal
    /// corrector `(1/2, 1/2)`; SSP-RK3 (Shu-Osher) adds the `(3/4, 1/4)` + `(1/3, 2/3)` rows.
    /// `a0 + ac == 1` for every row (SSP consistency). the gas stage reads these coefficients
    /// as runtime scalars. [`Self::validate_for`] checks that the magnetic update supports the scheme.
    pub const fn stages(self) -> &'static [(f64, f64)] {
        match self {
            Self::Euler => &[(0.0, 1.0)],
            Self::Rk2 => &[(0.0, 1.0), (0.5, 0.5)],
            Self::Rk3 => &[(0.0, 1.0), (0.75, 0.25), (1.0 / 3.0, 2.0 / 3.0)],
        }
    }

    /// the stage condition of a reservoir drained at the depletion rate `rate` (1/time) at the step
    /// entry: the strict bound `1 / rate`. each row combines earlier stage values convexly (`a0`,
    /// `ac` >= 0) with one forward-Euler step of the full `dt`, whose factor `1 - dt rate` on a
    /// linear depletion `q' = -rate q` is positive for `dt < 1 / rate` and zero at
    /// `dt = 1 / rate`, so every table keeps the reservoir positive for a step strictly below the
    /// bound, and its predictor empties the reservoir at the bound. a rate that changes within the
    /// step leaves the later stages to the recovery's own check.
    ///
    /// a nonfinite rate is invalid and admits no step; the condition keeps it as reported. a zero
    /// or negative finite rate (a reservoir that keeps or gains) and a positive rate whose bound
    /// exceeds the largest finite step set no condition and give `None`.
    pub fn depletion_condition(self, rate: f64) -> Option<StageCondition> {
        debug_assert!(
            self.stages().iter().all(|&(a0, ac)| a0 >= 0.0 && ac > 0.0),
            "{self:?}: a stage outside the convex form"
        );
        if !rate.is_finite() {
            return Some(StageCondition::InvalidRate(rate));
        }
        let bound = 1.0 / rate;
        (rate > 0.0 && bound.is_finite()).then_some(StageCondition::Below(bound))
    }
}

/// RK workspace for one partition. `NDIM` = grid dim, `DOF` = vector component dim
/// the `RkWorkspace<D>` alias fills `DOF = NDIM = D`.
pub struct RkWorkspaceGeneric<
    const NDIM: usize,
    const DOF: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub u_n: ConsFieldsGeneric<NDIM, DOF, M, Sc>,
    pub prim_n: PrimFieldsGeneric<NDIM, DOF, M, Sc>,
    /// the per-stage conserved snapshot. distinct from `u_n` (the per-step `u^n`
    /// held for the `a0*u_n` SSP term): `u_stage` is the stage-input cons, taken
    /// before each godunov stage so the additive source pass evaluates `S` at the
    /// same state the fused stage does — the bit-for-bit `fused == plain + additive`
    /// invariant `godunov_with_fused_source` establishes. dead weight unless an
    /// additive source overlay is active (the step loop gates the snapshot).
    pub u_stage: ConsFieldsGeneric<NDIM, DOF, M, Sc>,
    /// when set, every `u_stage` binding resolves to `u_n`. at the first stage of a
    /// multi-stage SSP scheme `snapshot` has just copied `cons -> u_n` and cons still holds that
    /// value, so `u_n` is the stage input — a second copy into `u_stage` would move a full-grid
    /// conserved set carrying the same data. `u_stage` is read-only once written (`snapshot_stage`
    /// is its sole writer), so the alias stays read-only too. the driver sets it per
    /// stage; `binding.rs` is the single site that honors it.
    pub stage_input_is_un: std::sync::atomic::AtomicBool,
    /// disables the stage-0 alias, forcing the `cons -> u_stage` copy at every stage. the
    /// reference path: a reference run evolves the same state both ways and asserts a bit-identical
    /// trajectory, which pins the elision to the physics. `true` (elide) in production.
    pub elide_stage_snapshot: std::sync::atomic::AtomicBool,
    /// set by a decomposed driver for one stage when a neighboring tile's troubled cell lies in
    /// this tile's first ghost layer: the correction then runs on this tile even with a clean
    /// interior, so the faces the two tiles share take one flux. the troubled flag's cut ghosts
    /// hold the neighbor's flags for that stage.
    pub fofc_cut_trouble: std::sync::atomic::AtomicBool,
    /// set while the first-order redo runs its flux sweeps: the sweep's normal-B input then
    /// resolves to the stage-entry face snapshot. `flux_normal_faces` is the one reader.
    pub flux_reads_stage_faces: std::sync::atomic::AtomicBool,
    /// set when a stage folded in two has already decoded this stage's recovery status into the
    /// troubled-cell flag: the correction then counts the flag as it stands, cut ghosts and all,
    /// and leaves the decode to the mark that ran before the flags crossed the cuts.
    pub fofc_marked: std::sync::atomic::AtomicBool,
    /// the count of edge electric fields the stages folded over this store have produced: each
    /// ideal edge field and each completion of one advances it. the evidence of an axis-ring
    /// reconciliation names the count it reconciled at
    pub edge_fields_produced: std::sync::atomic::AtomicU64,
    /// first-order flux-correction scratch: the high-order per-direction conserved fluxes, saved
    /// before FOFC redoes the substage at first order (which overwrites `fields.flux`). the
    /// face-based splice reads HO here and FO from the live `fields.flux`, choosing per face by the
    /// fallback flag so every face carries a single flux -> the re-godunov telescopes
    /// conservatively. touched when a substage fires FOFC; a no-op otherwise and for regimes
    /// that omit FOFC.
    pub flux_ho: [ConsFieldsGeneric<NDIM, DOF, M, Sc>; NDIM],
    /// the TroubledCell channel: the per-cell FOFC fallback flag over the allocated domain,
    /// written exactly 0 or 1 (set iff the value exceeds zero — the one mask convention), with
    /// boundary-consistent ghosts (a face is first-order exactly when either adjacent cell is
    /// flagged). the splice stencil reads it at the two cells sharing each face. produced by the
    /// decode of the authoritative C2pStatus channel: the recovery wrote its accept/reject fact on
    /// this very state and nothing mutates the primitives between the recovery and the fallback
    /// pass, so the decode carries the same fact in the splice kernels' encoding.
    pub fofc_flag: Field<Sc, NDIM, M>,
    /// the FreezeApplied channel: the per-cell freeze act over the interior, written exactly 0 or
    /// 1 by the correcting select itself (set iff the value exceeds zero) — 1 where the select
    /// rejected the spliced candidate and deployed a stage-input parachute (bare or body-evolved;
    /// both waive the cell's conservation for the substage). the freeze count and the census
    /// freeze observations are named reductions of this mask; classification elsewhere predicts,
    /// only the actor reports.
    pub freeze_applied: Field<Sc, NDIM, M>,
    /// the freeze acts that count as decision evidence under the store's retry exclusion, written
    /// by the exclusion kernel over the interior and reduced into the decision count
    pub fofc_evidence: Field<Sc, NDIM, M>,
    /// the cells the correcting select left outside the admissible set, from the recovery's
    /// status after the select: a frozen cell whose stage-input gas no longer pairs with an
    /// admissible state, as under constrained transport, where the redo advances the field
    pub fofc_inadmissible: Field<Sc, NDIM, M>,
    /// the cells whose freeze acts counted toward the last retry request of the first-order
    /// correction, one line each with the stage, written by the correction and taken by the
    /// driver that books the rejection
    pub rejection_evidence: std::sync::Mutex<Vec<String>>,
    /// a test hook: store-local cells each made unrecoverable once, at (iteration, stage, cell,
    /// fired). the stage pipeline writes a negative energy into the stage input after the fluxes,
    /// at the cell wherever the store holds it (a halo copy included), and into the stage output
    /// on the interior before the recovery, so the first-order redo cannot land the cell and the
    /// correcting select freezes it through the production correction and retry decision.
    /// each write happens once and marks its entry fired, so a replayed step runs clean; every
    /// span of a named stage, a replay's included, takes its own stage-input snapshot.
    pub unrecoverable_once: std::sync::Mutex<Vec<(u64, usize, [isize; NDIM], bool)>>,
    /// a test hook: one store-local interior cell whose troubled flag the mark of (iteration,
    /// stage) raises once, its state left physical, so the correction it drives is the
    /// conservative first-order redo on consistent inputs across every tile sharing the cell.
    pub troubled_once: std::sync::Mutex<Option<(u64, usize, [isize; NDIM], bool)>>,
    /// a test hook: one store-local interior cell whose first-order candidate leaves the
    /// admissible set once, at (iteration, stage tag, cell, fired), the tag as `stage_tag` names
    /// the stage. inside the correction pass, after every conservative tier and before the
    /// admissible-boundary projection, the candidate's energy becomes the negative of the stage
    /// input's, while the stage input, the projection's anchor, stays admissible; the projection
    /// then maps the cell onto the boundary of the admissible set and books its receipt. the
    /// correction pass itself runs only where a cell is troubled, so a test arms `troubled_once`
    /// on the same cell and stage.
    pub inadmissible_once: std::sync::Mutex<Option<(u64, u8, [isize; NDIM], bool)>>,
    /// body-feedback reduction scratch, allocated on the first feedback dispatch, so a body-free
    /// sim pays neither the memory nor a per-call allocation. the feedback kernels assign-write
    /// every cell of their dispatch region before the reduction reads it, so a reused buffer
    /// arrives fully defined. sized by the first caller — the split cartesian path needs D+5
    /// fields, the combined curvilinear path MAX_SOURCE_BODIES*(D+5); a sim's geometry picks
    /// exactly one path for its lifetime.
    pub body_scratch: std::sync::OnceLock<Vec<Field<Sc, NDIM, M>>>,
    /// the conservation receipts' integrand scratch: one full-domain field per batched channel,
    /// allocated on the first receipt and reused by every stage after
    pub ledger_scratch: std::sync::OnceLock<Vec<Field<Sc, NDIM, M>>>,
    /// the stage-local write ledger (debug builds only): the set of buffers a dispatch has
    /// written since the stage began, identified by address so the several wire names that alias
    /// one buffer (`prim.mag[k]` / `bcell[k]` / `cons.mag_k`, `flux.mag_k` / `bf_d_c`) collapse to
    /// one entry. `dispatch_named` records its outputs here and checks its stage-local inputs
    /// against it.
    ///
    /// this closes a gap that survives the phase table. that table declares reads and writes per
    /// phase, and which fields a phase touches depends on the configuration — the curved HLL flux
    /// consumes the materialized wave speeds while the HLLD arm solves its own fan — so a phase
    /// whose kernel set makes it a no-op still credits its declared writes and the next phase's
    /// read check passes on an unfilled buffer. the ledger records the writes that happened.
    ///
    /// `None` outside a stage, which disables the check. the question "did an earlier pass of this
    /// stage write this?" has an answer inside a stage; a caller driving a kernel directly (a
    /// harness seeding flux buffers by hand, then invoking one substrate entry point) sits outside
    /// one, and its writes stay out of this ledger.
    #[cfg(debug_assertions)]
    pub stage_writes: std::sync::Mutex<Option<std::collections::HashSet<usize>>>,
    /// per-registration census scratch, allocated on the first sample and reused after.
    ///
    /// one full-grid field per accumulator plus the segment — order 384 mb for sixteen
    /// accumulators over three million cells — so allocating and freeing it per sample churns
    /// that much memory for artifacts of fixed shape. the exclusion default is written once with
    /// it: the ghost band is static, and the sweep overwrites every interior cell each sample, so
    /// every value a sample reads is one it has just written.
    pub census_scratch: std::sync::OnceLock<Vec<crate::census::CensusFields<NDIM, M>>>,
}

/// the natural case: vector dimension == grid dimension.
pub type RkWorkspace<const D: usize, M = DefaultMemory, Sc = f64> = RkWorkspaceGeneric<D, D, M, Sc>;

impl<const NDIM: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>
    FieldStore<NDIM, DOF, Mem, Sc>
{
    /// record that the primitive fields now hold a state recovered from the conserved
    /// fields. every conserved-to-primitive pass calls this; readers of `prim.*` outside
    /// the evolve loop check it before trusting what they find there.
    #[inline]
    pub fn mark_primitives_recovered(&self) {
        self.primitives_recovered
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.primitive_halo_current
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// record that the primitive halo holds the neighbors' values exchanged after the last
    /// recovery
    #[inline]
    pub fn mark_primitive_halo_current(&self) {
        self.primitive_halo_current
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// what the store holds for an operator that would run as its stage opens
    #[inline]
    pub fn stage_open_facts(&self) -> crate::stage_readiness::StoreFacts {
        crate::stage_readiness::StoreFacts {
            interior_recovered: self.has_recovered_primitives(),
            halo_current: self
                .primitive_halo_current
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// whether the primitive fields have been recovered from the conserved fields at
    /// least once. false on a freshly seeded store, where `prim.*` is still zeros.
    #[inline]
    pub fn has_recovered_primitives(&self) -> bool {
        self.primitives_recovered
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// record that the stage-input snapshot now holds this stage's input state. the snapshot
    /// phase calls this, and so does the driver when it elides the copy because `u_n` already
    /// holds it.
    #[inline]
    pub fn mark_stage_input_captured(&self) {
        self.stage_input_captured
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// whether the stage input has been captured at least once. false on a freshly allocated
    /// store, where the snapshot buffer is still zeros — and a source that evaluates its
    /// contribution there computes `rho = 0`, i.e. no force at all, silently.
    #[inline]
    pub fn has_stage_input(&self) -> bool {
        self.stage_input_captured
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// the conserved stage input. the first stage of a multi-stage scheme can
    /// reuse the step-entry snapshot when the driver elides the stage copy.
    #[inline]
    pub fn stage_input(&self) -> &ConsFieldsGeneric<NDIM, DOF, Mem, Sc> {
        debug_assert!(
            self.has_stage_input(),
            "the stage input was read before any stage captured it, so it is still zeros. a \
             source evaluated there sees rho = 0 and contributes NOTHING, silently. drive this \
             through the stage pipeline, or call `snapshot_stage` first"
        );
        if self
            .workspace
            .stage_input_is_un
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            &self.workspace.u_n
        } else {
            &self.workspace.u_stage
        }
    }

    /// the face field a flux sweep along `dir` reads as its normal B: the live faces, or the
    /// stage-entry snapshot while the first-order redo sweeps.
    pub fn flux_normal_faces(&self, dir: usize) -> &Field<Sc, NDIM, Mem> {
        let mhd = self
            .fields
            .mhd
            .as_ref()
            .expect("flux_normal_faces requires MHD fields");
        if self
            .workspace
            .flux_reads_stage_faces
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            &mhd.bface_stage[dir]
        } else {
            &mhd.bface[dir]
        }
    }

    /// the matching cell magnetic field for [`Self::stage_input`].
    pub fn bcell_stage_input(&self) -> &crate::state::BcellFields<NDIM, DOF, Mem, Sc> {
        let mhd = self
            .fields
            .mhd
            .as_ref()
            .expect("bcell_stage_input requires MHD fields");
        if self
            .workspace
            .stage_input_is_un
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            &mhd.bcell_n
        } else {
            &mhd.bcell_stage
        }
    }
}

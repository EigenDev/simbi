// =============================================================================
// march.rs
//
// advance a hierarchy on the root clock. select a step from level limits and commit or
// restore its attempt.
//
// usage:
//   hierarchy.evolve(t_final);
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::super::transfer::{bcell_from_bface_region, restrict_cell_field};
use super::{Hierarchy, HierarchyRetrySidecars, RATIO, evolve_tiles};
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::driver::{advance_state_clock, local_timestep, prof};
use symbi_sim::hydro_ops::scan_c2p_errors;
use symbi_sim::run_diagnostics::MarchHalt;
use symbi_sim::step_transaction::{IntervalDecision, IntervalPass};
use symbi_sim::step_transaction::{RootAttempt, StepHalt, take_local_step};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

/// A positive CFL estimate may increase by an arbitrary factor after a transient fast cell
/// disappears; only estimates that cannot advance time are fatal. Keep this predicate separate
/// from the final-time/user clamps so NaN cannot be hidden by `f64::min`.
#[inline]
fn fatal_cfl_dt(dt_cfl: f64) -> bool {
    dt_cfl.is_nan() || dt_cfl <= 0.0
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    /// march the hierarchy to t_final: the root's cfl sets dt, advance_level
    /// recurses through the levels, then the root advances its clock and body
    /// state (mirroring evolve_with_callback).
    pub fn evolve(
        &mut self,
        t_final: f64,
    ) -> symbi_xpu::Result<symbi_sim::run_diagnostics::RunDiagnostics> {
        self.evolve_with_callback(t_final, u64::MAX, |_| std::ops::ControlFlow::Continue(()))
    }

    /// evolve with a periodic observer: the callback fires every `interval`
    /// root iterations and once after the final step, with the device queue
    /// drained first so it may read fields from the host (the same contract
    /// as the single-level sim::evolve::evolve_with_callback).
    pub fn evolve_with_callback(
        &mut self,
        t_final: f64,
        interval: u64,
        callback: impl FnMut(&Self) -> std::ops::ControlFlow<()>,
    ) -> symbi_xpu::Result<symbi_sim::run_diagnostics::RunDiagnostics> {
        self.evolve_with_callback_impl(t_final, interval, true, callback)
    }

    /// continue a checkpoint-restored hierarchy whose primitive and staggered
    /// magnetic interiors represent the accepted step tail. physical ghost
    /// bands are reconstructed without re-running c2p or bcell recovery.
    pub fn resume_with_callback(
        &mut self,
        t_final: f64,
        interval: u64,
        callback: impl FnMut(&Self) -> std::ops::ControlFlow<()>,
    ) -> symbi_xpu::Result<symbi_sim::run_diagnostics::RunDiagnostics> {
        for ll in 0..self.levels.len() {
            self.fill_physical_ghosts(ll);
        }
        self.evolve_with_callback_impl(t_final, interval, false, callback)
    }

    fn validate_grids(&self) -> symbi_xpu::Result<()> {
        for (ll, level) in self.levels.iter().enumerate() {
            level
                .kernels
                .validate_grid(&level.state, self.levels.len() > 1)?;
            self.validate_local_faces(ll)?;
        }
        Ok(())
    }

    fn evolve_with_callback_impl(
        &mut self,
        t_final: f64,
        interval: u64,
        prepare_initial_state: bool,
        mut callback: impl FnMut(&Self) -> std::ops::ControlFlow<()>,
    ) -> symbi_xpu::Result<symbi_sim::run_diagnostics::RunDiagnostics> {
        self.validate_grids()?;
        symbi_sim::retry_guard::assert_one_retry_exclusion(
            self.levels.iter().map(|l| &l.state.retry_exclusion),
        );
        // homologous mesh motion applies on a single grid: the hierarchy's flux
        // registers and transfer operators are written for a fixed mesh. a
        // 1-level hierarchy runs without registers or transfer, so motion is
        // safe there (it reproduces the single-grid evolve); refined runs are
        // refused.
        assert!(
            self.levels.len() == 1
                || self
                    .levels
                    .iter()
                    .all(|l| { l.state.motion.a_dot == 0.0 && l.state.motion.a == 1.0 }),
            "refinement: mesh motion is uni-grid only (the registers carry no scale factor)"
        );
        if prepare_initial_state {
            self.init_levels();
        }
        // the uni-grid march is the one-tile case of the shared driver: no decomposition
        // context, so the exchange schedule is empty and the step runs the uni-grid
        // transaction. the driver owns the watchdog, the step-panic catch, and the
        // observer cadence for every shape.
        let diagnostics =
            evolve_tiles::<R, NDIM, DOF, M, E, S, Mem, K, symbi_sim::decomp::LocalCopy, _, Sc>(
                std::slice::from_mut(self),
                None,
                t_final,
                interval,
                |ts| callback(&ts[0]),
            );
        Ok(diagnostics)
    }

    /// run the one-time IC preparation at the current time: bcell-from-bface,
    /// c2p to populate the primitive buffer from the seeded conserved state, the
    /// coarse-fine prolong, and the ghost fill. the drivers call this internally
    /// at evolve start; a caller that snapshots state at t=0 (the binding's
    /// initial-condition checkpoint) must call it first, so that snapshot carries
    /// recovered primitives and cell-centered B rather than zeroed scratch
    /// buffers. on an isolated tile, shared patch endpoints keep their seed
    /// and the adjacent face halos await the collective prime. idempotent.
    pub fn prime(&mut self) {
        self.init_levels();
    }

    /// advance exactly `nsteps` root steps (the smoke/diagnostic driver).
    pub fn evolve_steps(&mut self, nsteps: u64) -> symbi_xpu::Result<()> {
        self.validate_grids()?;
        self.init_levels();
        for _ in 0..nsteps {
            self.step_root(f64::INFINITY);
        }
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        Ok(())
    }

    /// initial setup. mhd pairs first restrict the staggered B downward
    /// (finest pair first) so the invariant "coarse face = average of its fine
    /// faces" holds from step 0 — the emf reflux preserves it thereafter, and
    /// divB exactness across the interface depends on it. then coarsest-first:
    /// c2p, coarse-fine prolong (alpha = 1: the current coarse prims; prim_old
    /// is still zeroed and contributes (1-1)*0), then the physical ghost fill,
    /// with the loud c2p check. idempotent.
    pub(super) fn init_levels(&mut self) {
        self.priming = true;
        self.init_levels_body();
        self.priming = false;
    }

    /// restrict the initial staggered field from the leaves inward.
    /// the caller owns primitive recovery and halo exchange on each level.
    pub fn prime_magnetic_faces(&self) {
        for ll in (0..self.levels.len().saturating_sub(1)).rev() {
            if self.levels[ll].state.fields.mhd.is_none() {
                continue;
            }
            let (lo, hi) = self.levels.split_at(ll + 1);
            let coarse = &lo[ll];
            let fine = &hi[0];
            let cov = coarse.coverage.as_ref().unwrap();
            let cmhd = coarse.state.fields.mhd.as_ref().unwrap();
            let fmhd = fine.state.fields.mhd.as_ref().unwrap();
            for aa in 0..DOF {
                restrict_cell_field(&fmhd.bcell[aa], &cmhd.bcell[aa], cov);
            }
            self.restrict_faces_into(ll);
            bcell_from_bface_region(cmhd, coarse.state.fields.cons.nrg_field(), cov);
        }
    }

    fn init_levels_body(&mut self) {
        self.prime_magnetic_faces();
        for ll in 0..self.levels.len() {
            let lvl = &self.levels[ll];
            lvl.kernels.c2p(&lvl.state);
            if ll > 0 {
                self.prolong_cf(ll, 1.0);
            }
            self.fill_physical_ghosts(ll);
            // the error scan reads c2p_error from the host mid-queue.
            symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
            let err = scan_c2p_errors(&lvl.state);
            if err.is_err() {
                let first_state = symbi_sim::hydro_ops::first_c2p_failure_state(&lvl.state)
                    .unwrap_or_else(|| "unavailable".to_string());
                panic!(
                    "hierarchy: c2p failed on initial conditions at level {} (time {:.4e}): {}; \
                     first state: {}",
                    ll, lvl.state.time, err, first_state
                );
            }
        }
    }

    /// apply the shared candidate checks in level order. a failed estimate
    /// stays attached to this tile for its crash report.
    fn raw_root_cfl(&self) -> f64 {
        let levels = self.level_cfl_candidates().into_iter().map(|(_, dt)| dt);
        symbi_sim::driver::minimum_candidate(levels).unwrap_or_else(|bad| bad.value)
    }

    /// whether level `ll` evolves some cell of its own: a tile's level lying wholly under a finer
    /// level holds restrictions alone and sets no timestep
    pub fn level_evolves_cells(&self, ll: usize) -> bool {
        let state = &self.levels[ll].state;
        !state
            .composite_ownership
            .evolution_regions(&state.geom.interior)
            .is_empty()
    }

    /// the raw timestep candidate in root units of every level evolving some cell of its own, as
    /// `(level, candidate)` in level order; a candidate that is NaN or non-positive is returned as
    /// it is, so a caller judges it before any clamp can hide it
    pub fn level_cfl_candidates(&self) -> Vec<(usize, f64)> {
        prof("cfl", || {
            (0..self.levels.len())
                .filter(|&ll| self.level_evolves_cells(ll))
                .map(|ll| {
                    let lvl = &self.levels[ll];
                    (
                        ll,
                        lvl.kernels.cfl(&lvl.state) * RATIO.pow(ll as u32) as f64,
                    )
                })
                .collect()
        })
    }

    /// the user clamp (max_dt > 0): pins the dt sequence across runs whose CFL estimators
    /// differ. a fatal candidate (NaN or non-positive) passes through unclamped, since
    /// `f64::min` would replace a NaN with the clamp
    pub fn clamp_dt(&self, dt_cfl: f64) -> f64 {
        let clamp = self.levels[0].state.max_dt;
        if clamp > 0.0 && !fatal_cfl_dt(dt_cfl) {
            dt_cfl.min(clamp)
        } else {
            dt_cfl
        }
    }

    pub fn root_cfl_dt(&self) -> f64 {
        // same full-grid wave-speed pass as `step_root`; instrumented under the same phase name so a
        // decomposed run attributes it identically.
        let dt_cfl = prof("cfl", || self.raw_root_cfl());
        self.clamp_dt(dt_cfl)
    }

    fn step_root(&mut self, t_final: f64) {
        self.assert_cf_order_pairing();
        // the per-root-step wave-speed pass + global min reduction. instrumented because it is a
        // full-grid read of prim on every level, once per step, and sits outside the substage loop:
        // at a small domain / high step count it is a large fraction of the step that per-phase
        // timing inside the substage loop would leave unattributed.
        let remaining = t_final - self.levels[0].state.time;
        let Some(dt) = agree_tiles_dt(std::slice::from_mut(self), None, remaining) else {
            return;
        };
        let dt = match self.forced_dt_cap {
            Some((step, cap)) if step == self.levels[0].state.iteration => {
                self.forced_dt_cap = None;
                dt.min(cap)
            }
            _ => dt,
        };
        self.step_root_with_dt(dt);
    }

    /// cap the agreed root timestep of root step `step` at `cap` once: a test facility for the
    /// clean control of a rejection at that step
    pub fn cap_root_dt_once_at(&mut self, step: u64, cap: f64) {
        self.forced_dt_cap = Some((step, cap));
    }

    /// record a fatal timestep estimate and halt on this state: the evolve loop reports it and the
    /// driver snapshots `.crashed.h5` from the last computed state. a larger positive estimate is
    /// never itself unsafe (it means the maximum signal speed fell), so a fatal estimate is only a
    /// NaN, infinite or non-positive one.
    fn record_cfl_crash(&mut self, dt_cfl: f64) {
        let root = &self.levels[0].state;
        self.crash = Some(
            MarchHalt::invalid_estimate(root.iteration, root.time, self.prev_dt_cfl, dt_cfl).into(),
        );
    }

    /// record a root step the shared transaction halted: the entry it restored is the state the
    /// crash publishes
    pub(super) fn record_step_halt(&mut self, halt: StepHalt) {
        let root = &self.levels[0].state;
        self.crash =
            Some(MarchHalt::from_step(root.iteration, root.time, self.prev_dt_cfl, halt).into());
    }

    /// whether a root attempt can be rejected: a level's FOFC can request a retry, a forced
    /// rejection is armed, or the magnetic-slip composite can fail its solve
    pub fn root_step_rejectable(&self) -> bool {
        self.levels.iter().any(|level| level.kernels.fofc_active())
            || self.forced_fine_rejection_pending()
            || self.finest_has_magnetic_slip()
    }

    /// a common interval across the hierarchy. the supplied stage sequence
    /// returns true when every level succeeds. the shared root transaction
    /// restores all levels together and owns the retry clock and guard.
    /// the callback may advance local clocks for nested substeps. the
    /// transaction restores those clocks with the fields on rejection.
    /// the caller publishes the common endpoint on acceptance.
    pub fn try_synchronized_interval(
        &mut self,
        candidate: f64,
        mut stages: impl FnMut(&mut Self, f64) -> bool,
    ) -> symbi_sim::step_transaction::RootStepReport {
        self.try_interval_with_replay(candidate, |h, dt, _| {
            if stages(h, dt) { IntervalDecision::Complete } else { IntervalDecision::Reject }
        })
    }

    /// start the primary pass at every new dt. an unavailable plan
    /// restores the entry and runs the alternate pass once at that dt.
    /// a rejection or an unavailable alternate rejects the interval.
    pub fn try_interval_with_replay(
        &mut self,
        candidate: f64,
        mut stages: impl FnMut(&mut Self, f64, IntervalPass) -> IntervalDecision,
    ) -> symbi_sim::step_transaction::RootStepReport {
        Self::try_collective_interval(std::slice::from_mut(self), candidate, |tiles, dt, pass| {
            stages(&mut tiles[0], dt, pass)
        })
    }

    /// run a single attempt transaction over all participating hierarchies.
    /// the stage driver supplies one collective decision and owns cut halos
    /// on every pass. each tile retains its own field and sidecar snapshots.
    pub fn try_collective_interval(
        tiles: &mut [Self],
        candidate: f64,
        mut stages: impl FnMut(&mut [Self], f64, IntervalPass) -> IntervalDecision,
    ) -> symbi_sim::step_transaction::RootStepReport {
        let Ok(report) = Self::try_resident_interval(tiles, candidate, |tiles, dt, pass| {
            Ok::<_, std::convert::Infallible>(stages(tiles, dt, pass))
        });
        report
    }

    /// a failed local operation rolls every tile back to the entry snapshot.
    /// one resident grid owns its ghost fill. a partition fills its cut halos.
    pub fn try_resident_interval<F>(
        tiles: &mut [Self],
        candidate: f64,
        stages: impl FnMut(&mut [Self], f64, IntervalPass) -> Result<IntervalDecision, F>,
    ) -> Result<symbi_sim::step_transaction::RootStepReport, F> {
        Self::interval(tiles, candidate, tiles.len() == 1, stages)
    }

    /// each worker supplies its resident hierarchies. the stage driver owns
    /// halo exchange even on a worker with a single resident tile. a failed
    /// transport restores the interval entry and ends the transaction.
    pub fn try_worker_interval<F>(
        tiles: &mut [Self],
        candidate: f64,
        stages: impl FnMut(&mut [Self], f64, IntervalPass) -> Result<IntervalDecision, F>,
    ) -> Result<symbi_sim::step_transaction::RootStepReport, F> {
        Self::interval(tiles, candidate, false, stages)
    }

    fn interval<F>(
        tiles: &mut [Self],
        candidate: f64,
        local_halos: bool,
        mut stages: impl FnMut(&mut [Self], f64, IntervalPass) -> Result<IntervalDecision, F>,
    ) -> Result<symbi_sim::step_transaction::RootStepReport, F> {
        use symbi_sim::step_transaction::{RootStep, RootStepReport};
        if tiles.is_empty() || tiles.iter().any(|h| {
            h.levels.is_empty() || h.levels.iter().any(|level| {
                !level.kernels.rollback_snapshot_is_complete(&level.state)
            })
        }) {
            return Ok(RootStepReport {
                step: RootStep::Halted(StepHalt::Unrecoverable {
                    detail: "synchronized interval requires a root and complete level snapshots".into(),
                }),
                rejected: 0,
            });
        }
        let root = &tiles[0].levels[0].state;
        let (time, guard) = (root.time, root.retry_guard);
        if tiles[1..].iter().any(|h| {
            let s = &h.levels[0].state;
            s.time != time || s.iteration != root.iteration
                || s.retry_guard != guard || s.severe_streak != root.severe_streak
        }) {
            return Ok(RootStepReport {
                step: RootStep::Halted(StepHalt::Unrecoverable {
                    detail: "collective interval requires a common root clock and retry guard".into(),
                }),
                rejected: 0,
            });
        }
        let mut attempt = HierarchyAttempt {
            tiles,
            restorable: false,
            sidecars: None,
            synchronized: Some(&mut stages),
            local_halos,
        };
        symbi_sim::step_transaction::take_root_step_report(&mut attempt, &guard, candidate, time)
    }

    /// one root step at an already-selected dt: the shared step transaction over this
    /// hierarchy's attempt, then the accepted-step tail (tracer migration, census, clock and
    /// motion, body feedback). a step the retry guard or the timestep floor ends restores the
    /// step entry and records the halt in `crash`. callable with any admissible dt, which is
    /// what lets a multi-tile driver select a global minimum and drive each tile with it.
    pub fn step_root_with_dt(&mut self, candidate: f64) {
        self.establish_decision_exclusion();
        let time = self.levels[0].state.time;
        let guard = self.levels[0].state.retry_guard;
        let mut attempt = HierarchyAttempt {
            tiles: std::slice::from_mut(self),
            restorable: false,
            sidecars: None,
            synchronized: None,
            local_halos: true,
        };
        let dt = match take_local_step(&mut attempt, &guard, candidate, time) {
            Ok(dt) => dt,
            Err(halt) => {
                self.record_step_halt(halt);
                return;
            }
        };
        if self
            .levels
            .iter()
            .any(|level| level.state.continuous_tracers.is_some())
        {
            self.migrate_continuous_tracers_to_finest()
                .unwrap_or_else(|detail| panic!("continuous tracer refinement transfer: {detail}"));
        }

        // horizon excision runs once per step after the full RK combination, the same
        // point the single-grid loop applies it: the causally disconnected cells inside
        // the excision sphere take a zero-gradient fill. viscous / excise /
        // horizon-ledger / penalize run in the finest level's tail (level_step_tail),
        // in the uni-grid driver's exact order.

        let root = &mut self.levels[0];
        // homologous linear advance, taken when the run leaves the motion law untraced.
        advance_state_clock(&mut root.state, dt);
        self.root_body_step(dt);
        // the census rows of the step carry the clock of the state they hold, the bodies
        // included: a moving body masks the cells it covers at that clock
        self.census_sample_root_step();
    }

    /// the registered binned reductions, at the tail of the accepted step: the stage sequence has
    /// finished and its last stage ended in a conserved-to-primitive recovery, so the primitives
    /// every census reads belong to the state at this time. sampling mid-stage would bin a
    /// partially advanced state.
    ///
    /// every level contributes its leaf cells: a cell a finer level resolves is excluded here and
    /// counted there, so the refined volume enters the reduction exactly once at the finest
    /// resolution that covers it. counting a covered coarse cell as well would inflate every
    /// extensive total by the refined volume — a wrong number that looks entirely reasonable,
    /// since it is smooth, positive, and of the right order.
    pub fn census_sample_root_step(&mut self) {
        if self.levels[0].state.censuses.is_empty() {
            return;
        }
        let ops: Vec<_> = self.levels[0]
            .state
            .censuses
            .iter()
            .map(|r| r.evaluator.spec().op())
            .collect();
        // the registrations live on the root, which owns the history; every level is reduced
        // against that one list. a level carrying its own (empty) list would contribute
        // nothing while its volume stayed excluded from the parent.
        let registrations = &self.levels[0].state.store.censuses;
        let root_step = Some(symbi_sim::census::Cadence::RootStep);
        let time = self.levels[0].state.time;
        let mut totals = symbi_substrate::census_sample::level_partials_exact(
            &self.levels[0].state,
            registrations,
            0,
            root_step,
            self.levels[0].state.composite_ownership.coverage.as_ref(),
            self.census_nonphysical(0),
            time,
        );
        for level in 1..self.levels.len() {
            let partial = symbi_substrate::census_sample::level_partials_exact(
                &self.levels[level].state,
                registrations,
                0,
                root_step,
                self.levels[level]
                    .state
                    .composite_ownership
                    .coverage
                    .as_ref(),
                self.census_nonphysical(level),
                time,
            );
            symbi_substrate::census_sample::merge_partials(&mut totals, &partial, &ops);
        }
        // an additive census sums every level's leaf cells exactly and rounds once
        self.levels[0].state.store.record_census(time, 0, &totals);
    }
}

/// the root timestep every tile of a lockstep march takes: each tile's raw estimate over its
/// levels in root units, agreed through the shared timestep agreement under the root's user cap
/// and the time left to `t_final`. each tile keeps its own raw estimate for the next crash report;
/// a fatal estimate is recorded on the tile that holds it, and the march halts on its last state.
pub(super) fn agree_tiles_dt<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    devices: Option<&[i32]>,
    remaining: f64,
) -> Option<f64>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    let raws: Vec<f64> = (0..tiles.len())
        .map(|i| match devices {
            Some(devices) => {
                symbi_xpu::with_device(devices[i], || prof("cfl", || tiles[i].raw_root_cfl()))
            }
            None => prof("cfl", || tiles[i].raw_root_cfl()),
        })
        .collect();
    let root = &tiles[0].levels[0].state;
    match local_timestep(raws.iter().copied(), root.max_dt, remaining) {
        Ok(agreed) => {
            for (tile, raw) in tiles.iter_mut().zip(&raws) {
                tile.prev_dt_cfl = *raw;
            }
            Some(agreed.dt)
        }
        Err(bad) => {
            tiles[bad.index].record_cfl_crash(bad.value);
            None
        }
    }
}

/// the attempts of one hierarchy's root step: every level's retry snapshot when the step can be
/// rejected, the finer levels' attempt entry, and the host side-cars (tracers, bodies, motion,
/// clocks, censuses) captured at the first attempt
struct HierarchyAttempt<'h, R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, F, Sc: Scalar + OrderedNumeric>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    tiles: &'h mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    restorable: bool,
    // keep the single hierarchy snapshot inline and allocate only for peer tiles.
    sidecars: Option<(HierarchyRetrySidecars<NDIM>, Vec<HierarchyRetrySidecars<NDIM>>)>,
    local_halos: bool,
    synchronized: Option<&'h mut dyn FnMut(&mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>], f64, IntervalPass) -> Result<IntervalDecision, F>>,
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, F, Sc: Scalar + OrderedNumeric> RootAttempt
    for HierarchyAttempt<'_, R, NDIM, DOF, M, E, S, Mem, K, F, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    type Error = F;

    fn rejectable(&mut self) -> bool {
        self.synchronized.is_some() || self.tiles[0].root_step_rejectable()
    }

    fn capture(&mut self, _dt: f64, restorable: bool) -> Result<(), Self::Error> {
        self.sidecars.get_or_insert_with(|| {
            let mut snapshots = self.tiles.iter().map(Hierarchy::snapshot_retry_sidecars);
            (snapshots.next().expect("a root tile"), snapshots.collect())
        });
        self.restorable = restorable;
        for hier in &*self.tiles {
            if restorable {
                for level in &hier.levels {
                    level.kernels.snapshot_retry(&level.state);
                }
            }
            hier.snapshot_attempt_entry();
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, Self::Error> {
        if let Some(stages) = &mut self.synchronized {
            let mut result = stages(self.tiles, dt, IntervalPass::Primary);
            if matches!(result, Ok(IntervalDecision::Unavailable)) {
                symbi_sim::step_transaction::restore_entry(self)?;
                self.capture(dt, true)?;
                let stages = self.synchronized.as_mut().expect("the interval owns the stage plan");
                result = stages(self.tiles, dt, IntervalPass::Alternate);
            }
            if result.is_err() {
                symbi_sim::step_transaction::restore_entry(self)?;
            }
            return result.map(|decision| decision == IntervalDecision::Complete);
        }
        // a slip-enabled draining body runs the palindromic D-M-H-M-D coupled step in place of the
        // plain RK march; the capture above (taken before the first D) is the boundary its retry
        // restores to. a body with no magnetic slip keeps the ordinary advance bit-for-bit.
        let failed = if self.tiles[0].finest_has_magnetic_slip() {
            self.tiles[0].advance_slip_coupled_step(0, dt, 0.0)
        } else {
            self.tiles[0].advance_level(0, dt, 0.0)
        };
        Ok(!failed)
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        // the rejection counts against this root attempt, a fine substep's included
        let mut evidence = Vec::new();
        for (ll, level) in self.tiles.iter().flat_map(|h| h.levels.iter().enumerate()) {
            evidence.extend(symbi_sim::retry_guard::take_evidence(
                &level.state,
                &format!("level {ll}"),
                rejections,
            ));
        }
        evidence
    }

    fn restore(&mut self) -> Result<(), Self::Error> {
        assert!(
            self.restorable,
            "a root step restored from an incomplete capture"
        );
        let (first, rest) = self.sidecars.as_ref().expect("the first attempt captured the sidecars");
        let local = self.local_halos;
        for (hier, snapshot) in self.tiles.iter_mut().zip(std::iter::once(first).chain(rest)) {
            for level in &hier.levels {
                level.kernels.restore_step(&level.state);
            }
            hier.restore_attempt_entry();
            hier.restore_retry_sidecars(snapshot);
            if self.synchronized.is_some() && local {
                for ll in 1..hier.levels.len() {
                    hier.prolong_cf(ll, 1.);
                    hier.fill_physical_ghosts(ll);
                }
            }
        }
        Ok(())
    }

    fn contains_panics(&self) -> bool {
        // a panicked attempt ends at its restored entry only where the restore is complete: every
        // level's fields by its kernels, every side-car by the hierarchy
        self.tiles.iter().flat_map(|h| &h.levels)
            .all(|level| level.kernels.field_rollback_is_complete(&level.state))
    }

    fn severe_streak(&mut self) -> u32 {
        self.tiles[0].levels[0].state.severe_streak
    }

    fn set_severe_streak(&mut self, streak: u32) {
        for hier in &mut *self.tiles {
            hier.levels[0].state.severe_streak = streak;
        }
    }
}

#[cfg(test)]
mod cfl_watchdog_tests {
    use super::fatal_cfl_dt;

    #[test]
    fn recovered_transient_wave_speed_is_not_a_crash() {
        // A pressure-supported density hole can briefly make c_s, and hence the CFL rate,
        // enormous. Once it refills, an arbitrarily larger positive dt is safe.
        assert!(!fatal_cfl_dt(1.653_851e-10));
        assert!(!fatal_cfl_dt(4.127_354e-5));
        assert!(!fatal_cfl_dt(f64::INFINITY));
        assert!(fatal_cfl_dt(f64::NAN));
        assert!(fatal_cfl_dt(0.0));
        assert!(fatal_cfl_dt(-1.0));
    }
}

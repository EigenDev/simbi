// =============================================================================
// level.rs
//
// advance a refinement level, sample its fluxes and synchronize coarse and fine fields.
//
// usage:
//  let retry = hierarchy.advance_level(level, dt, alpha0);
// =============================================================================

use super::super::coverage::shell_around;
use super::super::equilibrium::accumulate as equilibrium_accumulate;
use super::super::phase_probe;
use super::super::tracer_interface::interface_mass_transfers;
use super::super::transfer::{
    BandSeam, BandSide, FaceMetric, ProlongSweepScratch, band_seam, bcell_from_bface_region,
    bface_cf_halo_slabs, cf_ghost_slabs, clip_to_prolongable, copy_field_region,
    prolong_face_field, prolong_face_field_densitized, prolong_field, prolong_prims_balanced,
    prolong_prims_swept, prolong_prims_targeted, restrict_bface, restrict_bface_densitized,
    restrict_cell_field, restrict_cons, rewrite_band_seam,
};
use super::{
    Hierarchy, LevelData, PrimStencil, RATIO, SLIP_FINE_SUBSTEPS, SlipFailPoint, StageMark, index_offsets,
    restore_cons_region, save_prim_old, slip_failure_fires, slip_schedule_record,
    uniform_cartesian, wb_band_enabled, wb_ghost_enabled,
};
use symbi_algebra::{Domain, Space};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::collective_stage::StageCollective;
use symbi_sim::driver::{
    PlannedStage, StageStorage, StepPlan, advance_clock, bind_stage_motion, book_horizon_receipt,
    horizon_partial_of, horizon_request, prof,
};
use symbi_sim::stage::{HookPoint, StageArgs};
use symbi_sim::state::{Boundaries, BoundaryType, SimStateGeneric};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    /// advance one level by dt, then subcycle the finer level, restrict, and
    /// reflux. `alpha0` is this level's substep start as a fraction of the
    /// parent's step; 0.0 on the root. the coarse-fine ghosts are
    /// stage-correct in time: the prolong feeding stage k reconstructs at the
    /// shu-osher stage time `alpha0 + c_k / RATIO` (see
    /// stage_time_fractions), which restores second-order temporal coupling
    /// at the interface — substep-start-frozen ghosts measurably collapse the
    /// boundary to first order. the stage loop mirrors sim/evolve.rs::step, and a
    /// 1-level hierarchy reproduces it bit-for-bit.
    pub(super) fn advance_level(&mut self, level: usize, dt: f64, alpha0: f64) -> bool {
        self.level_step_begin(level, dt);
        phase_probe::sample("begin", level, &self.levels[level].state);
        let n = self.levels[level].state.timestepping.stages().len();
        for ii in 0..n {
            if self.level_stage(level, ii, dt, alpha0) {
                return true;
            }
            phase_probe::sample(phase_probe::STAGE[ii], level, &self.levels[level].state);
        }
        self.end_stage_motion(level);
        self.level_step_tail(level, dt, alpha0)
    }

    /// the palindromic coupled step for a slip-enabled draining body:
    ///   D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2),
    /// where D is the material drain, M the implicit magnetic-slip midpoint, and H the ideal-MHD RK
    /// evolution (its stages and tail EMF, without the drain). the drain and slip each advance for a
    /// total duration dt; the magnetic solve never runs inside an RK stage. each M freezes its
    /// predictor from the state entering that half, and the rebuild points restore the primitives and
    /// magnetic/cell state each operator's successor reads. returns true on a step failure (a
    /// nonconverged magnetic solve or a stage retry request); increment 3 treats that as a hard
    /// failure, and the whole composite sits inside the caller's attempt boundary for later restore.
    /// narrow slice: one stationary slip draining body, single level, periodic 3D cartesian host,
    /// adiabatic MHD; unsupported combinations fail loudly before the first half-step.
    pub fn advance_slip_coupled_step(&mut self, level: usize, dt: f64, alpha0: f64) -> bool {
        assert_eq!(level, 0, "the coupled step is a root-step composition");
        assert!(
            self.levels.iter().all(|l| !l.state.has_tracers()),
            "magnetic-slip coupling does not support tracers yet"
        );
        let fi = self.levels.len() - 1;
        let refined = fi > 0;
        let half = 0.5 * dt;
        SLIP_FINE_SUBSTEPS.with(|c| c.set(0));

        // D(dt/2): the material drain on the finest level, then rebuild primitives/ghosts.
        slip_schedule_record("D", half);
        {
            let l = &self.levels[fi];
            l.kernels.penalize(&l.state, half);
        }
        self.slip_rebuild(fi);

        // M(dt/2): the implicit slip midpoint from the post-drain state on the finest level, then
        // rebuild magnetic/cell.
        slip_schedule_record("M", half);
        if !self.levels[fi].kernels.magnetic_slip_step(&self.levels[fi].state, half) {
            return true; // nonconverged solve -> hard failure this increment
        }
        self.slip_rebuild(fi);
        // the covered parent regions become the finest state: the split operators acted on the
        // finest level alone, with their whole support inside it, so no interface flux or edge
        // EMF is owed and the update is a pure transfer.
        if refined {
            self.sync_all_fine_to_coarse();
        }
        if slip_failure_fires(SlipFailPoint::AfterOpening) {
            return true;
        }

        // H(dt): the ideal-MHD step without the drain. on a single grid the RK stages and the tail
        // EMF, bit for bit the single-level schedule; on a refined hierarchy the complete level
        // recursion (stages, fine subcycling, stage-time prolongation, CT EMF accumulation,
        // restriction, flux and EMF reflux, level clocks) with every level tail's drain withheld.
        slip_schedule_record("H", dt);
        if refined {
            self.drain_suppressed = true;
            let failed = self.advance_level(0, dt, alpha0);
            self.drain_suppressed = false;
            if failed {
                return true;
            }
        } else {
            self.level_step_begin(level, dt);
            let n = self.levels[level].state.timestepping.stages().len();
            for ii in 0..n {
                if self.level_stage(level, ii, dt, alpha0) {
                    return true;
                }
            }
            self.level_tail_emf(level, dt);
            self.slip_rebuild(level);
        }

        // M(dt/2): a fresh predictor frozen from the accepted output of H, on the finest level.
        slip_schedule_record("M", half);
        if !self.levels[fi].kernels.magnetic_slip_step(&self.levels[fi].state, half) {
            return true;
        }
        self.slip_rebuild(fi);
        if slip_failure_fires(SlipFailPoint::ClosingSolve) {
            return true;
        }

        // D(dt/2): the closing drain on the finest level.
        slip_schedule_record("D", half);
        {
            let l = &self.levels[fi];
            l.kernels.penalize(&l.state, half);
        }
        self.slip_rebuild(fi);
        if refined {
            self.sync_all_fine_to_coarse();
        }
        false
    }

    /// the ideal-MHD step H(dt) the coupled step applies: the RK stages and the tail EMF (no drain, no
    /// magnetic slip), then the primitive/ghost rebuild its successor reads. exposed for the operator-
    /// split isolation study. returns true on a stage retry request.
    pub fn hydro_map(&mut self, level: usize, dt: f64) -> bool {
        self.level_step_begin(level, dt);
        let n = self.levels[level].state.timestepping.stages().len();
        for ii in 0..n {
            if self.level_stage(level, ii, dt, 0.0) {
                return true;
            }
        }
        self.level_tail_emf(level, dt);
        self.slip_rebuild(level);
        false
    }

    /// the complete production magnetic-slip map M(dt) as the coupled step applies it: the implicit
    /// midpoint solve and commit, then the primitive/ghost rebuild its successor reads. exposed for the
    /// M-map isolation study (per-field convergence and time reversibility). returns true on a
    /// nonconverged solve.
    pub fn magnetic_slip_map(&self, level: usize, dt: f64) -> bool {
        if !self.levels[level].kernels.magnetic_slip_step(&self.levels[level].state, dt) {
            return true;
        }
        self.slip_rebuild(level);
        false
    }

    /// restore the primitives and physical ghost bands an operator's successor reads: c2p recovers the
    /// primitive state from the conserved fields, ghost_fill refills the boundary bands.
    fn slip_rebuild(&self, level: usize) {
        let l = &self.levels[level];
        l.kernels.c2p(&l.state);
        self.fill_physical_ghosts(level);
    }

    /// one material-drain operation D(dt) at `level`: penalize followed by the primitive/ghost
    /// rebuild. exposed for the drain-semigroup pin.
    pub fn drain_and_rebuild(&self, level: usize, dt: f64) {
        self.levels[level].kernels.penalize(&self.levels[level].state, dt);
        self.slip_rebuild(level);
    }

    /// the interior conserved-density field at `level`, as a flat snapshot for state comparisons.
    pub fn density_snapshot(&self, level: usize) -> Vec<f64> {
        let l = &self.levels[level];
        l.state
            .geom
            .interior
            .iter()
            .map(|c| *l.state.fields.cons.den.at(c))
            .collect()
    }

    /// interior flat snapshots of the magnetic and thermodynamic state for the M-map isolation study:
    /// the staggered face field, the cell-centered field, the conserved total energy, and the recovered
    /// pressure. each walks the same interior order, so a per-field convergence ratio is well-defined.
    pub fn slip_state_snapshots(&self, level: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let l = &self.levels[level];
        let mhd = l.state.fields.mhd.as_ref().expect("mhd fields");
        let cells: Vec<_> = l.state.geom.interior.iter().collect();
        // the staggered field has one component per gridded axis; the cell field one per vector slot.
        let bface = (0..NDIM)
            .flat_map(|d| cells.iter().map(move |c| *mhd.bface[d].at(*c)))
            .collect();
        let bcell = (0..DOF)
            .flat_map(|d| cells.iter().map(move |c| *mhd.bcell[d].at(*c)))
            .collect();
        let nrg_field = l.state.fields.cons.nrg_field().expect("adiabatic energy");
        let nrg = cells.iter().map(|c| *nrg_field.at(*c)).collect();
        let pre_field = l.state.fields.prim.pre.as_ref().expect("pressure field");
        let pre = cells.iter().map(|c| *pre_field.at(*c)).collect();
        (bface, bcell, nrg, pre)
    }

    /// step prologue: snapshot this level's prims (for the finer level's time-interpolated ghost
    /// prolongation) + the rk u_n snapshot. `advance_level` calls begin / stage* / tail in order;
    /// splitting them out lets the decomposed root driver drive the root stages one at a time with
    /// a root halo exchange between stages (rk2-root requires the
    /// corrector to read each neighbor's stage-1 update, exactly like the single-level exchange).
    pub fn level_step_begin(&mut self, level: usize, dt: f64) {
        self.levels[level].state.motion_at_step_entry = self.levels[level].state.motion;
        let has_finer = level + 1 < self.levels.len();
        if has_finer {
            prof("refine_save_prim", || save_prim_old(&self.levels[level]));
        }
        // the finer level's gathered parent stencil holds the previous attempt's root until the
        // driver gathers this one; the cells this tile gives to other tiles' stencils are kept as
        // they enter the attempt
        if let Some(stencil) = self.levels.get(level + 1).and_then(|l| l.prim_stencil.as_ref()) {
            stencil.invalidate();
        }
        if let Some(entry) = self.prim_entry_at(level) {
            let prim = &self.levels[level].state.fields.prim;
            let cells = entry.rho.domain().clone();
            for (src, dst) in PrimStencil::<NDIM, DOF, Mem>::components(prim).into_iter().zip(PrimStencil::<NDIM, DOF, Mem>::components(entry)) {
                copy_field_region(src, dst, &cells);
            }
        }
        self.levels[level].state.dt = dt;
        if self.levels[level].state.continuous_tracers.is_some() {
            let geometry = self.levels[level]
                .state
                .geom
                .block_geometry(self.levels[level].state.physics.metric);
            symbi_sim::tracers::begin_ito_transport_store(
                &mut self.levels[level].state.store,
                &geometry,
            )
            .unwrap_or_else(|detail| panic!("ito transport initialization: {detail}"));
        }
        if self.step_plan(level).needs_step_snapshot() {
            let l = &self.levels[level];
            prof("snapshot", || l.kernels.snapshot(&l.state));
        }
        if self.levels[level].state.has_tracers() {
            symbi_sim::tracers::snapshot_transport_state(&mut self.levels[level].state);
            self.injection_ledger.clear();
            if has_finer {
                self.tracer_interface_ledgers[level].borrow_mut().clear();
            }
        }
    }

    /// one SSP stage `ii` of level `level` -- the body of `advance_level`'s stage loop. `alpha0` is
    /// this level's substep start as a fraction of the parent step (0 on the root). pure extraction.
    /// one stage of `level`, folded whole: the mark and the correction back to back, as a
    /// hierarchy that shares no cut runs them. returns true on a stage retry request.
    pub fn level_stage(&mut self, level: usize, ii: usize, dt: f64, alpha0: f64) -> bool {
        let mut level_stage = OneTileLevelStage { hier: self, level, ii, dt, alpha0, receipt_start: 0 };
        let Ok::<_, std::convert::Infallible>(agreed) = symbi_sim::collective_stage::collective_stage(&mut level_stage);
        agreed.retry
    }

    /// the stage's phases up to the conserved-to-primitive recovery and the troubled-cell mark.
    /// a decomposed level exchanges the marks across its cuts before
    /// `level_stage_from_correction`, so a clean tile learns of trouble against its cut and
    /// both tiles take the same corrected flux on the shared face. the receipt start is the
    /// tracer interface ledger's length as the stage opened, ahead of the transfers this
    /// stage's flux sampling appended, which the correction half's tail applies.
    pub fn level_stage_through_mark(&mut self, level: usize, ii: usize, dt: f64, alpha0: f64) -> StageMark {
        let stage = self.step_plan(level).stage(ii, dt);
        let state = &mut self.levels[level].state;
        let a_n = state.motion_at_step_entry.a;
        bind_stage_motion(state, stage, a_n);
        let receipt_start = (level > 0)
            .then(|| self.tracer_interface_ledgers[level - 1].borrow().len())
            .unwrap_or(0);
        let mut hook = self.stage_hook(level, stage, alpha0);
        let l = &self.levels[level];
        let troubled = symbi_sim::stage::fold_stage_through_mark(&l.state, &l.kernels, stage.args, &mut hook);
        StageMark { troubled, receipt_start }
    }

    /// the stage's correction and every phase after it, `cut_trouble` saying whether a
    /// neighbor's mark reached this level's cut ghosts, then the tracer transport the stage
    /// carries from `receipt_start` on. returns true on a stage retry request.
    pub fn level_stage_from_correction(
        &mut self,
        level: usize,
        ii: usize,
        dt: f64,
        alpha0: f64,
        cut_trouble: bool,
        receipt_start: usize,
    ) -> bool {
        let has_coarser = level > 0;
        let stage = self.step_plan(level).stage(ii, dt);
        let StageArgs { a0, ac, .. } = stage.args;
        let outcome = {
            let mut hook = self.stage_hook(level, stage, alpha0);
            let l = &self.levels[level];
            symbi_sim::stage::fold_stage_from_correction(&l.state, &l.kernels, stage.args, cut_trouble, &mut hook)
        };
        if outcome == symbi_sim::stage::StageOutcome::RetryStep {
            return true;
        }
        {
            let l = &self.levels[level];
            symbi_sim::stage::fold_stage_excision(&[&l.state], &[&l.kernels], &mut symbi_sim::stage::SingleGridStep)
                .unwrap_or_else(|e| panic!("level {level}: {e}"));
        }
        if level == 1 {
            let substep = (alpha0 * RATIO as f64).round() as u8;
            let here = (self.levels[0].state.iteration, substep, ii);
            if self.forced_fine_rejection == Some(here) {
                self.forced_fine_rejection = None;
                return true;
            }
        }
        if let Some((step, at_level, substep, stage)) = self.forced_level_rejection {
            // the level's substeps since the root step began: its clock counts every substep it took
            let root = self.levels[0].state.iteration;
            let taken = self.levels[level].state.iteration.wrapping_sub(root * (RATIO as u64).pow(level as u32));
            if (step, at_level, substep, stage) == (root, level, taken, ii) {
                self.forced_level_rejection = None;
                return true;
            }
        }
        if self.levels[level].state.continuous_tracers.is_some() {
            symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
            let geometry = self.levels[level]
                .state
                .geom
                .block_geometry(self.levels[level].state.physics.metric);
            symbi_sim::tracers::accumulate_ito_transport_stage_store(
                &mut self.levels[level].state.store,
                &geometry,
                ac,
            )
            .unwrap_or_else(|detail| panic!("ito transport accumulation: {detail}"));
        }
        if self.levels[level].state.has_tracers() {
            symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
            let layout = self.tracer_layout(level);
            let geometry = self.levels[level]
                .state
                .geom
                .block_geometry(self.levels[level].state.physics.metric);
            let mut injections = symbi_sim::tracers::boundary_injection_transfers_store(
                &self.levels[level].state,
                &geometry,
                layout,
            );
            injections.extend(symbi_sim::tracers::source_injection_transfers_store(
                &self.levels[level].state,
                &geometry,
                layout,
                a0,
                ac,
            ));
            injections.retain(|transfer| self.tracer_owner_is_active(transfer.destination));
            symbi_sim::tracers::fold_injection_ledger(&mut self.injection_ledger, injections, ac);
            let across_tiles = self.blend_across_tiles;
            prof("tracers", || {
                let coverage = self.levels[level].coverage.clone();
                let advance = if across_tiles {
                    symbi_sim::tracers::advance_stage_mass_transport_tile_masked
                } else {
                    symbi_sim::tracers::advance_stage_mass_transport_store_masked
                };
                advance(&mut self.levels[level].state, &geometry, layout, coverage.as_ref(), a0, ac, ii)
                    .unwrap_or_else(|detail| panic!("tracer transport: {detail}"))
            });
        }
        if has_coarser && self.levels[level].state.has_tracers() {
            if self.blend_across_tiles {
                self.pending_interface = Some((level, receipt_start, ii));
            } else {
                self.apply_interface_receipts(level, receipt_start, ii);
            }
        }
        false
    }

    /// the coarse-fine interface event of `level`'s stage `ii`: the receipts the stage booked from
    /// `receipt_start` on, sampled over the records their source cells own
    fn apply_interface_receipts(&mut self, level: usize, receipt_start: usize, ii: usize) {
        let transfers = {
            let ledger = self.tracer_interface_ledgers[level - 1].borrow();
            ledger[receipt_start..].to_vec()
        };
        let epoch = self.levels[level]
            .state
            .iteration
            .wrapping_mul(64)
            .wrapping_add((level as u64) << 4)
            .wrapping_add(ii as u64);
        self.apply_interface_event(&transfers, epoch)
            .unwrap_or_else(|detail| panic!("tracer interface transport: {detail}"));
    }

    /// mark this hierarchy a tile of a decomposed run, whose level stages leave the tracer blend to
    /// the driver
    pub(crate) fn set_blend_across_tiles(&mut self) {
        self.blend_across_tiles = true;
    }

    /// the boundary and source injection this tile's level stages booked, taken for a merged spawn
    pub(crate) fn take_injection_ledger(&mut self) -> std::collections::BTreeMap<symbi_sim::mass_transport::ContainerId, f64> {
        std::mem::take(&mut self.injection_ledger)
    }

    /// the held boundary injection of `level`'s continuous tracers, taken for a merged spawn
    pub(crate) fn take_continuous_injection(&mut self, level: usize) -> std::collections::BTreeMap<symbi_sim::mass_transport::ContainerId, f64> {
        self.continuous_injection.remove(&level).unwrap_or_default()
    }

    /// the whole domain's extent and the boundary each axis presents to this tile's continuous
    /// tracers, where the tile's own faces include cuts
    pub fn set_continuous_domain(&mut self, bounds: [(f64, f64); NDIM], boundaries: Boundaries<NDIM>) {
        self.continuous_domain = Some((bounds, boundaries));
    }

    /// the cell counts of the whole root lattice the tracer containers address
    pub(crate) fn tracer_root_cells(&self) -> [usize; NDIM] {
        self.tracer_root_global_cells
    }

    /// apply the interface event a decomposed stage of `level` left pending, once the driver's
    /// blend ran; an event another level left (a stage its attempt rejected) waits for that level's
    /// next stage, which replaces it
    pub fn apply_pending_interface(&mut self, level: usize) {
        if let Some((pending, receipt_start, ii)) = self.pending_interface {
            if pending == level {
                self.pending_interface = None;
                self.apply_interface_receipts(level, receipt_start, ii);
            }
        }
    }

    fn step_plan(&self, level: usize) -> StepPlan<'static> {
        StepPlan::new(self.levels[level].state.timestepping.stages(), StageStorage::ReuseStepEntry)
    }

    /// the stages moved the scale factor; the step tail starts from the step-entry value, as on
    /// every other driver
    fn end_stage_motion(&mut self, level: usize) {
        let state = &mut self.levels[level].state;
        state.motion.a = state.motion_at_step_entry.a;
    }

    /// the phase sequence comes from the shared table (symbi-sim::stage); this driver
    /// contributes two structural interleaves through the hook points: flux-register sampling
    /// (on the high-order fluxes, before a fofc splice) and the coarse-fine ghost
    /// re-prolongation. everything the hooks touch is reached by shared reference (the
    /// registers and field writes go through interior mutability), so the fold's borrow of the
    /// level state stays compatible.
    fn stage_hook(&self, level: usize, stage: PlannedStage, alpha0: f64) -> impl FnMut(HookPoint) + '_ {
        let has_coarser = level > 0;
        let StageArgs { dt, ac, stage: ii, exit_fraction, .. } = stage.args;
        let weight = stage.flux_weight;
        let this = self;
        let l = &this.levels[level];
        move |hp: HookPoint| match hp {
            HookPoint::AfterFlux => {
                prof("refine_flux_reg", || {
                    // when the run declares a stationary target, that same accumulation runs a
                    // second time on that target's flux with the weight negated, so the register
                    // holds the coarse-fine mismatch of `F(Q) - F(qt)` rather than of `F(Q)`. a
                    // state sitting on the target then accumulates zero, while the two grids'
                    // reconstructions of the target itself — which differ, and which the plain
                    // register would apply to the coarse cells as a force — cancel.
                    if this.has_flux_register(level) {
                        let reg = &this.flux_registers[level];
                        if uniform_cartesian(&l.state) {
                            if ii == 0 {
                                reg.zero_uniform();
                            }
                            for dd in 0..NDIM {
                                reg.accumulate_coarse_uniform(
                                    &l.state.fields.flux,
                                    &l.state.geom.dx,
                                    dd,
                                    weight * dt,
                                );
                                if let Some(m) = l.state.fields.mhd.as_ref() {
                                    if DOF > NDIM {
                                        reg.accumulate_coarse_uniform_oop(&m.bflux, &l.state.geom.dx, dd, weight * dt);
                                    }
                                }
                                if let Some(feq) = l.flux_eq.as_ref() {
                                    reg.accumulate_coarse_uniform(
                                        feq,
                                        &l.state.geom.dx,
                                        dd,
                                        -weight * dt,
                                    );
                                }
                            }
                        } else {
                            if ii == 0 {
                                reg.zero();
                            }
                            let geo = l.state.geom.block_geometry(l.state.physics.metric);
                            for dd in 0..NDIM {
                                reg.accumulate_coarse(
                                    &l.state.fields.flux,
                                    &geo,
                                    dd,
                                    weight * dt,
                                );
                                if let Some(feq) = l.flux_eq.as_ref() {
                                    reg.accumulate_coarse(feq, &geo, dd, -weight * dt);
                                }
                            }
                        }
                    }
                    if has_coarser {
                        let reg = &this.flux_registers[level - 1];
                        if uniform_cartesian(&l.state) {
                            for dd in 0..NDIM {
                                reg.accumulate_fine_uniform(
                                    &l.state.fields.flux,
                                    &l.state.geom.dx,
                                    dd,
                                    weight * dt,
                                );
                                if let Some(m) = l.state.fields.mhd.as_ref() {
                                    if DOF > NDIM {
                                        reg.accumulate_fine_uniform_oop(&m.bflux, &l.state.geom.dx, dd, weight * dt);
                                    }
                                }
                                if let Some(feq) = l.flux_eq.as_ref() {
                                    reg.accumulate_fine_uniform(
                                        feq,
                                        &l.state.geom.dx,
                                        dd,
                                        -weight * dt,
                                    );
                                }
                            }
                        } else {
                            let geo = l.state.geom.block_geometry(l.state.physics.metric);
                            for dd in 0..NDIM {
                                reg.accumulate_fine(
                                    &l.state.fields.flux,
                                    &geo,
                                    dd,
                                    weight * dt,
                                    RATIO,
                                );
                                if let Some(feq) = l.flux_eq.as_ref() {
                                    reg.accumulate_fine(feq, &geo, dd, -weight * dt, RATIO);
                                }
                            }
                        }
                        if l.state.has_tracers() {
                            symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
                            let geometry = l.state.geom.block_geometry(l.state.physics.metric);
                            let transfers = interface_mass_transfers(
                                &this.tracer_interfaces[level - 1],
                                &l.state.fields.flux,
                                &geometry,
                                weight * dt,
                            );
                            this.tracer_interface_ledgers[level - 1]
                                .borrow_mut()
                                .extend(transfers);
                        }
                    }
                });
            }
            HookPoint::BeforeC2p => {
                // only the covered shell next to a coarse-fine boundary participates in the
                // composite update: it supplies stage-time prolongation data and the coarse face
                // flux sampled by the register. the deep covered core is replaced by restriction
                // after the fine subcycle, so evolving it is both unnecessary and, for a compact
                // source resolved only on the fine grids, mathematically undefined. in particular,
                // a point-sampled softened force can drive the central cell of an under-resolved
                // covered level outside the admissible set before restriction gets a chance to
                // overwrite it.
                //
                // preserve one cell beyond both stencils at the seam. restoring the remainder
                // from this stage's input makes that inactive volume an identity update while
                // leaving every coarse value observable by reconstruction or prolongation alone.
                if let Some(inactive) = l.state.composite_ownership.inactive.as_ref() {
                    restore_cons_region(l.state.stage_input(), &l.state.fields.cons, inactive);
                    // CT fields are part of the state, not diagnostics.  A covered-core identity
                    // update must therefore restore both representations of B as well as U.
                    // `*_old` is the level-step entry field; after every earlier stage the same
                    // core was restored to it, so it is also this stage's core input.
                    if let (Some(mhd), Some(bcell_old)) =
                        (l.state.fields.mhd.as_ref(), l.bcell_old.as_ref())
                    {
                        for comp in 0..DOF {
                            copy_field_region(&bcell_old[comp], &mhd.bcell[comp], inactive);
                        }
                    }
                }
                // the core's staggered faces, restored on every tile holding a copy of them:
                // a tile without a core cell still holds the face on a cut bounding the
                // neighbor's core
                if let (Some(mhd), Some(bface_old)) =
                    (l.state.fields.mhd.as_ref(), l.bface_old.as_ref())
                {
                    for dir in 0..NDIM {
                        if let Some(face_core) = l.state.composite_ownership.inactive_faces[dir].as_ref() {
                            copy_field_region(&bface_old[dir], &mhd.bface[dir], face_core);
                        }
                    }
                }
                // the ssp recombination leaves `a0*u_n + ac*(qt - dt R) = qt - ac dt R` when the
                // stage input is the target, so adding `ac dt R` back returns the target exactly.
                // the weights are the stage's own, so this holds at every stage of every scheme.
                if let Some(res) = l.residual_eq.as_ref() {
                    prof("refine_equilibrium", || {
                        equilibrium_accumulate(
                            res,
                            &l.state.fields.cons,
                            &l.state.geom.interior,
                            ac * dt,
                        );
                    });
                }
            }
            HookPoint::BeforeGhostFill => {
                // c2p over the full allocated domain recomputed the coarse-fine
                // prim ghosts from stale cons; re-prolong them at the time of
                // the state entering the next stage before the physical fill
                // reads corners.
                if has_coarser {
                    this.prolong_cf(level, alpha0 + exit_fraction / RATIO as f64);
                }
            }
            HookPoint::AfterGhostFill => {
                if has_coarser {
                    symbi_substrate::regimes::mhd_substrate::wrap_periodic_corner_ghosts(&l.state);
                }
            }
        }
    }


    /// step epilogue: the tail ahead of the finer subcycle, the recursive subcycle of the finer
    /// level with its restriction and reflux into this one, and the tail after it.
    pub fn level_step_tail(&mut self, level: usize, dt: f64, alpha0: f64) -> bool {
        self.level_tail_pre(level, dt);
        if level + 1 < self.levels.len() {
            if self.level_subcycle(level, dt) {
                return true;
            }
            self.level_restrict_reflux(level, alpha0);
            phase_probe::sample("restrict", level, &self.levels[level].state);
        }
        self.level_tail_post(level, dt);
        false
    }

    /// the number of levels of the run this hierarchy belongs to: its own, or the whole run's
    /// when it is one tile of a decomposed run.
    pub fn run_levels(&self) -> usize {
        self.run_levels.unwrap_or(self.levels.len())
    }

    /// mark this tile as one of a decomposed run of `levels` levels.
    pub fn set_run_levels(&mut self, levels: usize) {
        assert!(levels >= self.levels.len(), "a tile holds {} levels of a {levels}-level run", self.levels.len());
        self.run_levels = Some(levels);
    }

    /// the step tail ahead of the finer subcycle: boundary tracer injection, emf bookkeeping, the
    /// post-step (viscous transport on the run's finest level), excision, the horizon ledger and
    /// the surface stack on the run's finest level, rigid walls on every level, and the Ito
    /// coefficients of the continuous tracers.
    /// book a root step's diagnostic-shell flux onto the horizon body of every level: each level
    /// carries its own copy of the run's bodies, and the checkpoint publishes the finest level's
    pub fn book_horizon_on_every_level(&mut self, partial: &symbi_sim::driver::HorizonPartial, dt: f64) {
        let (mdot, edot) = partial.rates();
        for level in self.levels.iter_mut() {
            if let Some((index, _)) = horizon_request(&level.state) {
                book_horizon_receipt(&mut level.state, index, mdot, edot, dt);
            }
        }
    }

    pub fn level_tail_pre(&mut self, level: usize, dt: f64) {
        let has_finer = level + 1 < self.run_levels();
        if self.levels[level].state.continuous_tracers.is_some() {
            self.hold_continuous_injection(level);
        } else if self.levels[level].state.has_tracers() {
            let ledger = std::mem::take(&mut self.injection_ledger);
            let layout = self.tracer_layout(level);
            let geometry = self.levels[level]
                .state
                .geom
                .block_geometry(self.levels[level].state.physics.metric);
            symbi_sim::tracers::spawn_boundary_injection_store(
                &mut self.levels[level].state.store,
                &geometry,
                layout,
                ledger,
            )
            .unwrap_or_else(|detail| panic!("tracer boundary injection: {detail}"));
            self.sync_tracer_spawn_state(level);
        }
        self.level_tail_emf(level, dt);
        // the IBM surface physics on the finest level, once per its substep,
        // after the full RK combination (receipt == removal) and ahead of the
        // parent's restriction (so the coarse covered cells sync to the
        // drained state — restriction consistency).
        // per-step operator order matches the uni-grid driver exactly:
        // viscous -> excise -> horizon ledger -> penalize. transport first, then the
        // causally-disconnected fill, then the shell-flux booking (the flux fields still hold the
        // last stage's flux), then the IBM surface physics whose receipt must equal the removal.
        // the post-step recipe on this level: the viscous transport on the finest levels
        // alone, excision on every level
        {
            let l = &self.levels[level];
            symbi_sim::stage::fold_post_step(
                &[&l.state],
                &[&l.kernels],
                dt,
                &mut symbi_sim::stage::SingleGridStep,
                |op| match op {
                    symbi_sim::stage::StepOp::Viscous => !has_finer,
                    symbi_sim::stage::StepOp::Excise => false,
                },
            )
            .unwrap_or_else(|e| panic!("level {level}: {e}"));
        }
        // excise runs on every level: the excised (causally-disconnected) region is owned by
        // whichever level contains it, and the refinement request gate keeps every finer patch clear
        // of it, so a refined root still owns — and still excises — its singular core. gating this
        // on `!has_finer` silently skipped excision wherever the excised region sat under a refined
        // level (the root of an off-core refined run), leaving the core evolving. ordered after
        // viscous (bit-identical on the finest, where both run); a no-op at excision_radius = 0, so
        // unexcised and uni-grid runs are unchanged. the excised fill survives the finer subcycle +
        // restriction below because the excised region stays outside every covered (finer-patch)
        // region.
        self.level_tail_excise(level);
        // the horizon ledger is the root's: the root books its diagnostic-shell flux once per
        // accepted root step, the refinement request gate keeping every finer patch clear of the
        // shell and its stencil band, so the root's faces there are the flux the scheme applied
        if level == 0 {
            if let Some((_, diagnostic_radius)) = horizon_request(&self.levels[0].state) {
                let partial = horizon_partial_of(&self.levels[0].kernels, &self.levels[0].state, diagnostic_radius);
                self.book_horizon_on_every_level(&partial, dt);
            }
        }
        // rigid surfaces act on every level: a wall may cross a coarse-fine boundary, and its
        // uncovered segment belongs to the coarse level. covered coarse writes are replaced by
        // restriction after the fine subcycle. accretion remains finest-only because coarse
        // proxies have their sink capability removed.
        let l = &self.levels[level];
        let has_rigid = l
            .state
            .immersed
            .as_ref()
            .is_some_and(|immersed| immersed.bodies.rigid_count() > 0);
        if l.state.has_bodies() && (!has_finer || has_rigid) && !self.drain_suppressed {
            let accretion_density = if l.state.has_tracers() {
                symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
                Some(symbi_sim::tracers::snapshot_accretion_density(&l.state))
            } else {
                None
            };
            prof("penalize", || l.kernels.penalize(&l.state, dt));
            // a surface stack rescales the conserved state after the last stage's recovery, so
            // the stored primitives are recovered again from the penalized state: the next step's
            // reconstruction and a checkpoint at the step boundary read the drained gas.
            if l.state.immersed.as_ref().is_some_and(|im| im.bodies.penalizes()) {
                prof("c2p", || l.kernels.c2p(&l.state));
                prof("ghost_fill", || self.fill_physical_ghosts(level));
            }
            if symbi_sim::state::positivity_trace_enabled() {
                symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
                l.state.positivity_trace(&format!("level={level} phase=penalize"));
            }
            if let Some(density_before) = accretion_density.as_deref() {
                symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
                let layout = self.tracer_layout(level);
                let geometry = self.levels[level]
                    .state
                    .geom
                    .block_geometry(self.levels[level].state.physics.metric);
                let crossing_time = self.levels[level].state.time + dt;
                symbi_sim::tracers::advance_accretion_transport_store(
                    &mut self.levels[level].state.store,
                    &geometry,
                    layout,
                    density_before,
                    crossing_time,
                )
                .unwrap_or_else(|detail| panic!("tracer accretion transport: {detail}"));
                if self.levels[level].state.continuous_tracers.is_some() {
                    self.continuous_accretion.insert(level, density_before.to_vec());
                }
            }
        }
        if self.levels[level].state.continuous_tracers.is_some() {
            self.prepare_level_ito_coefficients(level);
        }
    }

    /// the step tail after the finer subcycle and its restriction: continuous tracer transport,
    /// the per-level censuses and the level clock.
    pub fn level_tail_post(&mut self, level: usize, dt: f64) {
        if self.levels[level].state.continuous_tracers.is_some() {
            self.advance_level_continuous_tracers(level, dt);
            self.spawn_level_continuous_injection(level);
        }
        self.finish_level_tail_post(level, dt);
    }

    /// hold the boundary injection the level's stages booked until its continuous tracers have
    /// advanced, so the injected tracers enter at the step's end
    pub(crate) fn hold_continuous_injection(&mut self, level: usize) {
        let ledger = std::mem::take(&mut self.injection_ledger);
        self.continuous_injection.insert(level, ledger);
    }

    /// the step tail after the continuous tracers advanced and spawned: their crossing into the
    /// sinks, the per-level censuses and the level clock
    pub(crate) fn finish_level_tail_post(&mut self, level: usize, dt: f64) {
        if self.levels[level].state.continuous_tracers.is_some() {
            if let Some(density_before) = self.continuous_accretion.remove(&level) {
                let layout = self.tracer_layout(level);
                let geometry = self.levels[level]
                    .state
                    .geom
                    .block_geometry(self.levels[level].state.physics.metric);
                let crossing_time = self.levels[level].state.time + dt;
                symbi_sim::tracers::advance_continuous_accretion_transport_store(
                    &mut self.levels[level].state.store,
                    &geometry,
                    layout,
                    &density_before,
                    crossing_time,
                )
                .unwrap_or_else(|detail| panic!("continuous tracer accretion transport: {detail}"));
            }
        }
        // the level's rows carry the clock of the state they hold, the end of this substep; the
        // root's own clock advances at the root step's tail, by the same sum
        let end = advance_clock(self.levels[level].state.time, 0, dt).0;
        self.level_clock(level, dt);
        self.sample_per_level_censuses(level, end);
        if level + 1 == self.run_levels() {
            phase_probe::sample("tail", level, &self.levels[level].state);
        }
    }

    /// whether the run registers a census sampled at every level's own steps
    pub fn has_per_level_census(&self) -> bool {
        self.levels[0]
            .state
            .store
            .censuses
            .iter()
            .any(|r| r.evaluator.spec().cadence() == symbi_sim::census::Cadence::PerLevelStep)
    }

    /// the cells of `level` a census leaves out as nonphysical beyond its covered cells: its
    /// excised core, from the level's own kernel set
    pub(super) fn census_nonphysical(&self, level: usize) -> symbi_substrate::census_sample::NonphysicalCells {
        symbi_substrate::census_sample::NonphysicalCells { excision_radius: self.levels[level].kernels.excision_radius() }
    }

    /// record a per-level census sample from this level's own accepted subcycle step, stamped
    /// `time`, the end of that substep.
    ///
    /// levels are time-aligned only at root-step boundaries, so this row is this level's alone: it
    /// covers this level's leaf cells at this level's clock, and carries the level index so a
    /// consumer can tell it from a root row or from another level's. summing rows across levels is
    /// therefore left to the consumer.
    ///
    /// the registrations live on the root, which owns the history; a finer level defers to it. a
    /// tile of a decomposed run holds part of the level, so its driver merges every tile's
    /// partials once the level's tails have run ([`tiles_level_census`]).
    fn sample_per_level_censuses(&mut self, level: usize, time: f64) {
        if self.levels[0].state.store.censuses.is_empty() || self.run_levels.is_some() {
            return;
        }
        let partial = symbi_substrate::census_sample::level_partials_exact(
            &self.levels[level].state,
            &self.levels[0].state.store.censuses,
            level,
            Some(symbi_sim::census::Cadence::PerLevelStep),
            self.levels[level]
                .state
                .composite_ownership
                .coverage
                .as_ref(),
            self.census_nonphysical(level),
            time,
        );
        self.levels[0].state.store.record_census(time, level, &partial);
    }

    /// derive one level's accepted-step coefficients before its finer level
    /// subcycles so fine coarse/fine ghosts can sample the parent field.
    pub(crate) fn prepare_level_ito_coefficients(&mut self, level: usize) {
        let geometry = self.levels[level]
            .state
            .geom
            .block_geometry(self.levels[level].state.physics.metric);
        symbi_sim::tracers::materialize_ito_coefficients_store(
            &mut self.levels[level].state.store,
            &geometry,
        )
        .unwrap_or_else(|detail| panic!("ito coefficient materialization: {detail}"));
        symbi_sim::tracers::fill_ito_coefficient_boundaries_host(
            self.levels[level]
                .state
                .ito_coefficients
                .as_ref()
                .expect("ito coefficients were materialized"),
            &self.levels[level].state.geom,
            self.levels[level].state.boundaries,
        )
        .unwrap_or_else(|detail| panic!("ito coefficient boundaries: {detail}"));
        if level > 0 {
            self.prolong_ito_cf(level);
        }
    }

    /// prolong accepted parent coefficients into a fine level's coarse/fine
    /// ghost slabs. the coefficients are fixed over the enclosing parent step.
    fn prolong_ito_cf(&self, level: usize) {
        let parent = &self.levels[level - 1];
        let fine = &self.levels[level];
        assert!(
            fine.prim_stencil.is_none(),
            "level {level}: the ito coefficients prolong from the root halo, which a patch face on a cut reaches past"
        );
        let parent_coefficients = parent
            .state
            .ito_coefficients
            .as_ref()
            .expect("the parent coefficients precede fine subcycling");
        let fine_coefficients = fine
            .state
            .ito_coefficients
            .as_ref()
            .expect("fine coefficients were materialized");
        let zero = Field::<f64, NDIM, Mem>::zeros(&parent.state.geom.allocated)
            .expect("ito coefficient prolongation scratch allocation failed");
        for slab in cf_ghost_slabs(
            &fine.state.geom.allocated,
            &fine.state.geom.interior,
            &fine.state.boundaries,
        )
        .iter()
        .filter_map(|slab| {
            clip_to_prolongable(slab, &parent.state.geom.allocated, self.prolong_order)
        }) {
            for dd in 0..NDIM {
                prolong_field(
                    &parent_coefficients.drift[dd],
                    &zero,
                    &fine_coefficients.drift[dd],
                    &slab,
                    self.prolong_order,
                    0.0,
                );
                prolong_field(
                    &parent_coefficients.variance[dd],
                    &zero,
                    &fine_coefficients.variance[dd],
                    &slab,
                    self.prolong_order,
                    0.0,
                );
                prolong_field(
                    &parent_coefficients.third[dd],
                    &zero,
                    &fine_coefficients.third[dd],
                    &slab,
                    self.prolong_order,
                    0.0,
                );
            }
        }
    }

    /// advance particles owned by one level over exactly that level's accepted
    /// interval. hierarchy ownership remains frozen until the root step ends.
    /// the level's held boundary injection as continuous tracers placed on the moved mesh, then
    /// the spawn bookkeeping (next id, remainder) carried to every level's population
    fn spawn_level_continuous_injection(&mut self, level: usize) {
        let ledger = self.continuous_injection.remove(&level).unwrap_or_default();
        let layout = self.tracer_layout(level);
        let geometry = self.levels[level]
            .state
            .geom
            .block_geometry(self.levels[level].state.physics.metric);
        symbi_sim::tracers::spawn_continuous_boundary_injection_store(
            &mut self.levels[level].state.store,
            &geometry,
            layout,
            ledger,
        )
        .unwrap_or_else(|detail| panic!("continuous tracer boundary injection: {detail}"));
        let source = self.levels[level]
            .state
            .continuous_tracers
            .as_ref()
            .expect("continuous tracers remain attached through the level step");
        let (next_id, injection_remainder) = (source.next_id, source.injection_remainder);
        for data in &mut self.levels {
            if let Some(tracers) = data.state.continuous_tracers.as_mut() {
                tracers.next_id = next_id;
                tracers.injection_remainder = injection_remainder;
            }
        }
    }

    pub(crate) fn advance_level_continuous_tracers(&mut self, level: usize, dt: f64) {
        let mut tracers = self.levels[level]
            .state
            .continuous_tracers
            .take()
            .expect("continuous tracers remain attached through the level step");
        let (scale_start, scale_end, offset_start, offset_end) =
            symbi_sim::tracers::continuous_tracer_mesh_step(&self.levels[level].state.store, dt);
        symbi_sim::tracers::advance_continuous_tracers(
            &mut tracers,
            self.levels[level]
                .state
                .ito_coefficients
                .as_ref()
                .expect("ito coefficients were materialized"),
            &self.levels[level].state.geom,
            scale_start,
            scale_end,
            offset_start,
            offset_end,
            dt,
        )
        .unwrap_or_else(|detail| panic!("ito tracer advancement: {detail}"));
        let (bounds, boundaries) = self.continuous_domain.unwrap_or_else(|| {
            (symbi_sim::tracers::partition_physical_bounds(&self.levels[0].state.geom), self.levels[0].state.boundaries)
        });
        let root_bounds = symbi_sim::tracers::map_continuous_tracer_bounds(bounds, scale_end, offset_end);
        symbi_sim::tracers::apply_continuous_boundaries_host(&mut tracers, root_bounds, boundaries)
        .unwrap_or_else(|detail| panic!("ito tracer boundaries: {detail}"));
        self.levels[level].state.continuous_tracers = Some(tracers);
    }

    /// emf register bookkeeping (mhd) after the stage loop: the efield buffers hold the effective
    /// per-step EMF (post_godunov wrote the rk2 time-average in place before the single curl; euler
    /// keeps the raw stage EMF) -- sample it into the coarse-side register (a finer level exists)
    /// and the fine-side register (a coarser level exists). a no-op for hydro. a pure extraction
    /// from level_step_tail so the decomposed driver can interpose a fine-level halo exchange
    /// between the root stages and the (driver-controlled) fine subcycle.
    /// the excise pass for one level, as a pure extraction from `level_step_tail` — the same reason
    /// `level_tail_emf` is extracted: the decomposed driver builds the step itself and runs this
    /// piece of the tail on its own, apart from the finest-level pieces (viscous, horizon ledger,
    /// penalize) that belong to the finest level alone.
    ///
    /// it runs on every level: the excised region is owned by whichever level contains it, and the
    /// refinement request gate keeps every finer patch clear of it, so a refined root still owns
    /// and still excises its singular core. a decomposed driver that omitted this would evolve
    /// un-excised gas inside the horizon forever — silent, since the interior is causally
    /// disconnected and reports nothing.
    ///
    /// the halo survives it: the fill writes cells inside the excised surface, and the refinement
    /// gate keeps every fine patch off that surface, so the prolongation that follows reads
    /// live cells only.
    pub fn level_tail_excise(&self, level: usize) {
        let l = &self.levels[level];
        symbi_sim::stage::fold_post_step(
            &[&l.state],
            &[&l.kernels],
            0.0,
            &mut symbi_sim::stage::SingleGridStep,
            |op| op == symbi_sim::stage::StepOp::Excise,
        )
        .unwrap_or_else(|e| panic!("level {level}: {e}"));
    }

    pub fn level_tail_emf(&self, level: usize, dt: f64) {
        let has_coarser = level > 0;
        let is_mhd = self.levels[level].state.fields.mhd.is_some();
        // the register of this level's interface with a finer one, held here or beside a
        // neighbor's patch: zeroed and sampled once per level step
        if let Some(Some(reg)) = self.emf_registers.get(level) {
            prof("refine_emf", || {
                reg.zero();
                let l = &self.levels[level];
                reg.accumulate_coarse(&l.state.fields.mhd.as_ref().unwrap().efield, dt);
            });
        }
        if has_coarser && is_mhd {
            prof("refine_emf", || {
                let reg = self.emf_registers[level - 1]
                    .as_ref()
                    .expect("mhd pair carries an emf register");
                let l = &self.levels[level];
                reg.accumulate_fine(&l.state.fields.mhd.as_ref().unwrap().efield, dt);
            });
        }
    }

    /// the monolithic finer-level subcycle: ratio substeps of level `level+1`, each prolonged from
    /// this level's time-interpolated prims. the decomposed driver replicates this loop but drives
    /// each fine substep's stages with a fine-level halo exchange between them (the fine patch may
    /// span a tile cut), so this method is the single-tile reference. pure extraction.
    fn level_subcycle(&mut self, level: usize, dt: f64) -> bool {
        let fine_dt = dt / RATIO as f64;
        let child_is_finest = level + 2 == self.levels.len();
        for sub in 0..RATIO {
            let alpha = sub as f64 / RATIO as f64;
            self.prolong_cf(level + 1, alpha);
            let f = &self.levels[level + 1];
            prof("ghost_fill", || self.fill_physical_ghosts(level + 1));
            phase_probe::sample("prolong", level + 1, &f.state);
            if self.advance_level(level + 1, fine_dt, alpha) {
                return true;
            }
            if child_is_finest {
                let ordinal = SLIP_FINE_SUBSTEPS.with(|c| {
                    c.set(c.get() + 1);
                    c.get()
                });
                if slip_failure_fires(SlipFailPoint::FineSubstep(ordinal)) {
                    return true;
                }
            }
        }
        false
    }

    /// withhold (or restore) the drain in every level tail: a slip palindrome's H runs without it
    pub(crate) fn set_drain_suppressed(&mut self, on: bool) {
        self.drain_suppressed = on;
    }

    /// whether the finest level carries a magnetic-slip body. the finest level is the sole owner
    /// of every sink coupling on a refined hierarchy (coarser levels hold gravity-only proxies), so
    /// the coupled-step decision reads the owner; on a single grid the finest is the root.
    pub fn finest_has_magnetic_slip(&self) -> bool {
        let fi = self.levels.len() - 1;
        self.levels[fi].kernels.has_magnetic_slip(&self.levels[fi].state)
    }

    /// the transfer-only synchronization of `level + 1` into `level`: the covered coarse cells
    /// become the conservative restriction of their fine children, the covered coarse faces the
    /// area-weighted average of the coincident fine faces (interface faces included), the cell
    /// field over the coverage and its one-cell shell the interpolation of those faces, then the
    /// coarse primitives and ghosts are rebuilt. no flux or EMF reflux is applied and no register is
    /// touched: this is the redundancy update after a split operator that acted on the finest level
    /// alone with its whole support inside the finest patch, where the coarse-fine interface saw
    /// no flux and no edge EMF. the restricted energy carries the fine magnetic energy already, and
    /// the face-to-cell interpolation leaves it alone.
    pub fn sync_fine_to_coarse(&self, level: usize) {
        let (lo, hi) = self.levels.split_at(level + 1);
        let coarse = &lo[level];
        let fine = &hi[0];
        let cov = coarse.coverage.as_ref().expect("a level with a finer child carries its coverage");
        restrict_cons(&fine.state.fields.cons, &coarse.state.fields.cons, cov);
        if let (Some(cmhd), Some(fmhd)) = (coarse.state.fields.mhd.as_ref(), fine.state.fields.mhd.as_ref()) {
            for aa in 0..DOF {
                restrict_cell_field(&fmhd.bcell[aa], &cmhd.bcell[aa], cov);
            }
            self.restrict_faces_into(level);
            let shell = shell_around(cov, &coarse.state.geom.interior);
            bcell_from_bface_region(cmhd, coarse.state.fields.cons.nrg_field(), &shell);
        }
        coarse.kernels.c2p(&coarse.state);
        self.fill_physical_ghosts(level);
    }

    /// synchronize every covered parent region from the finest level down to the root.
    pub fn sync_all_fine_to_coarse(&self) {
        for level in (0..self.levels.len().saturating_sub(1)).rev() {
            self.sync_fine_to_coarse(level);
        }
    }

    /// restrict the finer level into this level's coverage + apply the flux/emf reflux + re-derive
    /// prim (and, if this level has a coarser parent, re-prolong its coarse-fine ghosts). runs after
    /// the finer-level subcycle. the flux/emf registers are tile-local (a coarse cell + the fine
    /// cells at its face are co-located), so the decomposed driver calls this per tile unchanged.
    /// a pure extraction.
    /// the restriction of level `level + 1` into level `level`, its reflux and the recovery of
    /// level `level`'s primitives
    pub fn level_restrict_cells(&mut self, level: usize) {
        let has_finer = level + 1 < self.levels.len();
        let is_mhd = self.levels[level].state.fields.mhd.is_some();
        if has_finer {
        prof("refine_restrict", || {
            let (lo, hi) = self.levels.split_at(level + 1);
            let coarse = &lo[level];
            let fine = &hi[0];
            let cov = coarse.coverage.as_ref().unwrap();
            restrict_cons(&fine.state.fields.cons, &coarse.state.fields.cons, cov);
            // mhd: restrict the staggered B (interface faces included),
            // reflux the outside faces from the edge-EMF mismatch, then
            // re-derive cell B + the magnetic-energy correction over the
            // coverage plus the one-cell shell whose faces just changed.
            if is_mhd {
                let cmhd = coarse.state.fields.mhd.as_ref().unwrap();
                let fmhd = fine.state.fields.mhd.as_ref().unwrap();
                for aa in 0..DOF {
                    restrict_cell_field(&fmhd.bcell[aa], &cmhd.bcell[aa], cov);
                }
                self.restrict_faces_into(level);
                let inv_dx: [f64; NDIM] = std::array::from_fn(|ax| 1.0 / coarse.state.geom.dx[ax]);
                let register = self.emf_registers[level].as_ref().unwrap();
                match self.face_metric(level) {
                    Some(metric) => register.apply_densitized(&cmhd.bface, &inv_dx, metric),
                    None => register.apply(&cmhd.bface, &inv_dx),
                }
                let shell = shell_around(cov, &coarse.state.geom.interior);
                bcell_from_bface_region(cmhd, coarse.state.fields.cons.nrg_field(), &shell);
            }
        });
        }
        if self.has_flux_register(level) {
        prof("refine_reflux_apply", || {
            let l = &self.levels[level];
            if uniform_cartesian(&l.state) {
                self.flux_registers[level].apply_uniform(&l.state.fields.cons, &l.state.geom.dx);
                if let Some(m) = l.state.fields.mhd.as_ref() {
                    if DOF > NDIM {
                        self.flux_registers[level].apply_uniform_oop(&m.bcell, &l.state.geom.dx);
                    }
                }
            } else {
                let geo = l.state.geom.block_geometry(l.state.physics.metric);
                self.flux_registers[level].apply(&l.state.fields.cons, &geo);
            }
        });
        }
        let l = &self.levels[level];
        prof("c2p", || l.kernels.c2p(&l.state));
    }

    /// the restriction of level `level + 1` into level `level` with its reflux, the seam bands
    /// rewritten, and level `level`'s coarse-fine ghosts and physical fill. a tile holding a seam
    /// band without its uncovered cell leaves it to the driver, which carries the near side's
    /// chains across the cut
    pub fn level_restrict_reflux(&mut self, level: usize, alpha0: f64) {
        self.level_restrict_cells(level);
        if self.rewrites_bands(level) {
            for axis in 0..NDIM {
                for high in [false, true] {
                    if let Some(seam) = self.band_seam(level, axis, high).filter(|s| s.side == BandSide::Near) {
                        self.rewrite_band_seam(level, &seam);
                    }
                }
            }
        }
        self.level_restrict_finish(level, alpha0);
    }

    /// level `level`'s coarse-fine ghosts from its parent at the end of its substep and its
    /// physical fill, after the restriction into it
    pub fn level_restrict_finish(&mut self, level: usize, alpha0: f64) {
        if level > 0 {
            self.prolong_cf(level, alpha0 + 1.0 / RATIO as f64);
        }
        prof("ghost_fill", || self.fill_physical_ghosts(level));
    }

    /// whether level `level` rewrites the seam bands of its finer level after the restriction:
    /// a balanced transfer without a declared target. SYMBI_WB_BAND=0 withholds the band rewrite
    /// so the seam carries the conservative restriction alone; the identical binary then runs the
    /// counterfactual arm of the seam admissibility census, attributing decode abstentions
    /// between the band's anchor rewrite and the turbulent density contrast.
    pub fn rewrites_bands(&self, level: usize) -> bool {
        level + 1 < self.levels.len()
            && self.levels[level].cons_eq.is_none()
            && self.cf_transfer_balanced(level + 1)
            && wb_band_enabled()
    }

    /// level `ll`'s face metric on a curved spacetime, built on first use from the level's metric
    /// at every face center of its staggered lattice; `None` on a flat spacetime or a level
    /// without staggered faces
    pub fn face_metric(&self, ll: usize) -> Option<&FaceMetric<NDIM, Mem>> {
        let level = &self.levels[ll];
        level
            .face_metric
            .get_or_init(|| {
                let mhd = level.state.fields.mhd.as_ref()?;
                let domains: [Domain<NDIM>; NDIM] = std::array::from_fn(|d| mhd.bface[d].domain().clone());
                curved_face_metric(&level.state, &domains)
            })
            .as_ref()
    }

    /// the face metric over the faces of level `level`'s gathered parent stencil, from the parent
    /// level's geometry; `None` without a stencil or on a flat spacetime
    fn stencil_face_metric(&self, level: usize) -> Option<&FaceMetric<NDIM, Mem>> {
        let stencil = self.levels[level].face_stencil.as_ref()?;
        stencil
            .metric
            .get_or_init(|| {
                let domains: [Domain<NDIM>; NDIM] = std::array::from_fn(|d| stencil.old[d].domain().clone());
                curved_face_metric(&self.levels[level - 1].state, &domains)
            })
            .as_ref()
    }

    /// level `level + 1`'s staggered faces restricted into the faces of level `level` it covers:
    /// the densitized flux on a curved spacetime, the face field itself on a flat one
    pub(super) fn restrict_faces_into(&self, level: usize) {
        let coarse = &self.levels[level];
        let fine = &self.levels[level + 1];
        let cov = coarse.coverage.as_ref().unwrap();
        let (cmhd, fmhd) = (coarse.state.fields.mhd.as_ref().unwrap(), fine.state.fields.mhd.as_ref().unwrap());
        match (self.face_metric(level), self.face_metric(level + 1)) {
            (Some(cm), Some(fm)) => restrict_bface_densitized(&fmhd.bface, fm, &cmhd.bface, cm, cov),
            _ => restrict_bface(&fmhd.bface, &cmhd.bface, cov),
        }
    }

    /// the band of the seam on `axis` (low or `high` side) of level `level + 1`'s whole patch
    /// that this tile holds cells of on level `level`
    pub fn band_seam(&self, level: usize, axis: usize, high: bool) -> Option<BandSeam<NDIM>> {
        let coarse = &self.levels[level];
        let fine = &self.levels[level + 1];
        let coverage = coarse.coverage.as_ref().unwrap();
        let whole = fine.patch_interior.as_ref().map_or_else(
            || coverage.clone(),
            |p| {
                Domain::new(std::array::from_fn(|a| Space {
                    name: p.spaces[a].name,
                    lo: p.spaces[a].lo.div_euclid(RATIO as isize),
                    hi: p.spaces[a].hi.div_euclid(RATIO as isize),
                }))
            },
        );
        // the uncovered cell's update over one step depends on cells within `reach` per stage;
        // the band holds the cells its own stencils read and two more, each of which removes a
        // limiter-slope hop from the path the conservatively restricted interior's class offset
        // takes to reach it (measured ~10x attenuation per cell on the sealed class column).
        // capped by the decode's unrolled chain.
        let band = (coarse.kernels.reconstruction_reach() as usize + 2).min(symbi_discretize::WB_CF_CHAIN_MAX as usize);
        // on the root, the side beyond the uncovered cell is a decomposition cut when it is a
        // coarse-fine side: the tile across it holds that cell
        let side = if high { coarse.state.boundaries.hi(axis) } else { coarse.state.boundaries.lo(axis) };
        let start_across_cut = level == 0 && side == BoundaryType::CoarseFine;
        band_seam(coverage, &whole, &coarse.state.geom.interior, band, axis, high, start_across_cut)
    }

    /// whether a seam band of level `level + 1` this tile rewrites starts its chains from the
    /// uncovered cell in the tile's halo, across a cut on the patch face
    pub fn band_starts_across_cut(&self, level: usize) -> bool {
        if !self.rewrites_bands(level) {
            return false;
        }
        let interior = &self.levels[level].state.geom.interior;
        (0..NDIM).any(|axis| {
            [false, true].into_iter().any(|high| {
                self.band_seam(level, axis, high).is_some_and(|seam| {
                    let span = &interior.spaces[axis];
                    seam.side == BandSide::Near && (seam.uncovered < span.lo || seam.uncovered >= span.hi)
                })
            })
        })
    }

    /// the balanced restriction of level `level`'s seam bands from level `level + 1`:
    /// the covered coarse cells within the evolution reach of each coarse-fine seam
    /// are rewritten onto the coarse mechanical chain from the uncovered cell beyond
    /// the seam, carrying the fine departure. runs after the conservative restriction
    /// and the coarse c2p, and rebuilds the band's conserved energy, which requires
    /// the gamma-law closure the kernel set reports.
    /// the balanced restriction of one seam band of level `level + 1` this tile holds, on level
    /// `level`: the near side's chains start at the uncovered cell, the far side's resume from the
    /// anchors the driver carried into its halo
    pub fn rewrite_band_seam(&self, level: usize, seam: &BandSeam<NDIM>) {
        let coarse = &self.levels[level];
        let fine = &self.levels[level + 1];
        let gamma = coarse.kernels.gamma_law().unwrap_or_else(|| {
            panic!(
                "the balanced coarse-fine restriction rebuilds the seam band's energy under the \
                 gamma law; level {level}'s kernel set reports another energy closure"
            )
        });
        let departure = fine.band_departure.get_or_init(|| {
            Field::zeros(&fine.state.geom.allocated).expect("band departure scratch")
        });
        // the coarse level's own scratch holds the restricted departures; its other
        // role -- the fine encode target of the seam one level up -- writes the
        // interior edge strips, disjoint from the coverage strips written here.
        let coarse_departure = coarse.band_departure.get_or_init(|| {
            Field::zeros(&coarse.state.geom.allocated).expect("band departure scratch")
        });
        let fine_anchor = fine.band_anchor.get_or_init(|| {
            Field::zeros(&fine.state.geom.allocated).expect("band anchor scratch")
        });
        let fine_reference = fine.band_reference.get_or_init(|| {
            Field::zeros(&fine.state.geom.allocated).expect("band reference scratch")
        });
        let coarse_anchor = coarse.band_anchor.get_or_init(|| {
            Field::zeros(&coarse.state.geom.allocated).expect("band anchor scratch")
        });
        let coarse_reference = coarse.band_reference.get_or_init(|| {
            Field::zeros(&coarse.state.geom.allocated).expect("band reference scratch")
        });
        self.probe_band("band input", level, seam);
        prof("refine_restrict_balanced", || {
            rewrite_band_seam(
                seam,
                &fine.state.fields.prim,
                &fine.state.geom.interior,
                departure,
                fine_anchor,
                fine_reference,
                coarse_departure,
                &coarse.state.fields.prim,
                coarse
                    .state
                    .fields
                    .cons
                    .nrg_field()
                    .expect("the balanced restriction needs cons.nrg"),
                &coarse.state.geom.interior,
                coarse_anchor,
                coarse_reference,
                gamma,
                &fine.state.geom.x_lo,
                &fine.state.geom.dx,
                &index_offsets(&fine.state.geom),
                &coarse.state.geom.x_lo,
                &coarse.state.geom.dx,
                &index_offsets(&coarse.state.geom),
                &coarse.state.immersed.as_ref().unwrap().bodies,
            )
        });
        self.probe_band("band output", level, seam);
    }

    /// the phase probe's record of one band rewrite's operands: the coarse band with its chain
    /// row out to the reference and the uncovered cell, the fine band with its reference row, and
    /// the seam, geometry, gamma and body scalars the kernels read. the coarse chain of a band
    /// cell runs along the seam normal from the reference row to the cell, one step per cell, in
    /// that order; the departure restriction averages the cell's 2^D children
    fn probe_band(&self, stage: &'static str, level: usize, seam: &BandSeam<NDIM>) {
        if !phase_probe::enabled() {
            return;
        }
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        let (coarse, fine) = (&self.levels[level], &self.levels[level + 1]);
        let ax = seam.axis;
        let (reference, fine_row) = match seam.side {
            BandSide::Near => (seam.uncovered, None),
            BandSide::Far { row, fine_row } => (row, Some(fine_row)),
        };
        let mut coarse_region = seam.band.clone();
        for c in [reference, seam.uncovered] {
            coarse_region.spaces[ax].lo = coarse_region.spaces[ax].lo.min(c);
            coarse_region.spaces[ax].hi = coarse_region.spaces[ax].hi.max(c + 1);
        }
        let mut fine_region = seam.fine_band.clone();
        if let Some(r) = fine_row {
            fine_region.spaces[ax].lo = fine_region.spaces[ax].lo.min(r);
            fine_region.spaces[ax].hi = fine_region.spaces[ax].hi.max(r + 1);
        }
        let lattice = |l: &LevelData<R, NDIM, DOF, M, E, S, Mem, K>, region: &Domain<NDIM>| {
            let prim = &l.state.fields.prim;
            let mut fields: Vec<(&'static str, &Field<f64, NDIM, Mem>)> = vec![("rho", &prim.rho)];
            for (k, v) in prim.vel.iter().enumerate().take(3) {
                fields.push((["v0", "v1", "v2"][k], v));
            }
            if let Some(p) = prim.pre_field() {
                fields.push(("pre", p));
            }
            if let Some(e) = l.state.fields.cons.nrg_field() {
                fields.push(("nrg", e));
            }
            for (name, f) in [("departure", &l.band_departure), ("anchor", &l.band_anchor), ("reference", &l.band_reference)] {
                if let Some(f) = f.get() {
                    fields.push((name, f));
                }
            }
            phase_probe::operand_lattice(region, &l.state.geom.allocated, l.state.geom.index_offset, &fields)
        };
        let mut scalars = vec![("gamma".to_string(), coarse.kernels.gamma_law().unwrap_or(f64::NAN))];
        for (name, l) in [("coarse", coarse), ("fine", fine)] {
            let off = index_offsets(&l.state.geom);
            for a in 0..NDIM {
                scalars.push((format!("{name} x_lo_{a}"), l.state.geom.x_lo[a]));
                scalars.push((format!("{name} dx_{a}"), l.state.geom.dx[a]));
                scalars.push((format!("{name} idx_off_{a}"), off[a]));
            }
        }
        let mut bodies = Vec::new();
        crate::refinement::transfer::push_body_slot_scalars(&coarse.state.immersed.as_ref().unwrap().bodies, &mut bodies);
        scalars.extend(bodies.into_iter().enumerate().map(|(k, v)| (format!("body scalar {k}"), v)));
        scalars.push(("chain steps (WB_CF_CHAIN_MAX)".to_string(), symbi_discretize::WB_CF_CHAIN_MAX as f64));
        let seam_text = format!(
            "axis {ax} high {} side {:?} uncovered {} edge {} face_index {} reference row {reference} fine reference row {fine_row:?} band {:?} fine band {:?} (local indices)",
            seam.high, seam.side, seam.uncovered, seam.edge, seam.face_index, seam.band.spaces, seam.fine_band.spaces
        );
        let off = coarse.state.geom.index_offset[ax];
        let band = (seam.band.spaces[ax].lo + off, seam.band.spaces[ax].hi + off);
        phase_probe::band(stage, level, (ax, seam.high, reference + off, band), seam_text, scalars, lattice(coarse, &coarse_region), lattice(fine, &fine_region));
    }

    /// advance this level's clock (fine levels only; the root clock is the driver's). pure extraction.
    fn level_clock(&mut self, level: usize, dt: f64) {
        if level > 0 {
            let s = &mut self.levels[level].state;
            (s.time, s.iteration) = advance_clock(s.time, s.iteration, dt);
        }
    }

    /// whether level `level`'s coarse-fine ghost transfer rides the hydrostatic
    /// equilibrium decomposition: the explicit override when set, otherwise the level's
    /// own kernel set. active only where the decomposition is defined —
    /// a gravitating body supplies the potential and the prim set carries pressure
    /// (gamma-law; asserted at the transfer). the encode/decode are baked kernels,
    /// so host and device hierarchies take the same path.
    pub(super) fn cf_transfer_balanced(&self, level: usize) -> bool {
        // SYMBI_WB_GHOST=0 withholds the balanced ghost transfer alone: the seam
        // ghosts take the plain prolongation while the in-level balanced flux,
        // the balanced body source, and the restriction band keep their own
        // switches. the ghost decode anchors on the fine interior, so a run
        // with the switch off carries seam boundary data built from the coarse
        // level only, which is the single-variable arm for attributing a seam
        // failure to that anchoring.
        if !wb_ghost_enabled() {
            return false;
        }
        let want = self
            .balance_aware_transfer
            .unwrap_or_else(|| self.levels[level].kernels.hydrostatic_balance());
        if !want {
            return false;
        }
        let fine = &self.levels[level];
        let has_gravity = fine
            .state
            .immersed
            .as_ref()
            .is_some_and(|im| (0..im.bodies.len()).any(|b| im.bodies.get(b).has_gravity()));
        has_gravity && fine.state.fields.prim.pre_field().is_some()
    }

    /// the physical ghost fill of level `ll`. a refined level also takes the cells where a periodic
    /// axis meets a coarse-fine side, which the fill's periodic pass leaves to the side it skips:
    /// they copy from the prolonged coarse-fine ghost rows across the seam
    pub fn fill_physical_ghosts(&self, ll: usize) {
        let l = &self.levels[ll];
        l.kernels.ghost_fill(&l.state);
        if ll > 0 {
            symbi_substrate::regimes::mhd_substrate::wrap_periodic_corner_ghosts(&l.state);
        }
    }

    /// fill level `level`'s coarse-fine prim ghosts from its parent's
    /// time-interpolated prims: `(1 - alpha)*prim_old + alpha*prim_new`. pub so the decomposed
    /// driver can drive the fine subcycle (prolong -> fine ghost -> fine stages with exchange).
    pub fn prolong_cf(&self, level: usize, alpha: f64) {
        let parent = &self.levels[level - 1];
        let fine = &self.levels[level];
        let prim_old = parent
            .prim_old
            .as_ref()
            .expect("the parent of a fine level carries prim_old");
        let prim_lerp = parent
            .prim_lerp
            .as_ref()
            .expect("the parent of a fine level carries prim_lerp");
        // a level reading a gathered prim stencil prolongs from the stencil's two time levels over
        // the stencil's cells; the tile's prime runs before the driver gathers it, and the driver's
        // stencil prime prolongs the level afterwards
        let stencil = match fine.prim_stencil.as_ref() {
            Some(stencil) if stencil.is_filled() => Some(stencil),
            Some(_) if self.priming => return,
            Some(_) => panic!("level {level}'s parent prim stencil is read before the driver gathered both time levels"),
            None => None,
        };
        let (old, new, lerp, feeds) = match stencil {
            Some(st) => {
                assert!(
                    parent.prim_eq.is_none(),
                    "level {level}: the gathered prim stencil carries the plain and the balanced prolongation; \
                     a declared target reads its parent past the root halo"
                );
                (&st.old, &st.new, &st.lerp, &st.domain)
            }
            None => (prim_old, &parent.state.fields.prim, prim_lerp, &parent.state.geom.allocated),
        };
        // a slab is clipped to the fine cells the parent can actually feed: a patch that
        // runs out to the edge of a decomposed tile has ghost cells whose prolongation
        // stencil reaches past the parent's own cells, and the fine halo exchange carries
        // those from the neighbor tile's fine interior.
        let slabs: Vec<_> = cf_ghost_slabs(
            &fine.state.geom.allocated,
            &fine.state.geom.interior,
            &fine.state.boundaries,
        )
        .iter()
        .filter_map(|slab| clip_to_prolongable(slab, feeds, self.prolong_order))
        .collect();
        let sweep_scratch = fine.prolong_sweep.get_or_init(|| {
            let has_pre = fine.state.fields.prim.pre_field().is_some();
            slabs
                .iter()
                .map(|s| ProlongSweepScratch::for_slab(s, self.prolong_order, has_pre))
                .collect()
        });
        let target = parent.prim_eq.as_ref().zip(fine.prim_eq.as_ref());
        let balanced = self.cf_transfer_balanced(level);
        for (slab, scratch) in slabs.iter().zip(sweep_scratch) {
            if let Some((coarse_target, fine_target)) = target {
                prolong_prims_targeted(
                    scratch,
                    prim_lerp,
                    prim_old,
                    &parent.state.fields.prim,
                    coarse_target,
                    fine_target,
                    &fine.state.fields.prim,
                    slab,
                    self.prolong_order,
                    alpha,
                );
            } else if balanced {
                // the equilibrium decomposition: encode the lerped coarse slab's
                // pressure as its departure from the mechanical equilibrium chained
                // out of the interior, prolong the departures with the unchanged
                // kernels, rebuild each fine ghost's pressure on the fine chain from
                // its nearest interior cell. baked kernel pair in the parent's lerp
                // scratch, with the slab's sweep intermediates carrying the departures.
                prolong_prims_balanced(
                    scratch,
                    old,
                    new,
                    lerp,
                    &fine.state.fields.prim,
                    slab,
                    fine.patch_interior.as_ref().unwrap_or(&fine.state.geom.interior),
                    self.prolong_order,
                    alpha,
                    &parent.state.geom.x_lo,
                    &parent.state.geom.dx,
                    &index_offsets(&parent.state.geom),
                    &fine.state.geom.x_lo,
                    &fine.state.geom.dx,
                    &index_offsets(&fine.state.geom),
                    &parent.state.immersed.as_ref().unwrap().bodies,
                    &fine.state.immersed.as_ref().unwrap().bodies,
                );
            } else {
                prolong_prims_swept(scratch, lerp, old, new, &fine.state.fields.prim, slab, self.prolong_order, alpha);
            }
            // the dye rides the same time-interpolated prolongation as the rest of the primitive
            // state. it sits outside the swept pass because that pass carries a positional
            // component count (rho, DOF velocities, optional pressure) sized by its scratch.
            if let (Some(chi_old), Some(pchi), Some(fchi)) =
                (old.chi_field(), new.chi_field(), fine.state.fields.prim.chi_field())
            {
                prolong_field(chi_old, pchi, fchi, slab, self.prolong_order, alpha);
            }
            // mhd: the cell-centered B ghosts feed the fine reconstruction +
            // the boundary-edge UCT emf. the fine CT evolves its own owned
            // bface, and CT preserves divB for whatever emf values it is
            // handed, so those faces stand on their own.
            if let (Some(fmhd), Some(bcell_old)) =
                (fine.state.fields.mhd.as_ref(), parent.bcell_old.as_ref())
            {
                let pmhd = parent.state.fields.mhd.as_ref().unwrap();
                for aa in 0..DOF {
                    prof("refine_prolong_face", || {
                        prolong_field(
                            &bcell_old[aa],
                            &pmhd.bcell[aa],
                            &fmhd.bcell[aa],
                            slab,
                            self.prolong_order,
                            alpha,
                        )
                    });
                }
            }
        }
        // the bface transverse halo at coarse-fine sides: the scalar ghost
        // fill skips CF faces, so the transversely-extended flux sweep would
        // read stale normal-B there — prolong it from the coarse face lattice
        // (divB and conservation are indifferent to these values; this is the
        // fine boundary-edge EMF quality).
        if let (Some(fmhd), Some(bface_old)) =
            (fine.state.fields.mhd.as_ref(), parent.bface_old.as_ref())
        {
            let pmhd = parent.state.fields.mhd.as_ref().unwrap();
            // the sides on a cut the patch continues across take their face halo from the
            // fine level's own exchange: the prolongation's cross slopes would read parent
            // faces beyond the parent's own cut, which its face lattice never holds
            let prolonged = Self::prolonged_face_boundaries(fine);
            // the parent faces come from the gathered stencil when the fine level reads one:
            // it holds the faces past the tile's lattice at both time levels. during `prime` the
            // stencil is ungathered and the halo is left to the first substep's prolongation
            let (old, new): (&[Field<f64, NDIM, Mem>], &[Field<f64, NDIM, Mem>]) = match fine.face_stencil.as_ref() {
                Some(stencil) if stencil.filled.get() => (&stencil.old[..], &stencil.new[..]),
                Some(_) if self.priming => return,
                Some(_) => panic!("the parent face stencil is read before the root stages gathered it"),
                None => (&bface_old[..], &pmhd.bface.b[..]),
            };
            // the densitized prolongation stages the parent flux over the faces it reads: the parent's
            // own face lattice, or a gathered stencil's boxes past a tile's lattice with their own metric
            let parent_metric = if fine.face_stencil.is_some() { self.stencil_face_metric(level) } else { self.face_metric(level - 1) };
            let metrics = parent_metric.zip(self.face_metric(level));
            for dd in 0..NDIM {
                for slab in bface_cf_halo_slabs(&fine.state.geom.interior, &prolonged, dd) {
                    prof("refine_prolong_face", || match metrics {
                        Some((parent_metric, fine_metric)) => {
                            prolong_face_field_densitized(dd, old, new, parent_metric, fine_metric, &fmhd.bface[dd], &slab, alpha)
                        }
                        None => prolong_face_field(dd, old, new, &fmhd.bface[dd], &slab, alpha),
                    });
                }
            }
        }
    }
}

/// one stage of one level of a single hierarchy: the one tile marks and corrects, with no cut to
/// carry its flags and every agreement its own
struct OneTileLevelStage<'h, R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    hier: &'h mut Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>,
    level: usize,
    ii: usize,
    dt: f64,
    alpha0: f64,
    receipt_start: usize,
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K> StageCollective for OneTileLevelStage<'_, R, NDIM, DOF, M, E, S, Mem, K>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    type Error = std::convert::Infallible;

    fn tiles(&self) -> usize {
        1
    }

    fn mark(&mut self, _k: usize) -> Result<u64, Self::Error> {
        let mark = self.hier.level_stage_through_mark(self.level, self.ii, self.dt, self.alpha0);
        self.receipt_start = mark.receipt_start;
        Ok(mark.troubled)
    }

    fn any(&mut self, local: bool) -> Result<bool, Self::Error> {
        Ok(local)
    }

    fn exchange_trouble(&mut self) -> Result<Vec<bool>, Self::Error> {
        Ok(vec![false])
    }

    fn correct(&mut self, _k: usize, cut_trouble: bool) -> Result<bool, Self::Error> {
        Ok(self.hier.level_stage_from_correction(self.level, self.ii, self.dt, self.alpha0, cut_trouble, self.receipt_start))
    }

    fn freeze_streak(&self, _k: usize) -> u32 {
        self.hier.levels[self.level].kernels.freeze_streak()
    }

    fn set_freeze_streak(&mut self, _k: usize, streak: u32) {
        self.hier.levels[self.level].kernels.set_freeze_streak(streak);
    }
}

/// sqrt(gamma) of `state`'s metric at the center of every face in `domains`, one domain per face
/// axis in `state`'s index space, its reciprocal and the staging scratches; `None` on a flat
/// spacetime or a level without staggered faces. a face's coordinate carries the level's global
/// index offset, so every tile evaluates the face the single hierarchy does at the same point
fn curved_face_metric<R, const NDIM: usize, const DOF: usize, M, E, S, Mem>(
    state: &SimStateGeneric<R, NDIM, DOF, M, E, S, Mem>,
    domains: &[Domain<NDIM>; NDIM],
) -> Option<FaceMetric<NDIM, Mem>>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
{
    state.fields.mhd.as_ref()?;
    if matches!(state.geom.spacetime, symbi_geometry::Spacetime::Minkowski) {
        return None;
    }
    let metric = state.physics.metric;
    let face_field = |d: usize, f: &dyn Fn(f64) -> f64| {
        let field = Field::zeros(&domains[d]).expect("face metric field");
        {
            let v = field.view_mut();
            for c in domains[d].iter() {
                let g = metric.sqrt_det_gamma(symbi_algebra::Tensor::new(state.geom.face_coord(c, d)));
                v.set(c, f(g));
            }
        }
        field
    };
    Some(FaceMetric {
        sqrtg: std::array::from_fn(|d| face_field(d, &|g| g)),
        inv_sqrtg: std::array::from_fn(|d| face_field(d, &|g| 1.0 / g)),
        scratch: std::array::from_fn(|d| Field::zeros(&domains[d]).expect("face metric scratch")),
        scratch_new: std::array::from_fn(|d| Field::zeros(&domains[d]).expect("face metric scratch")),
    })
}

// =============================================================================
// stages.rs
//
// advance a refinement level through its stage sequence.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    Boundaries, ExecutionSpace, Hierarchy, HookPoint, KernelSet, MemorySpace, Metric,
    PlannedStage, PrimStencil, RATIO, Regime, StageArgs, StageCollective, StageMark,
    StageStorage, StepPlan, bind_stage_motion, copy_field_region, equilibrium_accumulate,
    interface_mass_transfers, prof, restore_cons_region, save_prim_old, uniform_cartesian,
};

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
    pub(super) fn end_stage_motion(&mut self, level: usize) {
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

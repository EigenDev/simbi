// =============================================================================
// tail.rs
//
// finish a level step and reconcile edge fields.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    ExecutionSpace, Hierarchy, KernelSet, MemorySpace, Metric, Regime, advance_clock,
    book_horizon_receipt, horizon_partial_of, horizon_request, phase_probe, prof,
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
    pub(in super::super) fn census_nonphysical(&self, level: usize) -> symbi_substrate::census_sample::NonphysicalCells {
        symbi_substrate::census_sample::NonphysicalCells { excision_radius: self.levels[level].kernels.excision_radius() }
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
}

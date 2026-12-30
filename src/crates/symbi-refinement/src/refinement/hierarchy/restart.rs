// =============================================================================
// restart.rs
//
// check checkpoint geometry and restore level data, injecting parent values where a
// level is added.
//
// usage:
//   hierarchy.check_restart(path)?;
// =============================================================================

use super::super::transfer::ProlongOrder;
use super::Hierarchy;
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc: symbi_sim::checkpoint::FieldScalar,
> Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    /// restore every level from a checkpoint, adding levels beyond the file's own depth.
    ///
    /// this is the bootstrap ladder: a rung converges at its own resolution and the next rung
    /// resumes it with one more level, so the expensive early transient is paid once at the
    /// coarsest depth instead of once per depth. the levels the file carries are loaded; the levels
    /// beyond it are injected from their parents.
    ///
    /// the split between the two is taken from the file's own level count rather than the config:
    /// a run that guessed would either inject over converged data (replacing a level with a coarser
    /// copy of itself) or try to load a level absent from the file, and the first of those is
    /// silent.
    ///
    /// each loaded level's grid is verified against the file before its data is read. a deeper
    /// restart is only meaningful when level `i` occupies the same region regardless of the total
    /// depth, which is a property of a refinement schedule rather than of this code.
    pub fn restore_from_checkpoint(&mut self, path: &str) -> Result<usize, String> {
        let stored = self.check_restart(path)?;
        for (level_index, level) in self.levels.iter_mut().enumerate().take(stored) {
            symbi_sim::checkpoint::load_checkpoint_level(&mut level.state, path, level_index)
                .map_err(|e| format!("{e}"))?;
        }
        self.inject_levels_from(stored)?;
        // the censuses continue the file's sampling schedule and accumulations; their registrations
        // live on the root
        let (levels, restart_time) = (self.levels.len(), self.levels[0].state.time);
        let warnings = symbi_sim::checkpoint::restore_census_state(
            path,
            &mut self.levels[0].state.store.censuses,
            levels,
            restart_time,
        )
        .map_err(|e| format!("{e}"))?;
        for warning in warnings {
            eprintln!("warning: {warning}");
        }
        Ok(stored)
    }

    /// every check a restart from `path` makes, run before any of it writes a level: the file is
    /// restartable, carries no more levels than this run builds, and every level it carries
    /// matches its grid and reads completely; the censuses' schedules and accumulations read.
    /// returns the number of levels the file carries
    pub fn check_restart(&mut self, path: &str) -> Result<usize, String> {
        symbi_sim::checkpoint::require_restartable(path)?;
        let stored =
            symbi_sim::checkpoint::checkpoint_level_count(path).map_err(|e| format!("{e}"))?;
        if stored > self.levels.len() {
            return Err(format!(
                "checkpoint '{path}' carries {stored} refinement level(s) but this run builds {}. \
                 a restart may add levels to a checkpoint, never drop them: discarding a level \
                 means restricting its data onto its parent, which is a different operation and \
                 loses the resolution the checkpoint was run to obtain.",
                self.levels.len()
            ));
        }
        for (level_index, level) in self.levels.iter_mut().enumerate().take(stored) {
            symbi_sim::checkpoint::verify_checkpoint_level_geometry(
                &level.state,
                path,
                level_index,
            )
            .map_err(|e| format!("{e}"))?;
            symbi_sim::checkpoint::check_checkpoint_level(&mut level.state, path, level_index)
                .map_err(|e| format!("{e}"))?;
        }
        let levels = self.levels.len();
        symbi_sim::checkpoint::check_census_state(
            path,
            &mut self.levels[0].state.store.censuses,
            levels,
            0.0,
        )
        .map_err(|e| format!("{e}"))?;
        Ok(stored)
    }

    /// seed every level from `first` on, which a checkpoint of `first` levels does not carry: each
    /// level is injected from its parent and takes its parent's clock. it enters the run fresh with
    /// the parent's elapsed history as its own, so the subcycle is synchronized from the first root
    /// step. a tile of a decomposed run seeds the parts of those levels it holds; injection reads
    /// the covering parent cell alone, which the tile's own parent interior holds
    pub fn inject_levels_from(&mut self, first: usize) -> Result<(), String> {
        for level_index in first.max(1)..self.levels.len() {
            self.inject_level_from_parent(level_index)?;
            let (time, dt, iteration, motion) = {
                let parent = &self.levels[level_index - 1].state;
                (parent.time, parent.dt, parent.iteration, parent.motion)
            };
            let fresh = &mut self.levels[level_index].state;
            fresh.time = time;
            fresh.dt = dt;
            fresh.iteration = iteration;
            fresh.motion = motion;
        }
        Ok(())
    }

    /// initialize `level` from its parent by piecewise-constant injection: every fine cell takes
    /// the conserved state of the coarse cell containing it.
    ///
    /// exactly conservative on cell averages — a coarse average replicated to its `RATIO^D`
    /// children preserves the integral over the coarse cell — so the new level enters the run
    /// carrying precisely the mass, momentum and energy its parent held over the same region.
    ///
    /// that exactness is the justification for injection over a higher-order
    /// prolongation. adding a level to a converged solution adds resolution, and the
    /// structure the finer cells can then represent is generated by the flow itself within a few
    /// crossing times of the new level's own (small) region, which is negligible against the time
    /// such a level is then run for. a smoother initial transient is all a higher-order operator
    /// would buy.
    ///
    /// refused for MHD: a face-centered field needs a divergence-preserving prolongation, and
    /// injecting it cell-wise seeds a `div B` that constrained transport then preserves for the
    /// rest of the run.
    pub fn inject_level_from_parent(&mut self, level: usize) -> Result<(), String> {
        if level == 0 || level >= self.levels.len() {
            return Err(format!(
                "level {level} cannot be injected from a parent: the hierarchy has {} level(s) and \
                 the root has none",
                self.levels.len()
            ));
        }
        if self.levels[level].state.fields.mhd.is_some() {
            return Err(format!(
                "level {level} carries a magnetic field: initializing it by cell-wise injection \
                 would seed a divergence the constrained transport cannot remove. a \
                 divergence-preserving prolongation of the face field is required."
            ));
        }

        let (coarser, finer) = self.levels.split_at_mut(level);
        let parent = &coarser[level - 1].state;
        let fine = &mut finer[0].state;

        // piecewise-constant prolongation is precisely parent injection: the stencil is the single
        // covering coarse cell, so a coarse average lands unchanged on each of its children and the
        // integral over the coarse cell is preserved exactly.
        //
        // routed through the same rendered kernel every other coarse-to-fine transfer uses, so a
        // device-resident hierarchy injects on the device. the source and destination buffers are
        // the same field, which collapses the time interpolation the coarse-fine ghost path needs:
        // the parent's state serves as both the old and the new level.
        let region = fine.geom.interior.clone();
        let inject = |src: &Field<Sc, NDIM, Mem>, dst: &Field<Sc, NDIM, Mem>| {
            crate::refinement::transfer::prolong_field(
                src,
                src,
                dst,
                &region,
                ProlongOrder::Pcm,
                0.0,
            );
        };

        inject(&parent.fields.cons.den, &fine.fields.cons.den);
        for dd in 0..DOF {
            inject(&parent.fields.cons.mom[dd], &fine.fields.cons.mom[dd]);
        }
        if let (Some(pn), Some(fnn)) =
            (parent.fields.cons.nrg_field(), fine.fields.cons.nrg_field())
        {
            inject(pn, fnn);
        }
        if let (Some(pc), Some(fc)) = (parent.fields.cons.chi_field(), fine.fields.cons.chi_field())
        {
            inject(pc, fc);
        }

        // the census, the diagnostics and the first flux evaluation all read primitives; injection
        // writes the conserved state alone, so the recovery has to run before the level is stepped.
        finer[0].kernels.c2p(&fine.store);
        Ok(())
    }
}

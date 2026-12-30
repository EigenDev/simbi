// =============================================================================
// tracers.rs
//
// sample level data and advance tracers.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{
    ExecutionSpace, Field, Hierarchy, KernelSet, MemorySpace, Metric, Regime, cf_ghost_slabs,
    clip_to_prolongable, prolong_field,
};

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
    /// partials once the level's tails have run ([`tiles_level_census`](super::super::tiles_level_census)).
    pub(super) fn sample_per_level_censuses(&mut self, level: usize, time: f64) {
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
            .block_geometry_at::<Sc, _>(self.levels[level].state.physics.metric);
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
    pub(super) fn spawn_level_continuous_injection(&mut self, level: usize) {
        let ledger = self.continuous_injection.remove(&level).unwrap_or_default();
        let layout = self.tracer_layout(level);
        let geometry = self.levels[level]
            .state
            .geom
            .block_geometry_at::<Sc, _>(self.levels[level].state.physics.metric);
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
}
